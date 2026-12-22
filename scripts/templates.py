"""Build one frame template per layout and sphere from the aligned scans.

Per layout there is ONE shared base; a sphere only swaps in its sphere-coloured parts.

1. Sphere parts: pixels where the four spheres' medians differ in hue (Lab a/b) (gems, orbs,
   sphere icons and medallions, tinted parchment, coloured event edges), plus the text box.
2. One colour reference for the layout: every scan is mapped linearly, per channel, onto the
   layout's average, measured on the frame pixels that are NOT sphere parts. Steps 1 and 2 are
   repeated once, so the sphere parts are found on colour-matched scans.
3. Base: median over every card of the layout. Title and stat scrolls: masked median over every
   card with the ink left out. Number slots: the base with the digit oval filled by LaMa.
4. Per sphere: base everywhere, the sphere's own median on its sphere parts (feathered), the text
   box cleaned of text per sphere. Footer card number black, art transparent, light sharpening.

Writes out/templates/<layout>_<sphere>.png (RGBA), out/templates/slots.json,
out/masks/<layout>_sphere.png (the sphere parts) and out/templates_sheet.png.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

import mark_fade
from PIL import Image, ImageDraw

import lama
from cards import DATA, alias, card_of, sphere_of

OUT = Path(sys.argv[1])
if "encounter" in sys.argv[2:]:  # the encounter cards: out/encounter/aligned -> out/encounter/templates
    OUT = OUT / "encounter"
    sys.argv.remove("encounter")
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None  # optional: just these layouts
TPL = OUT / "templates"
TPL.mkdir(exist_ok=True)

# card pixels, x0 y0 x1 y1
LIGHT = {  # text areas on parchment: cleaned by ink removal
    # hero and ally titles from x 365: further left is the round ornament (the widest titles start at 377)
    "hero": {"stats": [255, 420, 322, 830], "title": [365, 1243, 1190, 1326], "text": [150, 1362, 1400, 1790],
             "text_bottom": [310, 1790, 1400, 1880]},  # the sphere icon sits bottom left
    "ally": {"stats": [255, 420, 322, 830], "title": [365, 1243, 1190, 1326], "text": [150, 1362, 1400, 1880]},
    "event": {"title": [188, 320, 292, 990], "text": [150, 1250, 1410, 1895]},
    "attachment": {"title": [470, 165, 1232, 250], "text": [140, 1245, 1410, 1885]},  # inside the round end caps
    # treasures: the round end caps of their title bar reach further in than the attachment's
    "treasure": {"title": [470, 165, 1232, 250], "text": [140, 1245, 1410, 1885]},
    "treasure-hobbit": {"title": [470, 165, 1232, 250], "text": [140, 1245, 1410, 1885]},
    "enemy": {"stats": [255, 430, 322, 850], "title": [300, 1255, 1280, 1340], "text": [150, 1370, 1400, 1890]},
    "treachery": {"title": [180, 335, 275, 1085], "text": [150, 1275, 1400, 1890]},
    "objective": {"subtitle": [300, 310, 1262, 358], "title": [300, 180, 1260, 262], "text": [150, 1290, 1400, 1890]},
    "objective-ally": {"subtitle": [300, 310, 1262, 358], "stats": [214, 410, 324, 850], "title": [300, 180, 1260, 262], "text": [150, 1290, 1400, 1890]},
    "objective-location": {"subtitle": [300, 310, 1262, 358], "title": [300, 180, 1260, 262], "text": [150, 1290, 1400, 1890]},
    "objective-hero": {"subtitle": [300, 310, 1262, 358], "stats": [214, 410, 324, 850], "title": [300, 180, 1260, 262], "text": [150, 1290, 1400, 1890]},
    "objective-ally-boon": {"subtitle": [300, 310, 1262, 358], "stats": [214, 410, 324, 850], "title": [300, 180, 1260, 262], "text": [150, 1290, 1400, 1890]},
    "location": {"threat": [190, 330, 282, 415], "title": [330, 160, 1230, 240], "text": [150, 1255, 1400, 1890]},
}
# layouts whose hand marks' straight edges fade into the art (mark_fade.py): None = every sphere,
# else only these (hero neutral: baggins and fellowship take its mask)
MARK_FADE = {}  # off: marked areas stay solid template, no fade at their edges (user, 2026-12-21)
SIDE_FADE = {"location": (1050, 1320, 95, 1495)}  # layout: y where the side margins start / end turning template, x of the left / right margin
MASK_FROM = {"hero": {"baggins": "neutral", "fellowship": "neutral"}}  # layout: {sphere: sphere whose mask it takes}
SHARED = {"title", "stats", "threat"}  # look the same in every sphere: cleaned once from all cards
DARK = {  # number slots: centre and radii of the oval the digit and its dark glow sit in;
          # filled by LaMa from the slot around it
    "hero": {"threat": [345, 233, 58, 50], "hit_points": [340, 1106, 72, 86]},
    "ally": {"cost": [343, 221, 74, 82], "hit_points": [340, 1106, 72, 86]},
    "event": {"cost": [240, 228, 62, 94]},
    "attachment": {"cost": [245, 252, 70, 86]},
    # enemy: the set icon and its "n/m" box are drawn per card, like the numbers
    "enemy": {"engagement": [345, 250, 88, 55], "hit_points": [340, 1106, 72, 86],
              "set_icon": [1313, 1095, 76, 76], "set_number": [1313, 1198, 56, 16]},
    "treachery": {"set_icon": [1310, 1096, 76, 76], "set_number": [1313, 1198, 56, 16]},
    "objective": {"set_icon": [1286, 1107, 76, 76], "set_number": [1288, 1226, 58, 19]},
    "objective-ally": {"hit_points": [342, 1100, 62, 62],
                       "set_icon": [1289, 1107, 76, 76], "set_number": [1290, 1225, 58, 19]},
    "objective-hero": {"hit_points": [342, 1100, 62, 62],
                       "set_icon": [1289, 1107, 76, 76], "set_number": [1290, 1225, 58, 19]},
    "objective-ally-boon": {"hit_points": [342, 1100, 62, 62]},
    "objective-location": {"quest_points": [257, 1157, 52, 52], "victory": [1286, 1949, 128, 29],
                           "set_icon": [1286, 1107, 76, 76], "set_number": [1288, 1226, 58, 19]},
    "location": {"quest_points": [252, 1128, 58, 52],
                 "set_icon": [1311, 1097, 76, 76], "set_number": [1313, 1198, 56, 16]},
}
DARK["treasure-hobbit"] = {}  # cost and set icon are the scan's own (data/frame_marks/treasure-hobbit_art.png)
alias(LIGHT, DARK)
# bars whose text the median of a few cards cannot remove: smoothed along the bar (x0, y0, x1, y1)
ONE_SCAN = {"objective-hero": [(430, 1915, 1140, 2005)]}  # the OBJECTIVE-HERO type banner (4 scans, a few px apart)
SMOOTH = {"objective-ally-boon": [(290, 312, 1272, 356)],
          "objective-hero": [(290, 180, 1272, 262), (290, 312, 1272, 356)],
          "objective-location": [(290, 180, 1272, 262), (290, 312, 1272, 356)]}
# hit point discs: LaMa fills the left half of the pattern behind the digit black; mirrored from the right
MIRROR = {}  # (was hero and ally; their discs now come from DISC_MEDIAN: the mirror left the digits' glow dark)
# number discs with red/orange digits: rebuilt from the median of many scans, each scan without its
# digit and the digit's dark glow (LaMa alone leaves dark smudges there, or regrows a digit that
# reaches past the oval). Oval (cx, cy, rx, ry) per layout and slot; larger than DARK where two
# digits reach further
DISC_MEDIAN = {"enemy": {"hit_points": (340, 1106, 80, 92), "engagement": (345, 250, 92, 58)},
               "hero": {"hit_points": (340, 1106, 80, 92)}, "ally": {"hit_points": (340, 1106, 80, 92)},
               "objective-ally": {"hit_points": (338, 1104, 98, 80)},
               "objective-hero": {"hit_points": (338, 1104, 98, 80)},
               "objective-ally-boon": {"hit_points": (338, 1104, 98, 80)}}
DISC_SCANS = 160
# the stat scroll (x0, y0, x1, y1): its black digits and their soft shadow leave grey blotches in a
# median of 10 scans; rebuilt from DISC_SCANS scans without their dark ink, the template kept
# where (nearly) every scan has ink (the stat icons)
SCROLL_MEDIAN = {"hero": (242, 410, 336, 842), "ally": (242, 410, 336, 842), "enemy": (240, 420, 335, 860), "objective-ally": (205, 400, 335, 860),
                 "objective-hero": (205, 400, 335, 860), "objective-ally-boon": (205, 400, 335, 860)}
TYPE_BAR = [470, 1900, 1110, 1990]  # "HERO", "ALLY"...: the same in every sphere
BOX_PAD = 45   # the parchment runs on this far past the text areas, to the frame
BOX_FLOOR = 2000  # text areas ending low: their parchment runs down to the frame, beside the type bar
BOX_KEEP_OUT = {"hero": (225, 1915, 115)}  # the sphere medallion next to the hero's text: not parchment
FOOTER_NUMBER = [1272, 2005, 1345, 2065]
MAX_PER_SPHERE = 10
MAX_BOX_SCANS = 30  # text boxes: more scans, rows only
SPHERES = ("leadership", "tactics", "spirit", "lore", "neutral", "boon", "treasure", "encounter", "fellowship", "baggins")
SPHERE_DIFF = 8.0                                # Lab a/b distance that makes a pixel a sphere part


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)


def sl(r):
    x0, y0, x1, y1 = r
    return slice(y0, y1), slice(x0, x1)


def lab(img):
    return cv2.cvtColor((img.clip(0, 255) / 255).astype(np.float32), cv2.COLOR_BGR2Lab)


def ink_mask(img, threshold=18):
    """Black or grey strokes on a light ground: darker than a closing of the image by > threshold.
    Coloured marks (the sphere watermarks) only count when very dark."""
    u8 = img.clip(0, 255).astype(np.uint8)
    lum = cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY)
    bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    diff = bg.astype(np.int16) - lum
    sat = u8.max(axis=2).astype(np.int16) - u8.min(axis=2)
    ink = ((diff > threshold) & ((sat < 30) | (diff > 70))).astype(np.uint8)
    return cv2.dilate(ink, np.ones((5, 5), np.uint8)) > 0  # include the anti-aliased halo


def nanmedian(a):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(a, axis=0)


def masked_median(region, threshold):
    """Median over the cards without ink at each pixel; also returns where every card had ink."""
    inks = np.stack([ink_mask(c, threshold) for c in region])
    clean = nanmedian(np.where(inks[..., None], np.nan, region))
    holes = np.isnan(clean[..., 0])
    return np.nan_to_num(clean), holes


def clean_box(stack, threshold=40, sigma=30):
    """A text box without text from several scans. Each scan is first brought to the same broad
    light and tint (ink left out of the measure), so where a pixel's median comes from only the
    scans without ink there, it is not lighter or darker than around it (no ghost letters).
    Pixels where 2+ scans have ink: median of the others; elsewhere the median of all (grain,
    watermark). Text is told from the watermark by strength: printed text is near-black, the
    watermark faint (it may sit in the same place on every scan, but so may "Attach to a").
    Returns the box, where every scan had ink (to be filled) and the share of scans with ink."""
    inks = np.stack([cv2.dilate(ink_mask(c, threshold).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                     for c in stack])
    lps = []
    for c, ik in zip(stack, inks):
        w = (~ik).astype(np.float32)
        lps.append(cv2.GaussianBlur(c * w[..., None], (0, 0), sigma) /
                   (cv2.GaussianBlur(w, (0, 0), sigma)[..., None] + 1e-3))
    target = np.median(lps, axis=0)
    even = np.stack([c * target / (lp + 1e-3) for c, lp in zip(stack, lps)]).clip(0, 255)
    clean = nanmedian(np.where(inks[..., None], np.nan, even))
    holes = np.isnan(clean[..., 0])
    text = (inks.sum(0) >= 2) & ~holes
    out = np.where(text[..., None], np.nan_to_num(clean), np.median(even, axis=0))
    return out, holes, inks.mean(0)


def match_to(stack, px, ref_mean, ref_std):
    """Linear per-channel map of every card onto the reference, measured on pixels px."""
    return np.stack([(c - c[px].mean(0)) / (c[px].std(0) + 1e-3) * ref_std + ref_mean
                     for c in stack]).clip(0, 255)


# few cards of a sphere (neutral heroes: Gandalf alone): the text box's parchment from another
# template with the same box, colour-matched; failing that, the ink inpainted away
# few-card spheres whose box is built from their own scans, pixel by pixel (user: the burnt, torn
# parchment edge of event baggins came out as a light band)
OWN_SCANS_BOX = {("event", "baggins"), ("hero", "baggins")}
DONOR_BOX = {("hero", "neutral"): "ally_neutral"}


# hit point discs: a median (and the mirror) is smooth where the scans show the print's fine texture;
# that texture (high-pass) is taken back from sharp scans, at each pixel from one whose digit is not there
GRAIN = {"hero": [(340, 1106, 92, 104)], "ally": [(340, 1106, 92, 104)]}
GRAIN_SCANS = 40
GRAIN_GAIN = 0.6  # the median keeps some texture already


def disc_grain(layout_dir, oval, _cache={}):
    key = (str(layout_dir), oval)
    if key in _cache:
        return _cache[key]
    cx, cy, rx, ry = oval
    pad = 12
    x0, y0, x1, y1 = cx - rx - pad, cy - ry - pad, cx + rx + pad, cy + ry + pad
    crops = []
    for f in sorted(layout_dir.glob("*.png"))[:GRAIN_SCANS * 3]:
        c = read(f)[y0:y1, x0:x1].astype(np.float32)
        b, g_, r = c[..., 0], c[..., 1], c[..., 2]
        digit = ((r > 110) & (r - g_ > 55) & (r - b > 55)).astype(np.uint8)  # the red digit
        digit = cv2.dilate(digit, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 0  # and its glow
        lum = cv2.cvtColor(c.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        sharp = cv2.Laplacian(lum, cv2.CV_32F)[~digit].var() if (~digit).any() else 0
        crops.append((sharp, c - cv2.GaussianBlur(c, (0, 0), 1.6), ~digit))
    crops.sort(key=lambda t: -t[0])
    g = np.zeros(crops[0][1].shape, np.float32)
    have = np.zeros(g.shape[:2], bool)
    for _, hp, free in crops[:GRAIN_SCANS]:
        take = free & ~have
        g[take] = hp[take]
        have |= take
    for dx, dy in ((80, 0), (-80, 0), (0, 90), (0, -90), (80, 90), (-80, -90)):  # every scan's digit sits in
        miss = ~have  # the middle: the grain there from beside it (it is the paper's noise, not a shape)
        src_ok = np.roll(have, (-dy, -dx), (0, 1))
        take = miss & src_ok
        g[take] = np.clip(np.roll(g, (-dy, -dx), (0, 1)), -10, 10)[take]  # grain only, no borrowed edges
        have |= take
    full = np.zeros((2140, 1568, 3), np.float32)
    fh = np.zeros((2140, 1568), np.float32)
    full[y0:y1, x0:x1] = g
    fh[y0:y1, x0:x1] = cv2.GaussianBlur(have.astype(np.float32), (0, 0), 2)
    _cache[key] = (full, fh)
    print(f"  {layout_dir.name}: disc texture from {min(len(crops), GRAIN_SCANS)} sharp scans, {have.mean():.0%} covered")
    return _cache[key]


def few_cards_box(tpl, layout, sphere):
    donor = DONOR_BOX.get((layout, sphere))
    d = cv2.imread(str(TPL / f"{donor}.png"), cv2.IMREAD_UNCHANGED) if donor else None
    # the box as one area (the donor's outline: a neutral hero has no sphere icon in its corner)
    src_layout = donor.rsplit("_", 1)[0] if d is not None else layout
    area = np.zeros(tpl.shape[:2], np.uint8)
    for n in ("text", "text_bottom"):
        if n in LIGHT[src_layout]:
            x0, y0, x1, y1 = LIGHT[src_layout][n]
            area[y0:y1, x0:x1] = 1
    ys, xs = np.nonzero(area)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    reg = tpl[y0:y1, x0:x1]
    ink = ink_mask(reg, 18)
    if d is not None:
        dr = d[y0:y1, x0:x1, :3].astype(np.float32)
        src = np.median(reg[~ink].reshape(-1, 3), axis=0)
        new = dr + (src - np.median(dr.reshape(-1, 3), axis=0))
        # what hangs on the frame (the vines' strands reaching into the box) stays this sphere's own:
        # dark shapes touching the area's edge (user: Gandalf's vines missing beside the quote)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        h_, w_ = ink.shape
        fr = np.zeros(n_, bool)
        for i in range(1, n_):
            bx, by, bw, bh, ba = st_[i]
            fr[i] = ba >= 1500 or bx <= 2 or by <= 2 or bx + bw >= w_ - 2 or by + bh >= h_ - 2
        # the vine pixels only (clearly darker than the parchment), beside the frame's sides, fading out
        # towards the text (no seam where this sphere's parchment meets the donor's): the text starts
        # further in on the left; on the right its lines run up to the frame's edge
        lum_ = cv2.cvtColor(reg.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg_ = cv2.morphologyEx(lum_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        vine = cv2.dilate(((bg_ - lum_) > 45).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        xs_ = np.arange(w_, dtype=np.float32)
        ramp = np.clip((48 - xs_) / 24, 0, 1) + np.clip((xs_ - (w_ - 9)) / 2, 0, 1)
        own = (cv2.GaussianBlur(vine, (0, 0), 1.0) * ramp[None, :])[..., None]
        new = own * reg.astype(np.float32) + (1 - own) * new
    else:
        hole = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        new = inpaint(reg, hole, 7).astype(np.float32)
        if (layout, sphere) in OWN_SCANS_BOX:  # the box is the scans' own: only the left ink painted out
            # left: where both scans had letters, small specks; the frame's ornaments and the burnt edge
            # are dark too, but touch the area's edge or are large (user: ornament point painted light)
            n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
            h_, w_ = ink.shape
            keep_ = np.zeros(n_, bool)
            for i in range(1, n_):
                bx, by, bw, bh, ba = st_[i]
                keep_[i] = ba < 1500 and bx > 2 and by > 2 and bx + bw < w_ - 2 and by + bh < h_ - 2
            hole = cv2.dilate(keep_[lab_].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            new = inpaint(reg, hole, 7).astype(np.float32)
            out = tpl.astype(np.float32)
            w = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)[..., None]
            out[y0:y1, x0:x1] = w * new + (1 - w) * out[y0:y1, x0:x1]
            print(f"  {layout} {sphere}: text box from its own scans, {int(hole.sum())} px painted out")
            return ghost_edge(out, layout, sphere)
        # the parchment's own shading (and watermark) from its text-free pixels; the inpainting gives only
        # the fine texture (alone it came out lighter: a light box inside the frame)
        free = (~hole).astype(np.float32)
        wsum = cv2.GaussianBlur(free, (0, 0), 25)[..., None]
        target = cv2.GaussianBlur(reg.astype(np.float32) * free[..., None], (0, 0), 25) / np.maximum(wsum, 1e-3)
        new = new - cv2.GaussianBlur(new, (0, 0), 25) + target
    f = cv2.GaussianBlur(cv2.erode(area, np.ones((13, 13), np.uint8)).astype(np.float32), (0, 0), 3)[y0:y1, x0:x1, None]
    out = tpl.astype(np.float32)
    out[y0:y1, x0:x1] = f * new + (1 - f) * out[y0:y1, x0:x1]
    print(f"  {layout} {sphere}: text box " + (f"from {donor}" if d is not None else "ink inpainted"))
    return ghost_edge(out, layout, sphere)


def ghost_edge(out, layout, sphere):
    if (layout, sphere) in GHOST_EDGE:  # letters left where the box's edge fades back into the median
      rects, (icx, icy, ir) = GHOST_EDGE[(layout, sphere)]
      for gx0, gy0, gx1, gy1 in rects:
        reg = out[gy0:gy1, gx0:gx1].clip(0, 255).astype(np.uint8)
        ink = ink_mask(reg, 18)
        yy, xx = np.mgrid[gy0:gy1, gx0:gx1]
        ink &= np.hypot(xx - icx, yy - icy) > ir  # not the sphere icon's ring
        hole = cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        new = inpaint(reg, hole, 7).astype(np.float32)
        w = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)[..., None]
        out[gy0:gy1, gx0:gx1] = w * new + (1 - w) * out[gy0:gy1, gx0:gx1]
        print(f"  {layout} {sphere}: {int(ink.sum())} px of ghost letters at the box's edge painted out")
    return out.clip(0, 255).astype(np.uint8)


# few-card boxes whose own text shows where the cleaned box fades out: area, (sphere icon x, y, r) kept
GHOST_EDGE = {("hero", "baggins"): ([(262, 1745, 1380, 1888), (405, 1878, 450, 1896)],  # + a dash on the frame's edge
                                     (228, 1900, 106))}  # the icon ring with its outer rim (measured; user: rim smeared)


def digit_free_discs(files, layout, img):
    """DISC_MEDIAN: replace each disc in img (float BGR) by the median of up to DISC_SCANS scans,
    leaving out at each pixel the scans whose warm digit (or its glow) is there; LaMa only where
    fewer than 3 scans are free."""
    discs = DISC_MEDIAN.get(layout, {})
    weight = np.zeros(img.shape[:2] + (1,), np.float32)
    if not discs and layout not in SCROLL_MEDIAN:
        return img, weight
    pad = 30
    boxes = {n: (cx - rx - pad, cy - ry - pad, cx + rx + pad, cy + ry + pad) for n, (cx, cy, rx, ry) in discs.items()}
    if layout in SCROLL_MEDIAN:
        boxes["scroll"] = SCROLL_MEDIAN[layout]
    crops = {n: [] for n in boxes}
    for f in files[:DISC_SCANS]:
        im = read(f)
        for n, (x0, y0, x1, y1) in boxes.items():
            crops[n].append(im[y0:y1, x0:x1])
    out = img.copy()
    if "scroll" in boxes:
        x0, y0, x1, y1 = boxes["scroll"]
        st = np.stack(crops["scroll"])
        # the near-black digits and icons, with their soft shadow (a local-contrast test takes the
        # mottled scroll itself for ink)
        inks = np.stack([cv2.dilate((cv2.cvtColor(c.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY) < 95).astype(np.uint8),
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0 for c in st])
        free = (~inks).sum(0)
        med = np.nan_to_num(nanmedian(np.where(inks[..., None], np.nan, st)))
        w = (free >= max(5, len(st) // 8)).astype(np.float32)
        w = cv2.GaussianBlur(cv2.erode(w, np.ones((3, 3), np.uint8)), (0, 0), 2)
        edge = np.zeros_like(w)
        edge[6:-6, 6:-6] = 1
        w = (w * cv2.GaussianBlur(edge, (0, 0), 3))[..., None]
        # brought to the template's own brightness, so the scroll does not change tone
        keep = w[..., 0] > 0.5
        if keep.any():
            med = med * (out[y0:y1, x0:x1][keep].mean(0) / np.maximum(med[keep].mean(0), 1))
        out[y0:y1, x0:x1] = w * med + (1 - w) * out[y0:y1, x0:x1]
        weight[y0:y1, x0:x1] = np.maximum(weight[y0:y1, x0:x1], w)
        print(f"  {layout} scroll: from {len(st)} scans, {int((w[..., 0] < 0.5).sum())} px kept (ink on every scan)")
    for n, (cx, cy, rx, ry) in discs.items():
        x0, y0, x1, y1 = boxes[n]
        st = np.stack(crops[n])
        digit = []
        for c in st:
            hsv = cv2.cvtColor(c.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
            h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            if n == "engagement":  # orange
                warm = (h < 22) & (s > 110) & (v > 120)
            else:                  # red (not the gold of objective-hero frames)
                warm = ((h < 10) | (h > 165)) & (s > 110) & (v > 90)
            digit.append(cv2.dilate(warm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 0)
        digit = np.stack(digit)
        free = (~digit).sum(0)
        med = nanmedian(np.where(digit[..., None], np.nan, st))
        need = min(3, max(1, len(st) // 2))
        holes = (free < need).astype(np.uint8) * 255
        med = np.nan_to_num(med)
        if holes.any():
            med = lama.fill(med.clip(0, 255).astype(np.uint8), holes).astype(np.float32)
        oval = np.zeros(med.shape[:2], np.float32)
        cv2.ellipse(oval, (cx - x0, cy - y0), (rx, ry), 0, 0, 360, 1.0, -1)
        oval = cv2.GaussianBlur(oval, (0, 0), 3)[..., None]
        out[y0:y1, x0:x1] = oval * med + (1 - oval) * out[y0:y1, x0:x1]
        weight[y0:y1, x0:x1] = np.maximum(weight[y0:y1, x0:x1], oval)
        print(f"  {layout} {n}: disc from {len(st)} scans, {int((free < need).sum())} px left to LaMa")
    return out, weight


SOFT_SCORE = 120   # template pixels that differ this much between scans: background, not frame
SOFT_REACH = 80    # px over which such a template fades into the art
# layouts without that fade (their frame's detailed texture differs between scans, which the fade
# took for background): just this soft edge (Gaussian sigma, px; ~2.5 sigma of visible gradient)
HARD_EDGE = {"attachment": 2.0, "treasure": 2.0, "objective-ally": 2.0, "objective-ally-boon": 2.0}


def soft_edges(alpha, art, score, protect=None):
    """Where the template next to the art is background (it differs between scans as art does),
    it fades into the art over SOFT_REACH px instead of a hard line; frame edges stay sharp."""
    tpl = (art == 0).astype(np.uint8)
    dist = cv2.distanceTransform(tpl, cv2.DIST_L2, 5)
    ramp = np.clip(dist / SOFT_REACH, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)  # smoothstep: no visible start or end of the fade
    # only background that runs on from the art: islands of varying texture inside the frame (a
    # gem's braided ring, ornaments) are frame and stay solid
    high = ((score >= SOFT_SCORE) & (tpl > 0)).astype(np.uint8)
    n_, lab_, _, _ = cv2.connectedComponentsWithStats(high)
    touch = np.unique(lab_[cv2.dilate((art > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0])
    high = np.isin(lab_, touch[touch > 0])
    bg = cv2.GaussianBlur(high.astype(np.float32), (0, 0), 6)
    bg = np.clip(bg * 1.5, 0, 1)
    if protect is not None:  # number plates and discs stay solid: the scan's own number would show
        bg = bg * (1 - protect)
    soft = alpha.astype(np.float32) * (1 - bg + bg * ramp)
    return np.minimum(alpha, soft).astype(alpha.dtype)


def inpaint(img, mask, radius=7):
    return cv2.inpaint(img.clip(0, 255).astype(np.uint8), mask.astype(np.uint8) * 255,
                       radius, cv2.INPAINT_TELEA).astype(np.float32)


def feather(r, edge=6):
    h, w = r[3] - r[1], r[2] - r[0]
    m = np.zeros((h, w), np.float32)
    m[edge:-edge, edge:-edge] = 1
    return cv2.GaussianBlur(m, (0, 0), edge / 2)[..., None]


def unsharp(img, sigma=1.0, amount=0.6):
    return img + amount * (img - cv2.GaussianBlur(img, (0, 0), sigma))


def sphere_parts(group_medians, art, layout):
    """Pixels where the sphere medians differ in colour, cleaned up, plus the text areas."""
    spheres = [s for s in group_medians if s != "neutral"]
    # colour only (Lab a, b) on blurred medians: brightness and edge differences from scan
    # sharpness are not sphere colour
    labs = np.stack([lab(cv2.GaussianBlur(group_medians[s], (0, 0), 3))[..., 1:] for s in spheres])
    dev = np.linalg.norm(labs - labs.mean(axis=0), axis=3).max(axis=0)
    m = ((dev > SPHERE_DIFF) & (art == 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 150:  # specks from scan noise
            m[lab_ == i] = 0
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    for name, r in LIGHT[layout].items():
        ys, xs = sl(r)
        # text boxes are always the sphere's; the shared scrolls always the base's
        m[ys, xs] = 0 if name in SHARED else 1
    for cx, cy, rx, ry in DARK[layout].values():
        cv2.ellipse(m, (cx, cy), (rx + 6, ry + 6), 0, 0, 360, 0, -1)
    ys, xs = sl(TYPE_BAR)
    m[ys, xs] = 0
    return m > 0


def frame_reaching_in(img, r, big, text_areas=(), crop=None):
    """In area r (inside the larger area big): the dark shapes that are connected to the outside
    of r and of the other text areas (text runs on into those), holes and their light inner parts
    included. Returns a mask in the coordinates of crop (default r)."""
    bx0, by0 = big[0], big[1]
    reg = img[sl(big)]
    grey = cv2.cvtColor(reg.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    dark = (ink_mask(reg, 30) | (grey < 110)).astype(np.uint8)
    inside = np.zeros(dark.shape, bool)
    for a in (r, *text_areas):
        inside[max(a[1] - by0, 0):max(a[3] - by0, 0), max(a[0] - bx0, 0):max(a[2] - bx0, 0)] = True
    n, lab = cv2.connectedComponents(dark)
    outside_ids = np.unique(lab[~inside & (dark > 0)])
    frame = np.isin(lab, outside_ids[outside_ids > 0]).astype(np.uint8)
    frame = cv2.morphologyEx(frame, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    frame = cv2.dilate(frame, np.ones((5, 5), np.uint8)) > 0
    c = crop or r
    return frame[c[1] - by0:c[3] - by0, c[0] - bx0:c[2] - bx0]


def most_consistent(files, art, n=MAX_PER_SPHERE, scale=8):
    """The scans by closeness to the median of all, closest first: frame and parchment (not the
    art) in Lab, small and blurred, so text and grain hardly count and exposure, tint and print
    differences do. The first n are reported."""
    if len(files) <= 1:
        return files
    keep = cv2.resize((art == 0).astype(np.uint8), None, fx=1 / scale, fy=1 / scale,
                      interpolation=cv2.INTER_NEAREST) > 0
    descs = []
    for f in files:
        small = cv2.resize(read(f), None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        descs.append(lab(cv2.GaussianBlur(small, (0, 0), 1.5))[keep])
    descs = np.stack(descs)
    med = np.median(descs, axis=0)
    dist = np.abs(descs - med).mean(axis=(1, 2))
    order = np.argsort(dist)
    picked = [files[i] for i in sorted(order[:n])]
    print(f"    {len(files)} scans, kept {', '.join(f.name[:5] for f in picked)} "
          f"(distance {dist[order[:n]].max():.1f}, all: median {np.median(dist):.1f}, worst {dist.max():.1f})")
    return [files[i] for i in order]


def colour_match(raw, px):
    """Every card onto one reference for the layout: the average over all cards on pixels px."""
    allc = np.concatenate(list(raw.values()))
    ref_mean = np.mean([c[px].mean(0) for c in allc], axis=0)
    ref_std = np.mean([c[px].std(0) for c in allc], axis=0)
    return {s: match_to(st, px, ref_mean, ref_std) for s, st in raw.items()}


done = []
slots = {}
for layout_dir in sorted((OUT / "aligned").iterdir()):
    layout = layout_dir.name
    if ONLY and layout not in ONLY or layout not in LIGHT:
        continue
    files = [f for f in sorted(layout_dir.glob("*.png")) if "(errata)" not in f.name]
    art = cv2.imread(str(OUT / "masks" / f"{layout}_art.png"), cv2.IMREAD_GRAYSCALE)
    score = cv2.imread(str(OUT / "masks" / f"{layout}_score.png"), cv2.IMREAD_GRAYSCALE)
    frame_px = (score < 40) & (art == 0)

    by_sphere = {}
    for f in files:
        by_sphere.setdefault(sphere_of(card_of(f)), []).append(f)
    # memory: every card is held several times over, so at most MAX_PER_SPHERE per sphere: the
    # ones that agree best with the rest (scans of 71 packs differ in exposure, tint, texture)
    ranked = {s: most_consistent(fs, art) for s, fs in by_sphere.items() if s in SPHERES and (len(fs) >= 3 or s in ("neutral", "fellowship", "baggins"))}  # few cards: Gandalf alone, the saga spheres
    raw = {s: np.stack([read(f) for f in fs[:MAX_PER_SPHERE]]) for s, fs in ranked.items()}
    # the text boxes from more scans (rows BOX_ROWS only): with 10, the lines of text, which sit
    # at the same height on every card, cover some pixels on all of them, just as a watermark
    # does; with 30 only the watermark is on every scan
    by0 = min(r[1] for n_, r in LIGHT[layout].items() if n_ not in SHARED) - BOX_PAD
    box_raw = {s: np.stack([read(f)[by0:BOX_FLOOR] for f in fs[:MAX_BOX_SCANS]]) for s, fs in ranked.items()}

    # 1 + 2: find the sphere parts on colour-matched scans, then match on the rest of the frame
    px = frame_px
    for _ in range(2):
        groups = colour_match(raw, px)
        group_medians = {s: np.median(st, axis=0) for s, st in groups.items()}
        parts = sphere_parts(group_medians, art, layout)
        px = frame_px & ~parts
    groups = colour_match(raw, px)
    cv2.imwrite(str(OUT / "masks" / f"{layout}_sphere.png"), parts.astype(np.uint8) * 255)

    # 3: the shared base
    everything = np.concatenate(list(groups.values()))
    base = np.median(everything, axis=0)
    shared_clean = {}
    for name, r in LIGHT[layout].items():
        if name in SHARED:
            ys, xs = sl(r)
            clean, holes = masked_median(everything[:, ys, xs], 30)
            clean = inpaint(clean, holes, 7)
            clean = inpaint(clean, ink_mask(clean, 30), 5)
            shared_clean[name] = inpaint(clean, ink_mask(clean, 12), 5)
    oval = np.zeros(base.shape[:2], np.uint8)
    for cx, cy, rx, ry in DARK[layout].values():
        cv2.ellipse(oval, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    slots_clean = base.copy()
    for cx, cy, rx, ry in DARK[layout].values():
        x0, y0, x1, y1 = cx - rx - 100, max(cy - ry - 100, 0), cx + rx + 100, cy + ry + 100
        patch = np.ascontiguousarray(base[y0:y1, x0:x1].clip(0, 255).astype(np.uint8))
        slots_clean[y0:y1, x0:x1] = lama.fill(patch, np.ascontiguousarray(oval[y0:y1, x0:x1]))
    discs, disc_w = digit_free_discs(files, layout, slots_clean)
    protect = np.zeros(base.shape[:2], np.uint8)  # soft_edges keeps off these, with room to spare
    for cx, cy, rx, ry in DARK[layout].values():
        cv2.ellipse(protect, (cx, cy), (rx + 35, ry + 30), 0, 0, 360, 255, -1)
    for x0, y0, x1, y1 in LIGHT.get(layout, {}).values():  # title bars and text boxes too: the scan's
        cv2.rectangle(protect, (x0 - 20, y0 - 20), (x1 + 20, y1 + 20), 255, -1)  # own text would show
    protect = cv2.GaussianBlur(protect.astype(np.float32) / 255, (0, 0), 6)
    slot_area = cv2.GaussianBlur(cv2.dilate(oval, np.ones((7, 7), np.uint8)).astype(np.float32) / 255,
                                 (0, 0), 2)[..., None]
    part_blend = cv2.GaussianBlur(parts.astype(np.float32), (0, 0), 3)[..., None]

    # 4: per sphere
    for sphere, stack in groups.items():
        smed = np.median(stack, axis=0)
        tpl = part_blend * smed + (1 - part_blend) * base
        # text boxes come from the scans as they are: the colour match is measured on the dark
        # frame and flattens the parchment's tint and its fade towards the edges
        # the whole parchment, up to the frame and the light inside of the type bar, too
        rstack = box_raw[sphere]   # rows by0 .. BOX_FLOOR
        rmed = tpl.copy()
        rmed[by0:BOX_FLOOR] = np.median(rstack, axis=0)
        if (layout, sphere) in OWN_SCANS_BOX and len(rstack) >= 2:  # each pixel from the scan without text there
            rs = np.asarray(rstack, np.float32)
            lum = rs.mean(-1)
            k = np.exp((lum - lum.max(0, keepdims=True)) / 6)  # soft: the lightest scan wins (text is dark)
            k = np.stack([cv2.GaussianBlur(k[i], (0, 0), 1.5) for i in range(len(k))])
            rmed[by0:BOX_FLOOR] = (rs * k[..., None]).sum(0) / k.sum(0)[..., None]
        boxes, box_area = tpl.copy(), np.zeros(tpl.shape[:2], np.float32)
        bright = cv2.cvtColor(rmed.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY) > 150
        H_, W_ = tpl.shape[:2]
        bigs = {}
        for name, r in LIGHT[layout].items():
            if name in SHARED:
                ys, xs = sl(r)
                f = feather(r)
                tpl[ys, xs] = f * shared_clean[name] + (1 - f) * tpl[ys, xs]
                continue
            # around the text, up to and over the frame: the scans' own median as it is (tint,
            # fade, and the frame's lines, twine and corners untouched)
            x0, y0, x1, y1 = r
            low = BOX_FLOOR if y1 >= 1850 else y1 + BOX_PAD
            big = [max(x0 - BOX_PAD, 0), max(y0 - BOX_PAD, 0), min(x1 + BOX_PAD, W_), min(low, H_)]
            boxes[sl(big)] = rmed[sl(big)]
            box_area[sl(big)] = 1
            bigs[name] = big
        # then the text itself (after every margin: a margin must not cover a cleaned area)
        for name, big in bigs.items():
            x0, y0, x1, y1 = r = LIGHT[layout][name]
            # the text itself. The frame reaches into the text area (lines, twine, corner pieces,
            # the medallion's point): every dark shape there that is connected to the frame
            # outside the area is frame and stays as it is; text never touches the outside
            # a little past the area's edge, so text running into a neighbouring area is cleaned
            # up to its edge too (the frame is kept by frame_reaching_in all the same)
            re = [max(x0 - 15, big[0]), max(y0 - 15, big[1]), min(x1 + 15, big[2]), min(y1 + 15, big[3])]
            ys, xs = sl(re)
            fixed, holes, _ = clean_box(rstack[:, ys.start - by0:ys.stop - by0, xs])
            frame = frame_reaching_in(rmed, r, big, [a for n_, a in LIGHT[layout].items() if n_ not in SHARED], re)
            # where every scan has a mark (holes) the median is that mark: the faint watermark
            # stays; print every card has there ("Attach to a") is crisp and dark and goes
            shared_print = cv2.dilate((holes & ink_mask(fixed, 80)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            fixed = inpaint(fixed, ((ink_mask(fixed, 40) & ~holes) | shared_print) & ~frame, 7)
            fixed = np.where(frame[..., None], rmed[ys, xs], fixed)
            f = feather(re, 6)
            boxes[ys, xs] = f * fixed + (1 - f) * boxes[ys, xs]
        # the type bar's light inside, its word left alone
        ys, xs = sl(TYPE_BAR)
        tb = bright[ys, xs]
        boxes[ys, xs] = np.where(tb[..., None], rmed[ys, xs], boxes[ys, xs])
        box_area[ys, xs] = np.maximum(box_area[ys, xs], tb)
        if layout in BOX_KEEP_OUT:
            cx, cy, rr = BOX_KEEP_OUT[layout]
            cv2.circle(box_area, (cx, cy), rr, 0, -1)
        box_area = cv2.GaussianBlur(box_area, (0, 0), 4)[..., None]
        tpl = box_area * boxes + (1 - box_area) * tpl
        tpl = slot_area * slots_clean + (1 - slot_area) * tpl
        tpl = disc_w * discs + (1 - disc_w) * tpl
        ys, xs = sl(FOOTER_NUMBER)
        tpl[ys, xs] = 0
        tpl = unsharp(tpl).clip(0, 255).astype(np.uint8)

        if layout in HARD_EDGE:  # the frame runs all round the art: no fade, only a short soft edge
            n_, lab_, st_, _ = cv2.connectedComponentsWithStats((art > 0).astype(np.uint8))
            art_h = art.copy()
            am = DATA / "frame_marks" / f"{layout}_art.png"  # areas marked as art by hand always stay art
            hand_art = cv2.imread(str(am), cv2.IMREAD_GRAYSCALE) > 127 if am.exists() else np.zeros(art.shape, bool)
            for i in range(1, n_):  # stray specks of "art" in the frame (a line in the footer) are frame
                if st_[i, cv2.CC_STAT_AREA] < 5000 and not hand_art[lab_ == i].any():
                    art_h[lab_ == i] = 0
            alpha = 255 - cv2.GaussianBlur(art_h, (0, 0), HARD_EDGE[layout])
        else:
            alpha = 255 - cv2.GaussianBlur(art, (0, 0), 1.5)
            # areas marked by hand as template never get the fade (the marks decide there)
            marked = np.zeros(art.shape, np.float32)
            for name in (f"{layout}.png", f"{layout}_{sphere}.png"):
                mp = DATA / "frame_marks" / name
                if mp.exists():
                    marked = np.maximum(marked, cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255)
            marked = cv2.GaussianBlur(marked, (0, 0), 2)
            alpha = soft_edges(alpha, art, score, np.maximum(protect, marked))
        soft_alpha = alpha.copy()  # the layout's marks again for neutral (below) must keep this fade
        if sphere == "neutral":
            # no sphere medallion: the art shows there (attachments: their twisted pillar runs on
            # down instead). Where the neutral cards' own frame differs from the shared one, it
            # takes the neutral cards' median; where the neutral cards also differ from each
            # other, the art shows
            def spread(st):
                g = np.stack([cv2.cvtColor(c.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY) for c in st])
                return cv2.GaussianBlur(g.astype(np.float32).std(axis=0), (0, 0), 3)
            own = cv2.GaussianBlur(np.linalg.norm(lab(smed) - lab(base), axis=2), (0, 0), 3)
            own = ((own > 15) & (art == 0)).astype(np.float32)
            for r in LIGHT[layout].values():
                ys, xs = sl(r)
                own[ys, xs] = 0
            own[2000:] = 0
            for cx, cy, rx, ry in DARK[layout].values():  # number slots stay the shared ones
                cv2.ellipse(own, (cx, cy), (rx + 15, ry + 15), 0, 0, 360, 0, -1)
            own_hard = own > 0
            own = cv2.GaussianBlur(cv2.morphologyEx(own, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), (0, 0), 2)[..., None]
            tpl = (own * unsharp(smed) + (1 - own) * tpl).clip(0, 255).astype(np.uint8)
            others = np.median([spread(groups[s]) for s in groups if s != "neutral"], axis=0)
            sp = spread(stack)
            hole = (((sp > 15) & (others < 12)) | (own_hard & (sp > 9))) & (art == 0)
            for cx, cy, rx, ry in DARK[layout].values():
                cv2.ellipse(hole.view(np.uint8), (cx, cy), (rx + 15, ry + 15), 0, 0, 360, 0, -1)
            hole = hole.astype(np.uint8)
            for r in LIGHT[layout].values():  # text areas are never holes
                ys, xs = sl(r)
                hole[ys, xs] = 0
            hole[2000:] = 0
            hole = cv2.morphologyEx(hole, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            n_, lab_, st_, _ = cv2.connectedComponentsWithStats(hole)
            for i in range(1, n_):
                if st_[i, cv2.CC_STAT_AREA] < 800:
                    hole[lab_ == i] = 0
            alpha = np.minimum(alpha, 255 - cv2.GaussianBlur(hole * 255, (0, 0), 2))
            print(f"  neutral {layout}: {int(hole.sum())} px of frame open for the art")
        # hand marks: the layout's frame marks again (the neutral opening must not undo them), then
        # those for this sphere only (data/frame_marks/<layout>_<sphere>.png, _art.png)
        for name, value in ((f"{layout}.png", 255), (f"{layout}_{sphere}.png", 255), (f"{layout}_{sphere}_art.png", 0)):
            if name == f"{layout}.png" and sphere != "neutral":
                continue
            mp = DATA / "frame_marks" / name
            if mp.exists():
                m = cv2.GaussianBlur(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (0, 0), 1.5)
                if name == f"{layout}.png":  # these went into the art mask already: keep soft_edges' fade
                    m = np.minimum(m, soft_alpha)
                alpha = np.maximum(alpha, m) if value else np.minimum(alpha, 255 - m)
        if layout in MARK_FADE and (MARK_FADE[layout] is None or sphere in MARK_FADE[layout]):
            # the marks' straight edges against the art: a soft transition
            for name in (f"{layout}.png", f"{layout}_{sphere}.png"):
                mp = DATA / "frame_marks" / name
                if mp.exists():
                    alpha = mark_fade.soften(alpha, cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE))
        if layout in SIDE_FADE:  # the margins beside the text box: art fading smoothly into template going down
            y0, y1, xl, xr = SIDE_FADE[layout]
            H_, W_ = alpha.shape
            ramp = np.clip((np.arange(H_, dtype=np.float32) - y0) / (y1 - y0), 0, 1)
            ramp = (ramp * ramp * (3 - 2 * ramp))[:, None] * 255
            side = np.zeros((H_, W_), np.float32)
            side[y0:, :xl] = 1
            side[y0:, xr:] = 1
            side = cv2.GaussianBlur(side, (0, 0), 4)
            alpha = (side * ramp + (1 - side) * alpha).clip(0, 255).astype(alpha.dtype)
            for suffix, value in (("", 255), ("_art", 0)):  # hand marks win over the fade
                mp = DATA / "frame_marks" / f"{layout}{suffix}.png"
                if mp.exists():
                    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
                    alpha[m] = value
        for axis, (cx, cy, rx, ry) in MIRROR.get(layout, []):  # the disc is symmetric: its left half from its right
            w = np.zeros(tpl.shape[:2], np.float32)
            cv2.ellipse(w, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
            w[:, axis - 4:] = 0
            w = cv2.GaussianBlur(w, (0, 0), 3)[..., None]
            flip = tpl.copy()
            x0 = axis - (rx + 20)
            flip[:, x0:axis] = tpl[:, axis:axis + (axis - x0)][:, ::-1]
            tpl = (w * flip + (1 - w) * tpl).clip(0, 255).astype(np.uint8)
        for cx, cy, rx, ry in GRAIN.get(layout, []):  # the print's fine texture back on the smooth disc
            g, have = disc_grain(layout_dir, (cx, cy, rx, ry))
            w = np.zeros(tpl.shape[:2], np.float32)
            cv2.ellipse(w, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
            w = (cv2.GaussianBlur(w, (0, 0), 4) * have)[..., None]
            tpl = (tpl.astype(np.float32) + GRAIN_GAIN * w * g).clip(0, 255).astype(np.uint8)
        for x0, y0, x1, y1 in ONE_SCAN.get(layout, []):  # lettering a few scans' median doubles: from one scan
            crops = np.stack([read(f)[y0:y1, x0:x1].astype(np.float32) for f in files])
            med = np.median(crops, 0)
            best = crops[int(np.argmin(np.abs(crops - med).mean((1, 2, 3))))]
            w = np.zeros(tpl.shape[:2], np.float32)
            w[y0 + 8:y1 - 8, x0 + 8:x1 - 8] = 1
            w = cv2.GaussianBlur(w, (0, 0), 3)[y0:y1, x0:x1, None]
            tpl[y0:y1, x0:x1] = (w * best + (1 - w) * tpl[y0:y1, x0:x1]).clip(0, 255).astype(np.uint8)
            print(f"  {layout}: lettering in {(x0, y0, x1, y1)} from one scan")
        for x0, y0, x1, y1 in SMOOTH.get(layout, []):  # too few cards to lose the text: each row's median
            row = np.median(tpl[y0:y1, x0:x1].astype(np.float32), axis=1, keepdims=True)
            w = np.zeros(tpl.shape[:2], np.float32)
            w[y0:y1, x0 + 20:x1 - 20] = 1
            w = cv2.GaussianBlur(w, (0, 0), 6)[..., None]
            flat = tpl.astype(np.float32).copy()
            flat[y0:y1, x0:x1] = row
            tpl = (w * flat + (1 - w) * tpl).clip(0, 255).astype(np.uint8)
        if len(stack) < 3:  # too few cards for the median to lose the text (after the neutral fill-in)
            tpl = few_cards_box(tpl, layout, sphere)
        out = TPL / f"{layout}_{sphere}.png"
        cv2.imwrite(str(out), np.dstack([tpl, alpha]))
        done.append(out)
        print(f"{layout:10} {sphere:10} from {len(stack)} cards + shared base of {len(everything)}")
    # spheres that take another sphere's mask (the user's choice): hero baggins/fellowship = hero neutral
    for sphere, src in MASK_FROM.get(layout, {}).items():
        dst, srcp = TPL / f"{layout}_{sphere}.png", TPL / f"{layout}_{src}.png"
        if dst.exists() and srcp.exists():
            t = cv2.imread(str(dst), cv2.IMREAD_UNCHANGED)
            t[..., 3] = cv2.imread(str(srcp), cv2.IMREAD_UNCHANGED)[..., 3]
            cv2.imwrite(str(dst), t)
            print(f"  {layout} {sphere}: mask of {layout} {src}")
    print(f"  {layout}: sphere parts are {parts[art == 0].mean():.1%} of the frame")
    slots[layout] = {"areas_x0_y0_x1_y1": {**LIGHT[layout], "card_number": FOOTER_NUMBER},
                     "number_ovals_cx_cy_rx_ry": DARK[layout]}

if ONLY and (TPL / "slots.json").exists():
    slots = {**json.loads((TPL / "slots.json").read_text()), **slots}
(TPL / "slots.json").write_text(json.dumps(slots, indent=1))

# overview: every template on a grey ground
tw = 300
th = int(tw * 2140 / 1568)
order = ["leadership", "tactics", "spirit", "lore", "neutral", "boon", "treasure", "encounter", "fellowship", "baggins"]
rows = ["hero", "ally", "event", "attachment", "treasure", "treasure-hobbit", "enemy", "location", "objective-location",
        "treachery", "objective", "objective-ally", "objective-ally-boon", "objective-hero"]  # objective-location: in the row list above
sheet = Image.new("RGB", (tw * len(order), (th + 16) * len(rows)), (90, 90, 90))
d = ImageDraw.Draw(sheet)
for p in done:
    layout, sphere = p.stem.split("_")
    im = Image.open(p).resize((tw, th), Image.LANCZOS)
    x, y = order.index(sphere) * tw, rows.index(layout) * (th + 16)
    sheet.paste(im, (x, y), im)
    d.text((x + 4, y + th + 2), p.stem, fill="white")
sheet.save(OUT / "templates_sheet.png")

import final_masks; final_masks.apply()  # the hand-finished masks are the alpha, as they are
