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
from PIL import Image, ImageDraw

import lama
from cards import alias, card_of, sphere_of

OUT = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None  # optional: just these layouts
TPL = OUT / "templates"
TPL.mkdir(exist_ok=True)

# card pixels, x0 y0 x1 y1
LIGHT = {  # text areas on parchment: cleaned by ink removal
    "hero": {"stats": [255, 420, 322, 830], "title": [335, 1243, 1190, 1326], "text": [150, 1362, 1400, 1790],
             "text_bottom": [310, 1790, 1400, 1880]},  # the sphere icon sits bottom left
    "ally": {"stats": [255, 420, 322, 830], "title": [335, 1243, 1190, 1326], "text": [150, 1362, 1400, 1880]},
    "event": {"title": [188, 320, 292, 990], "text": [150, 1250, 1410, 1895]},
    "attachment": {"title": [420, 165, 1260, 250], "text": [140, 1245, 1410, 1885]},
}
SHARED = {"title", "stats"}  # look the same in every sphere: cleaned once from all cards
DARK = {  # number slots: centre and radii of the oval the digit and its dark glow sit in;
          # filled by LaMa from the slot around it
    "hero": {"threat": [345, 233, 58, 50], "hit_points": [340, 1106, 72, 86]},
    "ally": {"cost": [343, 221, 74, 82], "hit_points": [340, 1106, 72, 86]},
    "event": {"cost": [240, 228, 62, 94]},
    "attachment": {"cost": [245, 252, 70, 86]},
}
alias(LIGHT, DARK)
TYPE_BAR = [470, 1900, 1110, 1990]  # "HERO", "ALLY"...: the same in every sphere
BOX_PAD = 45   # the parchment runs on this far past the text areas, to the frame
BOX_FLOOR = 2000  # text areas ending low: their parchment runs down to the frame, beside the type bar
BOX_KEEP_OUT = {"hero": (225, 1915, 115)}  # the sphere medallion next to the hero's text: not parchment
FOOTER_NUMBER = [1272, 2005, 1345, 2065]
MAX_PER_SPHERE = 10
MAX_BOX_SCANS = 30  # text boxes: more scans, rows only
SPHERES = ("leadership", "tactics", "spirit", "lore", "neutral", "boon")  # fellowship, baggins: later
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
    if ONLY and layout not in ONLY:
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
    ranked = {s: most_consistent(fs, art) for s, fs in by_sphere.items() if s in SPHERES and len(fs) >= 3}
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
        ys, xs = sl(FOOTER_NUMBER)
        tpl[ys, xs] = 0
        tpl = unsharp(tpl).clip(0, 255).astype(np.uint8)

        alpha = 255 - cv2.GaussianBlur(art, (0, 0), 1.5)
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
        out = TPL / f"{layout}_{sphere}.png"
        cv2.imwrite(str(out), np.dstack([tpl, alpha]))
        done.append(out)
        print(f"{layout:10} {sphere:10} from {len(stack)} cards + shared base of {len(everything)}")
    print(f"  {layout}: sphere parts are {parts[art == 0].mean():.1%} of the frame")
    slots[layout] = {"areas_x0_y0_x1_y1": {**LIGHT[layout], "card_number": FOOTER_NUMBER},
                     "number_ovals_cx_cy_rx_ry": DARK[layout]}

if ONLY and (TPL / "slots.json").exists():
    slots = {**json.loads((TPL / "slots.json").read_text()), **slots}
(TPL / "slots.json").write_text(json.dumps(slots, indent=1))

# overview: every template on a grey ground
tw = 300
th = int(tw * 2140 / 1568)
order = ["leadership", "tactics", "spirit", "lore", "neutral", "boon"]
rows = ["hero", "ally", "event", "attachment", "treasure"]
sheet = Image.new("RGB", (tw * len(order), (th + 16) * len(rows)), (90, 90, 90))
d = ImageDraw.Draw(sheet)
for p in done:
    layout, sphere = p.stem.split("_")
    im = Image.open(p).resize((tw, th), Image.LANCZOS)
    x, y = order.index(sphere) * tw, rows.index(layout) * (th + 16)
    sheet.paste(im, (x, y), im)
    d.text((x + 4, y + th + 2), p.stem, fill="white")
sheet.save(OUT / "templates_sheet.png")
