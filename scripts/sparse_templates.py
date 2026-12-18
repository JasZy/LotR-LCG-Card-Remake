"""Templates for the spheres with too few scans for a median of their own.

Fellowship (7 heroes, 3 events, 3 attachments), baggins (2 heroes, 2 events) and the one neutral
hero (Gandalf, 142002). templates.py needs at least 3 consistent scans and cleans the text box
from 30; these get theirs put together from finished templates:
- the frame: a finished template of the same layout (DONOR)
- the sphere parts outside the text box (symbol, gems, coloured edges; masks/<layout>_sphere.png):
  the median of the sphere's own scans, colour-matched to the donor on the shared frame
- the text box parchment: a neutral template's (no watermark), shifted in Lab to the tint and
  brightness measured on the sphere's scans
Run after templates.py. Writes out/templates/<layout>_<sphere>.png.
Run: sparse_templates.py OUT
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import card_of, layout_of, sphere_of

OUT = Path(sys.argv[1])
TPL = OUT / "templates"
WANTED = [("hero", "fellowship"), ("event", "fellowship"), ("attachment", "fellowship"),
          ("hero", "baggins"), ("event", "baggins"), ("hero", "neutral")]
DONOR = "tactics"                                # frame, gems and slots come from this template
BOX_FROM = {"hero": "ally"}                      # no neutral hero template: the ally's parchment
BOX_PAD, BOX_FLOOR = 45, 2000                    # as templates.py: the parchment around the text
KEEP_OUT = {"hero": (225, 1915, 115)}
TYPE_BAR = [470, 1900, 1110, 1990]               # as templates.py
SYMBOL = {"hero": (224, 1914, 82), "event": (1344, 1114, 82), "attachment": (1344, 1114, 82)}  # medallion discs           # the hero's sphere medallion: not parchment
AREAS = {k: v["areas_x0_y0_x1_y1"] for k, v in json.loads((TPL / "slots.json").read_text()).items()}


def read(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flags)


def lab(img):
    return cv2.cvtColor((img.clip(0, 255) / 255).astype(np.float32), cv2.COLOR_BGR2Lab)


def bgr(lab_img):
    return cv2.cvtColor(lab_img.astype(np.float32), cv2.COLOR_Lab2BGR) * 255


def ink(img):
    """Text and other dark marks on parchment."""
    g = cv2.cvtColor(img.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g < cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32) - 18


def box_mask(layout, shape, keep_out=True):
    m = np.zeros(shape, np.uint8)
    for name, (x0, y0, x1, y1) in AREAS[layout].items():
        if name in ("title", "stats", "card_number"):
            continue
        low = BOX_FLOOR if y1 >= 1850 else y1 + BOX_PAD
        m[max(y0 - BOX_PAD, 0):low, max(x0 - BOX_PAD, 0):x1 + BOX_PAD] = 1
    if keep_out and layout in KEEP_OUT:
        cx, cy, r = KEEP_OUT[layout]
        cv2.circle(m, (cx, cy), r, 0, -1)
    return m > 0


def watermark(tpl, med, stack, layout, inner):
    """The sphere symbol faint in the text box, as the scans have it: its shape from the medallion
    (sharp there), its size and place matched on the scans' median, its strength measured there."""
    cx, cy, r = SYMBOL[layout]
    disc = med[cy - r:cy + r, cx - r:cx + r]
    hsv = cv2.cvtColor(disc.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    sym = ((hsv[..., 1] > 90) & (hsv[..., 2] > 110)).astype(np.uint8)
    round_ = np.zeros_like(sym)
    cv2.circle(round_, (r, r), r - 10, 1, -1)  # inside the medallion's rim
    sym = cv2.morphologyEx(sym * round_, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(sym)
    sym = np.isin(lab_, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 150]).astype(np.uint8)
    ys, xs = np.nonzero(sym)
    crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    # the symbol's inner detail (the ring's engraved runes, the pipe's highlights): its brightness
    # on the medallion, darker parts print fainter in the watermark
    v = hsv[..., 2].astype(np.float32)
    lo, hi = np.percentile(v[sym > 0], [5, 95])
    detail = (sym * (0.3 + 0.7 * np.clip((v - lo) / (hi - lo + 1e-3), 0, 1)))[crop]
    sym = sym[crop].astype(np.float32)

    # where the scans have it: darker than its surroundings (low-pass, text mostly averaged out)
    raw = np.median(stack, axis=0)
    g = cv2.cvtColor(raw.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.where(ink(raw), cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32), g)
    dark = cv2.GaussianBlur(g, (0, 0), 40) - cv2.GaussianBlur(g, (0, 0), 4)
    ys, xs = np.nonzero(inner)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    area = dark[y0:y1, x0:x1]
    best = (-1, None, None)
    for scale in np.arange(2.8, 4.41, 0.1):  # the scans: about 450-470 px across, 3-4 times the medallion
        t = cv2.GaussianBlur(cv2.resize(sym, None, fx=scale, fy=scale), (0, 0), 4)
        if t.shape[0] >= area.shape[0] or t.shape[1] >= area.shape[1]:
            continue
        res = cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED)
        # the symbol sits about in the middle of the text box: its centre within 150 px of it
        cxs = np.arange(res.shape[1]) + t.shape[1] / 2 - area.shape[1] / 2
        cys = np.arange(res.shape[0]) + t.shape[0] / 2 - area.shape[0] / 2
        res[(np.abs(cys)[:, None] > 150) | (np.abs(cxs)[None, :] > 150)] = -1
        _, v, _, loc = cv2.minMaxLoc(res)
        if v > best[0]:
            best = (v, scale, (x0 + loc[0], y0 + loc[1]))
    score, scale, (wx, wy) = best
    shape = cv2.resize(detail, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC).clip(0, 1)
    shape = cv2.GaussianBlur(shape, (0, 0), 1.0)
    # a faint filled shape, its inner detail (the ring's runes) from the medallion's light and dark
    # (drawn as line art instead, it looked far worse: user, 2026-12-17)
    shape = cv2.resize(detail, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC).clip(0, 1)
    shape = cv2.GaussianBlur(shape, (0, 0), 1.0)
    m = np.zeros(g.shape, np.float32)
    h, w = shape.shape
    m[wy:wy + h, wx:wx + w] = shape
    # its strength: a tenth of the way from the parchment to the symbol's colour, a little darker
    # (as on the scans where it can be measured: fellowship events, about -4 L, +4 a, +6 b)
    box_lab = lab(tpl)[inner].mean(0)
    s_lab = lab(disc)[(hsv[..., 1] > 90) & (hsv[..., 2] > 110) & (round_ > 0)].mean(0)
    delta = 0.15 * (s_lab - box_lab)
    delta[0] = min(delta[0], -4.5)
    t_lab = lab(tpl) + m[..., None] * delta
    return bgr(t_lab), f"scale {scale:.1f} at ({wx}, {wy}), match {score:.2f}, Lab change {delta.round(1)}"


for layout, sphere in WANTED:
    scans = [f for f in sorted((OUT / "aligned" / layout).glob("*.png"))
             if "(errata)" not in f.name and sphere_of(card_of(f)) == sphere and layout_of(card_of(f)) == layout]
    if not scans:
        print(f"{layout} {sphere}: no scans")
        continue
    donor = read(TPL / f"{layout}_{DONOR}.png", cv2.IMREAD_UNCHANGED)
    tpl, alpha = donor[..., :3].astype(np.float32), donor[..., 3]
    parts = cv2.imread(str(OUT / "masks" / f"{layout}_sphere.png"), cv2.IMREAD_GRAYSCALE) > 0
    art = alpha < 128
    no_medallion = sphere == "neutral" and layout in KEEP_OUT  # Gandalf: parchment and corner there
    lum = cv2.cvtColor(donor[..., :3], cv2.COLOR_BGR2GRAY)
    near = box_mask(layout, parts.shape, keep_out=not no_medallion)
    # the parchment: the sphere parts there, and all light pixels (the sphere mask leaves gaps
    # where the spheres happen to agree, which kept the donor's tint)
    box = near & (parts | (lum > 150)) & ~art
    for name in ("title", "stats"):  # the shared scrolls keep the donor's colours
        if name in AREAS[layout]:
            x0, y0, x1, y1 = AREAS[layout][name]
            box[max(y0 - 8, 0):y1 + 8, max(x0 - 8, 0):x1 + 8] = False
    # the light inside of the type bar: the donor's own (its word stays), tint moved
    tx0, ty0, tx1, ty1 = TYPE_BAR
    bar = np.zeros(parts.shape, bool)
    bar[ty0:ty1, tx0:tx1] = lum[ty0:ty1, tx0:tx1] > 150
    box &= ~bar
    if no_medallion:
        cx, cy, r = KEEP_OUT[layout]
        circle = np.zeros(parts.shape, np.uint8)
        cv2.circle(circle, (cx, cy), r, 1, -1)
        box |= (circle > 0) & ~art
    box_tpl = read(TPL / f"{BOX_FROM.get(layout, layout)}_neutral.png").astype(np.float32)

    stack = np.stack([read(f).astype(np.float32) for f in scans])
    # colour-match each scan to the donor on the shared frame (not sphere parts, not art)
    frame = ~parts & ~art
    frame[2000:] = False
    matched = []
    for s in stack:
        m = (s - s[frame].mean(0)) / (s[frame].std(0) + 1e-3) * tpl[frame].std(0) + tpl[frame].mean(0)
        matched.append(m)
    med = np.median(np.stack(matched), axis=0)

    # sphere parts outside the text box: the sphere's own (median of its scans)
    own = (parts & ~box & ~art).astype(np.float32)
    if layout in SYMBOL and not no_medallion:
        # the medallion's whole inner disc: the sphere mask misses symbol pixels that happen to
        # match the donor's (the bowl of the baggins pipe on the tactics medallion's black)
        cx, cy, r = SYMBOL[layout]
        cv2.circle(own, (cx, cy), r, 1.0, -1)
    own = cv2.GaussianBlur(own, (0, 0), 2)[..., None]
    tpl = own * med + (1 - own) * tpl

    # the text box: neutral parchment, moved to the scans' tint and brightness (Lab mean and
    # spread, measured on the parchment of the raw scans, text left out)
    inner = np.zeros(parts.shape, bool)
    for name, (x0, y0, x1, y1) in AREAS[layout].items():
        if name not in ("title", "stats", "card_number"):
            inner[y0:y1, x0:x1] = True
    want = np.concatenate([lab(s)[inner & ~ink(s)] for s in stack])
    src_lab = lab(box_tpl)
    have = src_lab[inner & ~ink(box_tpl)]
    # only the level moves: the box's own fade and texture are kept (the scans' spread includes
    # their text and watermark, and scaled up the parchment's blotches)
    moved = src_lab - have.mean(0) + want.mean(0)
    b = cv2.GaussianBlur(box.astype(np.float32), (0, 0), 4)[..., None]
    tpl = b * bgr(moved) + (1 - b) * tpl
    d_lab = lab(donor[..., :3].astype(np.float32))
    d_have = d_lab[inner & ~ink(donor[..., :3].astype(np.float32))]
    bar_moved = d_lab + (want.mean(0) - d_have.mean(0))
    b = cv2.GaussianBlur(bar.astype(np.float32), (0, 0), 1.5)[..., None]
    tpl = b * bgr(bar_moved) + (1 - b) * tpl

    if layout in SYMBOL and not no_medallion:
        tpl, info = watermark(tpl, med, stack, layout, inner)
        print(f"  {layout} {sphere} watermark: {info}")

    out = TPL / f"{layout}_{sphere}.png"
    cv2.imencode(".png", np.dstack([tpl.clip(0, 255).astype(np.uint8), alpha]))[1].tofile(str(out))
    print(f"{layout:10} {sphere:10} from {len(scans)} scans: box Lab {want.mean(0).round(1)}")
