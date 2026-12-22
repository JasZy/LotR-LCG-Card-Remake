"""Inline text icons ([attack], [spirit]...), averaged from where they are printed on the scans.

1. Seed: a first image of each icon. willpower, attack, defense: the stat scroll of the hero
   template; sphere icons: the symbol in the sphere medallion of a template or scan (its shape,
   in ink); threat: the previous out/icons/threat.png.
2. For every card whose RingsDB text has the icon, its text box is searched for it at several
   sizes (normalised cross-correlation on ink); as many matches as the text has icons are cut out.
3. The cut-outs are brought to one height, lined up on the running mean, outliers dropped,
   then the median, sharpened. Steps 2-3 run twice, the second time with the new icon as seed.
Writes out/icons/<name>.png (alpha: ink coverage, trimmed) and prints sample counts.
Run: icons.py OUT [names]  (names, e.g. lore,spirit: only those, medians to OUT/_icons_dbg)
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import alias, card_of, layout_of

OUT = Path(sys.argv[1])
ICONS = OUT / "icons"
ICONS.mkdir(exist_ok=True)
H = 64             # height the averaged icons are made at
SIZES = range(30, 62, 3)  # icon heights (px) searched for on the scans
MIN_SCORE = 0.55
MIN_FOUND = 8   # fewer matches than this (or than half the cards with the icon): keep the seed
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None  # optional: just these icons
DEBUG = OUT / "_icons_dbg" if ONLY else None
if DEBUG:
    DEBUG.mkdir(exist_ok=True)
DEBUG_NAME = [""]
TEXT_AREA = {"hero": (140, 1350, 1410, 1890), "ally": (140, 1350, 1410, 1890),
             "event": (140, 1240, 1415, 1900), "attachment": (130, 1235, 1415, 1890)}
alias(TEXT_AREA)
STAT_ICONS = {"willpower": (375, 475), "attack": (375, 625), "defense": (375, 794)}  # centres in the hero
STAT_R = 70                                                                      # template's stat scroll
MEDALLION = (225, 1915, 72)  # the hero's sphere medallion (bottom left): centre and the symbol's radius
MEDALLION_SRC = {  # a hero template, or for spheres without one a hero scan
    "leadership": "templates/hero_leadership.png", "tactics": "templates/hero_tactics.png",
    "spirit": "templates/hero_spirit.png", "lore": "templates/hero_lore.png",
}
TEXT_SEED = {  # spheres without a template: one inline icon on a scan, its centre
    "fellowship": ("aligned/event/143013 - The Three Hunters.png", 812, 1377),
    "baggins": ("aligned/event/131019 - Burglar Baggins.png", 570, 1515),
}


POINT_SYMMETRIC = {"spirit"}  # the star's lower spike falls outside the cut-outs: rebuilt from the upper


def point_symmetric(a):
    """The icon and its 180-degree turn about its centre (the mean of its small round dots),
    together: what a cut-out lost on one side comes back from the other."""
    n, _, st, cen = cv2.connectedComponentsWithStats((a > 0.4).astype(np.uint8))
    dots = [cen[i] for i in range(1, n) if 15 <= st[i, cv2.CC_STAT_AREA] <= 400
            and 0.6 < st[i, cv2.CC_STAT_WIDTH] / st[i, cv2.CC_STAT_HEIGHT] < 1.6]
    if len(dots) < 4:
        return a
    cx, cy = np.mean(dots, axis=0)
    r = int(np.ceil(max(cx, cy, a.shape[1] - cx, a.shape[0] - cy))) + 2
    canvas = np.zeros((2 * r, 2 * r), np.float32)
    ox, oy = int(round(r - cx)), int(round(r - cy))
    canvas[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    both = np.maximum(canvas, canvas[::-1, ::-1])
    ys, xs = np.nonzero(both > 0.05)
    return both[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def ink(img):
    """Dark ink on light parchment, 0..1."""
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
    return np.clip((bg - lum - 20) / 120, 0, 1)


def trim(a, thr=0.05):
    ys, xs = np.nonzero(a > thr)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def central(mask, r):
    """The pieces of mask near the middle of a (2r x 2r) crop, holes filled."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = np.zeros(mask.shape, bool)
    for i in range(1, n):
        if np.hypot(cen[i][0] - r, cen[i][1] - r) < r * 0.6 and st[i, 4] > 30:
            keep |= lab == i
    return keep


ICON_MARGIN = {"lore": 0.35}  # icons with separate parts beside the main shape (the book's page edges):
                              # the box the parts may lie in is widened by this share of its width


def icon_only(a, thr=0.3, margin=0.0):
    """The largest piece of ink and the pieces inside its box: no neighbouring letters or commas."""
    n, lab, st, cen = cv2.connectedComponentsWithStats((a > thr).astype(np.uint8))
    if n < 2:
        return a
    big = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h = st[big, :4]
    x, w = x - w * margin, w * (1 + 2 * margin)
    keep = np.zeros(a.shape, bool)
    for i in range(1, n):
        if x <= cen[i][0] <= x + w and y <= cen[i][1] <= y + h and (i == big or st[i, 4] >= 40 or margin == 0):
            keep |= lab == i
    return np.where(cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, a, 0)


def seed_from_stats(name):
    """The black stat icon on the scroll: dark pixels against the parchment."""
    cx, cy = STAT_ICONS[name]
    r = STAT_R
    lum = cv2.cvtColor(read(OUT / "templates" / "hero_leadership.png")[cy - r:cy + r, cx - r:cx + r],
                       cv2.COLOR_BGR2GRAY).astype(np.float32)
    a = np.clip((np.percentile(lum, 90) - lum - 40) / 80, 0, 1)
    keep = cv2.dilate(central(a > 0.5, r).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return trim(np.where(keep, a, 0))


def seed_from_text(name):
    """One inline icon printed in a text box: the ink near the given centre."""
    src, cx, cy = TEXT_SEED[name]
    r = 45
    a = ink(read(OUT / src)[cy - 3 * r:cy + 3 * r, cx - 3 * r:cx + 3 * r])[2 * r:4 * r, 2 * r:4 * r]
    keep = cv2.dilate(central(a > 0.4, r).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return trim(np.where(keep, a, 0))


def seed_from_medallion(name):
    """The sphere symbol: the pixels inside the medallion in the symbol's colour, as solid ink."""
    cx, cy, r = MEDALLION
    img = read(OUT / MEDALLION_SRC[name])[cy - r:cy + r, cx - r:cx + r]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    disc = np.zeros(sat.shape, np.uint8)
    cv2.circle(disc, (r, r), r - 4, 1, -1)
    strong = (sat > 120) & (val > 90) & (disc > 0)
    ang = h[strong] * np.pi / 90  # the symbol's colour: a circular mean, red wraps around 0
    hue = (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * 90 / np.pi) % 180
    dh = np.minimum(abs(h - hue), 180 - abs(h - hue))
    a = np.clip((sat - 70) / 60, 0, 1) * np.clip((val - 50) / 50, 0, 1) * (dh < 15) * disc
    keep = central(cv2.morphologyEx((a > 0.4).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0, r)
    return trim(cv2.GaussianBlur(icon_only(keep.astype(np.float32)), (0, 0), 1.0))


def find(region_ink, icon, count):
    """The best `count` places of icon in region_ink, over the sizes: (score, x, y, h) each."""
    found = []
    for h in SIZES:
        t = cv2.resize(icon, (max(4, round(icon.shape[1] * h / icon.shape[0])), h), interpolation=cv2.INTER_AREA)
        if t.shape[0] >= region_ink.shape[0] or t.shape[1] >= region_ink.shape[1]:
            continue
        r = cv2.matchTemplate(region_ink, t, cv2.TM_CCOEFF_NORMED)
        # correlation is high on almost empty parchment too: the window must hold about as much ink
        th, tw = t.shape
        S = cv2.integral(region_ink)
        dens = (S[th:, tw:] - S[:-th, tw:] - S[th:, :-tw] + S[:-th, :-tw]) / (th * tw)
        r[(dens < 0.6 * t.mean()) | (dens > 1.6 * t.mean())] = -1
        for _ in range(count):
            _, sc, _, (x, y) = cv2.minMaxLoc(r)
            if sc < MIN_SCORE:
                break
            found.append((sc, x, y, h, t.shape[1]))
            r[max(0, y - h // 2):y + h // 2, max(0, x - t.shape[1] // 2):x + t.shape[1] // 2] = -1
    found.sort(reverse=True)
    best = []
    for f in found:  # the same spot at another size is the same icon
        if all(abs(f[1] - b[1]) > b[4] * 0.6 or abs(f[2] - b[2]) > b[3] * 0.6 for b in best):
            best.append(f)
        if len(best) == count:
            break
    return best


def collect(name, icon, scans):
    cuts = []
    for f, text in scans:
        count = text.count(f"[{name}]")
        x0, y0, x1, y1 = TEXT_AREA[layout_of(card_of(f))]
        reg = ink(read(f)[y0:y1, x0:x1])
        for sc, x, y, h, w in find(reg, icon, count):
            pad = h // 4
            c = reg[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
            c = cv2.resize(c, None, fx=H / h, fy=H / h, interpolation=cv2.INTER_CUBIC)
            cuts.append(c)
    return cuts


def average(cuts):
    S = int(H * 2)
    def place(c, dx=0.0, dy=0.0):
        m = cv2.moments(c)
        cx, cy = m["m10"] / max(m["m00"], 1e-6), m["m01"] / max(m["m00"], 1e-6)
        M = np.float32([[1, 0, S / 2 - cx + dx], [0, 1, S / 2 - cy + dy]])
        return cv2.warpAffine(c, M, (S, S), flags=cv2.INTER_LINEAR)
    imgs = [place(c) for c in cuts]
    mean = np.mean(imgs, axis=0)
    for _ in range(2):
        for i, im in enumerate(imgs):
            (sx, sy), _ = cv2.phaseCorrelate(im.astype(np.float64), mean.astype(np.float64))
            if abs(sx) < H * 0.2 and abs(sy) < H * 0.2:
                imgs[i] = cv2.warpAffine(im, np.float32([[1, 0, sx], [0, 1, sy]]), (S, S))
        mean = np.mean(imgs, axis=0)
    def ncc(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
    keep = [im for im in imgs if ncc(im, mean) > 0.7] or imgs
    med = np.median(keep, axis=0) if len(keep) >= 3 else np.mean(keep, axis=0)
    sharp = np.clip((med - 0.5) * 2.5 + 0.5, 0, 1)
    # only the icon: the pieces of ink that touch the middle, not neighbouring letters
    n, lab, st, cen = cv2.connectedComponentsWithStats((sharp > 0.3).astype(np.uint8))
    keepm = np.zeros_like(sharp)
    for i in range(1, n):
        if abs(cen[i][0] - S / 2) < H * 0.75 and abs(cen[i][1] - S / 2) < H * 0.6 and st[i, 4] > 15:
            keepm[lab == i] = 1
    sharp = icon_only(sharp * cv2.dilate(keepm, np.ones((3, 3), np.uint8)), margin=ICON_MARGIN.get(DEBUG_NAME[0], 0.0))
    if DEBUG:
        cv2.imwrite(str(DEBUG / f"{DEBUG_NAME[0]}_median.png"), (med * 255).clip(0, 255).astype(np.uint8))
    return trim(cv2.GaussianBlur(sharp, (0, 0), 0.5)), len(keep), len(cuts)


scans_by_icon = {}
for f in sorted((OUT / "aligned").glob("*/*.png")):
    text = card_of(f).get("text") or ""
    for name in set(re.findall(r"\[([a-z]+)\]", text)):
        scans_by_icon.setdefault(name, []).append((f, text))

for name, scans in sorted(scans_by_icon.items()):
    if ONLY and name not in ONLY:
        continue
    DEBUG_NAME[0] = name
    if name in STAT_ICONS:
        icon = seed_from_stats(name)
    elif name in MEDALLION_SRC:
        icon = seed_from_medallion(name)
    elif name in TEXT_SEED:
        icon = seed_from_text(name)
    elif (ICONS / f"{name}.png").exists():
        icon = cv2.imread(str(ICONS / f"{name}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    else:
        print(f"{name:10} no seed, skipped ({len(scans)} cards)")
        continue
    seed, used, total = icon, 0, 0
    for _ in range(2):
        cuts = collect(name, icon, scans)
        if len(cuts) < min(MIN_FOUND, max(3, len(scans) // 2)):
            break
        try:
            new, used, total = average(cuts)
        except ValueError:
            break
        # a sensible icon is roughly as tall as wide and fills its height: else keep what we had
        if new.shape[0] < 0.6 * H or not 0.4 < new.shape[1] / new.shape[0] < 2.0:
            print(f"{name:10} averaged icon rejected: {new.shape[1]}x{new.shape[0]}")
            break
        icon = new
    if icon is seed:
        print(f"{name:10} averaging gave no good icon ({total} found), kept the seed")
    if name in POINT_SYMMETRIC:
        icon = point_symmetric(icon)
    cv2.imwrite(str(ICONS / f"{name}.png"), (icon * 255).astype(np.uint8))
    print(f"{name:10} from {used}/{total} found on {len(scans)} cards, {icon.shape[1]}x{icon.shape[0]}")
