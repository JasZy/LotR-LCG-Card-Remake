"""One set icon per pack, averaged from that pack's scans.

The icon sits at a fixed place in the footer, just left of the card number (white on black).
Per pack: the box cut from every aligned scan of the pack, lined up on the running mean by
phase correlation, outliers dropped, the median, sharpened.
Writes out/seticons/<pack code>.png (alpha, trimmed) and prints sample counts.
Run: seticons.py OUT
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import card_of

OUT = Path(sys.argv[1])
DST = OUT / "seticons"
DST.mkdir(exist_ok=True)
BOX = (1230, 2006, 1290, 2060)  # x0 y0 x1 y1 around the icon


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def white(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.clip((g - 40) / 170, 0, 1)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


by_pack = {}
for f in sorted((OUT / "aligned").glob("*/*.png")):
    by_pack.setdefault(card_of(f)["pack_code"], []).append(f)

x0, y0, x1, y1 = BOX
for pack, fs in sorted(by_pack.items()):
    crops = [white(read(f)[y0:y1, x0:x1]) for f in fs]
    up = [cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC) for c in crops]  # sub-pixel
    mean = np.mean(up, axis=0)
    for _ in range(3):
        for i, c in enumerate(up):
            (sx, sy), _ = cv2.phaseCorrelate(c.astype(np.float64), mean.astype(np.float64))
            if abs(sx) < 30 and abs(sy) < 30:
                up[i] = cv2.warpAffine(c, np.float32([[1, 0, sx], [0, 1, sy]]), (c.shape[1], c.shape[0]))
        mean = np.mean(up, axis=0)
    keep = [c for c in up if ncc(c, mean) > 0.6] or up
    med = np.median(keep, axis=0) if len(keep) >= 3 else np.mean(keep, axis=0)
    sharp = np.clip((med - 0.5) * 2.2 + 0.5, 0, 1)
    sharp = cv2.GaussianBlur(sharp, (0, 0), 0.8)
    # the icon only: pieces near the middle of the box (not the number's first digit)
    n, lab, st, cen = cv2.connectedComponentsWithStats((sharp > 0.3).astype(np.uint8))
    h, w = sharp.shape
    keepm = np.zeros_like(sharp, bool)
    for i in range(1, n):
        if abs(cen[i][0] - w / 2) < w * 0.35 and st[i, 4] > 30:
            keepm |= lab == i
    sharp = np.where(cv2.dilate(keepm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, sharp, 0)
    ys, xs = np.nonzero(sharp > 0.05)
    if not len(xs):
        print(f"{pack:6} nothing found ({len(fs)} scans)")
        continue
    icon = sharp[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cv2.imwrite(str(DST / f"{pack}.png"), (icon * 255).astype(np.uint8))
    print(f"{pack:6} from {len(keep)}/{len(fs)} scans")
