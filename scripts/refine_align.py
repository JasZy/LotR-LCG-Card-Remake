"""refine_align.py - correct aligned scans that are stretched differently across than down.

Usage: python refine_align.py <out> [encounter] [--dry]

align.py fits one scale for both directions; a few scans are a percent or so narrower (or
shorter) than the reference, so one side of the frame lines up and the other is off by up to
20-40 px (the ally's sphere medallion doubled, a frame edge twice). This measures each aligned
scan against its template on the frame's left and right edges and its top and bottom, and
where they disagree by more than MIN_PX stretches the scan linearly in that direction so both
sides line up. The original aligned scan is kept in aligned_unrefined/. Writes refine.csv.
"""
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import card_of, sphere_of

OUT = Path(sys.argv[1])
ENC = "encounter" in sys.argv[2:]
DRY = "--dry" in sys.argv
BASE = OUT / "encounter" if ENC else OUT
MIN_PX = 3.0     # stretch only where the two sides disagree by more than this
MIN_RESP = 0.25  # phase correlation response: below it the measurement is not trusted
# frame strips measured (x0, x1, y0, y1) and the position the offset is taken at
LEFT, RIGHT = (60, 200, 1300, 1950), (1350, 1500, 1300, 1950)
TOP, BOTTOM = (60, 250, 60, 300), (300, 1300, 1880, 2010)


def grey(img):
    return (cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).astype(np.float32)


def shift(t, a, box):
    x0, x1, y0, y1 = box
    (dx, dy), r = cv2.phaseCorrelate(t[y0:y1, x0:x1], a[y0:y1, x0:x1])
    return dx, dy, r


def main():
    tpl_dir = BASE / "templates"
    rows, cache = [], {}
    for f in sorted((BASE / "aligned").glob("*/*.png")):
        layout = f.parent.name
        sphere = sphere_of(card_of(f))
        p = tpl_dir / f"{layout}_{sphere}.png"
        if not p.exists():
            p = next(iter(sorted(tpl_dir.glob(f"{layout}_*.png"))), None)
            if p is None:
                continue
        if p not in cache:
            cache[p] = grey(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
        t = cache[p]
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_UNCHANGED)
        a = grey(img)
        lx, _, lr = shift(t, a, LEFT)
        rx, _, rr = shift(t, a, RIGHT)
        _, ty, tr = shift(t, a, TOP)
        _, by, br = shift(t, a, BOTTOM)
        fix_x = min(lr, rr) >= MIN_RESP and abs(rx - lx) > MIN_PX and abs(rx - lx) < 60
        fix_y = min(tr, br) >= MIN_RESP and abs(by - ty) > MIN_PX and abs(by - ty) < 60
        rows.append([layout, f.stem, round(lx, 1), round(rx, 1), round(ty, 1), round(by, 1),
                     round(min(lr, rr), 2), round(min(tr, br), 2), int(fix_x), int(fix_y)])
        if not (fix_x or fix_y) or DRY:
            continue
        H, W = a.shape
        xs, ys = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
        xc0, xc1 = (LEFT[0] + LEFT[1]) / 2, (RIGHT[0] + RIGHT[1]) / 2
        yc0, yc1 = (TOP[2] + TOP[3]) / 2, (BOTTOM[2] + BOTTOM[3]) / 2
        # a feature at template x sits at x + offset(x) in the scan: read the scan there
        ox = (lx + (rx - lx) * (xs - xc0) / (xc1 - xc0)) if fix_x else np.zeros(W, np.float32)
        oy = (ty + (by - ty) * (ys - yc0) / (yc1 - yc0)) if fix_y else np.zeros(H, np.float32)
        mx = np.broadcast_to(xs + ox, (H, W)).astype(np.float32)
        my = np.broadcast_to((ys + oy)[:, None], (H, W)).astype(np.float32)
        out = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        keep = BASE / "aligned_unrefined" / layout
        keep.mkdir(parents=True, exist_ok=True)
        if not (keep / f.name).exists():
            shutil.copy2(f, keep / f.name)
        cv2.imencode(".png", out)[1].tofile(str(f))
        print(f"{layout:20} {f.stem:45} x {lx:+.1f}/{rx:+.1f}  y {ty:+.1f}/{by:+.1f}", flush=True)
    with open(BASE / "refine.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["layout", "card", "left_dx", "right_dx", "top_dy", "bottom_dy", "resp_x", "resp_y", "fixed_x", "fixed_y"])
        w.writerows(rows)
    print(sum(r[8] or r[9] for r in rows), "of", len(rows), "scans stretched" + (" (dry run)" if DRY else ""))


if __name__ == "__main__":
    main()
