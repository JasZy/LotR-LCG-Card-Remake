"""apply_marks.py - read hand marks drawn on layout overview images into data/frame_marks.

Usage: python apply_marks.py <marked dir> <unmarked dir> <data dir> [layout,...]

For each <layout>.jpg in <marked dir> that differs from the same file in <unmarked dir>
(the overview as generated, before drawing): pixels that changed to pure red are added to
data/frame_marks/<layout>.png (forced template) and removed from <layout>_art.png; pixels
that changed to pure green go the other way (forced card art).
An outline is filled: a closed outline by its inside, an open stroke by its convex hull.
Writes a preview <layout>_marks.jpg into <marked dir>/applied.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

MARKED, CLEAN, DATA = (Path(a) for a in sys.argv[1:4])
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
FM = DATA / "frame_marks"


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def fill(stroke):
    """Strokes -> filled areas."""
    stroke = cv2.morphologyEx(stroke, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out = np.zeros_like(stroke)
    n, lab, st, _ = cv2.connectedComponentsWithStats(stroke)
    for i in range(1, n):
        if st[i, 4] < 30:
            continue
        comp = (lab == i).astype(np.uint8)
        cs, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        has_hole = hier is not None and any(h[3] >= 0 for h in hier[0])
        outer = [c for c, h in zip(cs, hier[0]) if h[3] < 0]
        if has_hole:
            cv2.drawContours(out, outer, -1, 255, cv2.FILLED)
        elif cv2.distanceTransform(comp, cv2.DIST_L2, 5).max() < 8:   # open thin line
            hull = cv2.convexHull(np.vstack(outer))
            if cv2.contourArea(hull) < 4 * comp.sum():   # a small curl: its hull
                cv2.fillConvexPoly(out, hull, 255)
            else:                                         # a long or bent line: the line itself
                out[cv2.dilate(comp, np.ones((5, 5), np.uint8)) > 0] = 255
        else:                                                          # painted area
            out[comp > 0] = 255
    return out


def main():
    (MARKED / "applied").mkdir(exist_ok=True)
    for f in sorted(MARKED.glob("*.jpg")):
        # "<layout> <sphere>.jpg": a copy of <layout>.jpg marked for that sphere's template only,
        # read into frame_marks/<layout>_<sphere>.png and <layout>_<sphere>_art.png
        base_name, _, sphere = f.stem.partition(" ")
        layout = f"{base_name}_{sphere}" if sphere else base_name
        clean = CLEAN / f.name if (CLEAN / f.name).exists() else CLEAN / f"{base_name}.jpg"
        if base_name == "all" or (ONLY and base_name not in ONLY) or not clean.exists():
            continue
        im, cl = read(f), read(clean)
        if im.shape != cl.shape:
            print(f"{layout}: size differs, skipped")
            continue
        changed = np.abs(im.astype(int) - cl.astype(int)).max(2) > 60
        b, g, r = (im[..., i].astype(int) for i in range(3))
        red = (changed & (r > 160) & (r - g > 90) & (r - b > 90)).astype(np.uint8) * 255
        grn = (changed & (g > 140) & (g - r > 80) & (g - b > 80)).astype(np.uint8) * 255
        if red.sum() == 0 and grn.sum() == 0:
            continue
        red, grn = fill(red), fill(grn)
        fp, ap = FM / f"{layout}.png", FM / f"{layout}_art.png"
        fm = cv2.imread(str(fp), 0) if fp.exists() else np.zeros(im.shape[:2], np.uint8)
        am = cv2.imread(str(ap), 0) if ap.exists() else np.zeros(im.shape[:2], np.uint8)
        fm[red > 0], am[red > 0] = 255, 0
        am[grn > 0], fm[grn > 0] = 255, 0
        cv2.imwrite(str(fp), fm)
        cv2.imwrite(str(ap), am)
        v = cl.copy()
        v[red > 0] = (v[red > 0] * 0.4 + (0, 0, 255 * 0.6)).astype(np.uint8)
        v[grn > 0] = (v[grn > 0] * 0.4 + (0, 255 * 0.6, 0)).astype(np.uint8)
        cv2.imwrite(str(MARKED / "applied" / f"{layout}_marks.jpg"), cv2.resize(v, None, fx=0.5, fy=0.5))
        print(f"{layout}: template +{int((red > 0).sum())} px, art +{int((grn > 0).sum())} px")


if __name__ == "__main__":
    main()
