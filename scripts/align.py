"""Align every scan to its layout's reference card.

SIFT features + RANSAC similarity transform (shift, scale, rotation). Frame ornaments
match between cards of a layout; art does not, so RANSAC keeps the frame matches.
Every scan of manifest.json with a hero, ally, event or attachment layout. Output has the
reference card's size (a few scans are larger or smaller). Scans already aligned are skipped.
Writes out/aligned/<layout>/<code> - <name>.png and out/alignment.csv.
With "encounter": the encounter cards (ENCOUNTER_LAYOUTS), to out/encounter/aligned/<layout>/ and
out/encounter/alignment.csv.
Run: align.py OUT [encounter]
"""
import csv
import os
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import ENCOUNTER_LAYOUTS, LAYOUTS, REFERENCE, cards, file_stem

OUT = Path(sys.argv[1])
if sys.argv[2:] == ["encounter"]:
    LAYOUTS, OUT = ENCOUNTER_LAYOUTS, OUT / "encounter"
WORK_SCALE = 0.5  # features are found at half size, then the transform is scaled up

sift = cv2.SIFT_create(nfeatures=8000)
matcher = cv2.BFMatcher(cv2.NORM_L2)


def read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(path))


def features(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)  # evens out colour/brightness differences
    return sift.detectAndCompute(g, None)


all_cards = list(cards(LAYOUTS))
ref_feats, ref_size = {}, {}
for layout in LAYOUTS:  # a layout may use another layout's reference (treasure: attachment's)
    p = next(p for p, e, *_ in all_cards if e["code"] == REFERENCE[layout] and not e["errata"])
    img = read(p)
    ref_feats[layout] = features(img)
    ref_size[layout] = (img.shape[1], img.shape[0])

rows = []
for p, e, c, layout, sphere in all_cards:
    out = OUT / "aligned" / layout / (file_stem(e) + ".png")
    if out.exists():
        continue
    img = read(p)
    kp, des = features(img)
    rkp, rdes = ref_feats[layout]
    good = [m for m, m2 in matcher.knnMatch(des, rdes, k=2) if m.distance < 0.75 * m2.distance]
    srcp = np.float32([kp[m.queryIdx].pt for m in good]) / WORK_SCALE
    dstp = np.float32([rkp[m.trainIdx].pt for m in good]) / WORK_SCALE
    M, inl = cv2.estimateAffinePartial2D(srcp, dstp, method=cv2.RANSAC,
                                         ransacReprojThreshold=4.0, maxIters=20000, confidence=0.999)
    inliers = int(inl.sum()) if inl is not None else 0
    if M is None or inliers < int(os.environ.get("MIN_INLIERS", 80)):
        print(f"WEAK  {p.name}: {inliers} inliers, not aligned")
        continue
    scale = math.hypot(M[0, 0], M[1, 0])
    angle = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    aligned = cv2.warpAffine(img, M, ref_size[layout], flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    write(out, aligned)
    rows.append([out.stem, layout, sphere, len(good), inliers, f"{M[0,2]:.1f}", f"{M[1,2]:.1f}",
                 f"{scale:.4f}", f"{angle:.3f}"])
    flag = "CHECK " if (inliers < 200 or abs(angle) > 1 or abs(scale - 1) > 0.12) else ""
    print(f"{flag}{out.stem[:40]:40} {layout:10} inliers {inliers:5} "
          f"dx {M[0,2]:7.1f} dy {M[1,2]:7.1f} scale {scale:.4f} rot {angle:6.3f}", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "alignment.csv", "a", newline="", encoding="utf-8") as f:
    cw = csv.writer(f)
    cw.writerows(rows)
