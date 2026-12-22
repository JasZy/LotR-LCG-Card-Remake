"""read_set_numbers.py - the "n/m" each encounter scan prints under its set icon.

Every candidate "n/m" (m up to MAX_TOTAL) is rendered in the plate's font and matched against the
scan's plate (normalised cross-correlation, a few px of slack); the best one wins. A second-best
close behind marks the reading as uncertain.
Writes out/encounter/set_numbers_read.csv: code, layout, read n, read m, score, margin.
Run: read_set_numbers.py OUT DATA [codes, comma separated]
"""
import csv
import io
import sys
import contextlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

with contextlib.redirect_stdout(io.StringIO()):
    import build_encounter as be
    import build_cards as bc

OUT = Path(sys.argv[1])
FULL = "--full" in sys.argv  # every total up to MAX_TOTAL (slow): for cards that read wrong otherwise
sys.argv = [a for a in sys.argv if a != "--full"]
ONLY = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
MAX_TOTAL = 70
TW, TH = 150, 44    # the rendered candidate: baseline at TB
TB = 34
SEARCH = (-62, 34, 100)   # crop: rows base-62 .. base+34, columns centre-100 .. centre+100
SIZES = (30, 32, 34)
# encounter side quests (encounter_side_quests.py): their own aligned scans, upright, the plate smaller
ESQ_SCALE, ESQ_AT = 0.885, (1672, 806)


def render(text, size):
    m = Image.new("L", (TW, TH), 0)
    ImageDraw.Draw(m).text((TW / 2, TB), text, font=bc.font("r", size), fill=255, anchor="ms")
    return cv2.GaussianBlur(np.array(m, np.float32), (0, 0), 0.8)


def main():
    cache = {}

    def candidates(code, sizes=SIZES):
        """totals near the one computed (the printed one is lower when campaign cards and burdens are not
        counted, a little higher at most otherwise): fewer to try"""
        t = be.SET_NUMBER.get(code, (0, 0))[1]
        ms = range(max(1, t - 12), t + 4) if t and not FULL else range(1, MAX_TOTAL + 1)
        key = (ms.start, ms.stop, sizes)
        if key not in cache:
            cs = [(n, m, sz) for m in ms for n in range(1, m + 1) for sz in sizes]
            cache[key] = (cs, [render(f"{n}/{m}", sz) for n, m, sz in cs])
        return cache[key]
    rows = []
    plates = [(f, f.parent.name, *be.LAYOUT[f.parent.name]["set_number"], SIZES)
              for f in sorted((OUT / "encounter" / "aligned").glob("*/*.png"))
              if "set_number" in be.LAYOUT.get(f.parent.name, {})]
    plates += [(f, "encounter-side-quest", *ESQ_AT, tuple(round(s * ESQ_SCALE) for s in SIZES))
               for f in sorted((OUT / "encounter" / "side_quests" / "aligned").glob("*.png"))]
    for f, layout, x, base, sizes in plates:
        code = f.name.split(" - ")[0]
        if ONLY and code not in ONLY:
            continue
        im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        up, down, half = SEARCH
        crop = im[int(base + up):int(base + down), int(x - half):int(x + half)]
        crop = crop - cv2.GaussianBlur(crop, (0, 0), 12)  # the white figures on the dark plate
        cands, temps = candidates(code, sizes)
        scores = np.array([cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED).max() for t in temps])
        order = np.argsort(scores)[::-1]
        best, second = order[0], order[1]
        n, m, _ = cands[best]
        rows.append((code, layout, n, m, round(float(scores[best]), 3), round(float(scores[best] - scores[second]), 3)))
        print(f"{code:14} {layout:16} {n}/{m}  score {scores[best]:.2f}  margin {scores[best] - scores[second]:.3f}"
              f"  (next {cands[second][0]}/{cands[second][1]})", flush=True)
    path = OUT / "encounter" / ("set_numbers_read.csv" if not ONLY else "set_numbers_read_test.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "layout", "n", "m", "score", "margin"])
        w.writerows(rows)
    print(len(rows), "read ->", path)


if __name__ == "__main__":
    main()
