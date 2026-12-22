"""Images the encounter cards draw from the scans, averaged:

- the shadow divider (an arrow with a skull between the text and the shadow text): on every card
  with a shadow effect its shaft is found as a long dark run on both sides of the text box's middle; the band
  around it is cut out, lined up on the shaft and the ink's middle, and the median taken.
- the encounter set icons: the white icon in the dark disc, per encounter set, lined up on the
  running mean (phase correlation) and averaged.

Writes out/encounter/icons/divider.png and out/encounter/seticons/<set>.png (white = icon, alpha).
Run: encounter_icons.py OUT
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from cards import card_of

OUT = Path(sys.argv[1]) / "encounter"
TEXT_X = (200, 1360)        # the text box, inside its frame
TEXT_Y = (1380, 1890)
BAND = 60                   # px above and below the shaft
# centre of the ring's dark inside (radius ~74), measured on the scans' median per layout
DISC = {"enemy": (1313, 1095), "treachery": (1310, 1096), "location": (1311, 1097),
        "objective": (1286, 1107), "objective-ally": (1289, 1107),
        "objective-hero": (1289, 1107), "objective-location": (1286, 1107)}
DISC_R = 70                 # the icon stays inside this radius
(OUT / "icons").mkdir(parents=True, exist_ok=True)
(OUT / "seticons").mkdir(parents=True, exist_ok=True)


def read(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flags)


def set_key(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def ink(grey, k=31):
    """Dark marks on the parchment; k wider than the widest mark (the divider's skull: 91)."""
    bg = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return np.clip((bg.astype(np.float32) - grey - 25) / 100, 0, 1)


def longest_run(row):
    best = run = 0
    for v in row:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def shift(a, dx, dy):
    return cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (a.shape[1], a.shape[0]))


def main():
    bands, discs = [], defaultdict(list)
    for layout_dir in sorted((OUT / "aligned").iterdir()):
        for f in sorted(layout_dir.glob("*.png")):
            if "(errata)" in f.name:
                continue
            card = card_of(f)
            grey = None
            if card.get("shadow") and len(bands) < 80:
                grey = cv2.cvtColor(read(f), cv2.COLOR_BGR2GRAY)
                a = ink(grey[TEXT_Y[0]:TEXT_Y[1], TEXT_X[0]:TEXT_X[1]], 91)
                # the shaft runs on both sides of the skull: a long dark run in each half
                h = a.shape[1] // 2
                runs = [min(longest_run(r[:h] > 0.5), longest_run(r[h:] > 0.5)) for r in a]
                y = int(np.argmax(runs))
                if runs[y] > 250 and BAND <= y < a.shape[0] - BAND:
                    b = a[y - BAND:y + BAND]
                    xs = np.nonzero(b.max(axis=0) > 0.5)[0]
                    mid = (xs.min() + xs.max()) / 2
                    bands.append(shift(b, b.shape[1] / 2 - mid, 0))
            if layout_dir.name in DISC and card.get("encounter_set"):
                cx, cy = DISC[layout_dir.name]
                if grey is None:
                    grey = cv2.cvtColor(read(f), cv2.COLOR_BGR2GRAY)
                d = grey[cy - 80:cy + 80, cx - 80:cx + 80].astype(np.float32)
                mask = np.zeros(d.shape, np.float32)
                cv2.circle(mask, (80, 80), DISC_R, 1, -1)
                ground = np.median(d[mask > 0])
                discs[card["encounter_set"]].append(np.clip((d - ground - 30) / 120, 0, 1) * cv2.GaussianBlur(mask, (0, 0), 2))

    if bands:
        div = np.median(np.stack(bands), axis=0)
        div = np.clip((div - 0.1) / 0.8, 0, 1)
        ys, xs = np.nonzero(div > 0.4)  # trimmed to the ornament itself
        div = div[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        cv2.imwrite(str(OUT / "icons" / "divider.png"), (div * 255).astype(np.uint8))
        print(f"divider from {len(bands)} cards: {div.shape[1]} x {div.shape[0]} px")
    for name, ss in sorted(discs.items()):
        ref = ss[0]
        for _ in range(2):
            lined = []
            for s in ss:
                (dx, dy), _ = cv2.phaseCorrelate(ref.astype(np.float64), s.astype(np.float64))
                lined.append(shift(s, -dx, -dy) if abs(dx) < 8 and abs(dy) < 8 else s)
            ref = np.mean(lined, axis=0)
        icon = np.median(lined, axis=0) if len(lined) >= 3 else ref
        inside = icon[icon > 0.2]
        if inside.size:  # the scans' white is full white: averaging and the soft threshold dim it
            icon = np.clip(icon / np.percentile(inside, 90), 0, 1)
        cv2.imwrite(str(OUT / "seticons" / f"{set_key(name)}.png"), (icon * 255).astype(np.uint8))
        print(f"  {name}: {len(ss)} scans")


if __name__ == "__main__":
    main()
