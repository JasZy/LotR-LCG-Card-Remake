"""weather_icons.py - the sailing weather icons of the Grey Havens cycle, cut from one scan.

Hall of Beorn writes them as words in brackets: (Sunny), (Cloudy, Rainy, or Stormy). The scans
print small icons; Jagged Reef (FotS-025) has all four. They are too rare for icons.py's average,
so each is cut once: ink coverage against the parchment, specks dropped, trimmed, 64 px high
like the other icons. Writes out/icons/{sunny,cloudy,rainy,stormy}.png.
Run: weather_icons.py OUT
"""
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(sys.argv[1])
SCAN = OUT / "encounter/aligned/location/FotS-025 - Jagged Reef.png"
BOXES = {"sunny": (717, 1466, 772, 1530), "cloudy": (1060, 1526, 1145, 1592),
         "rainy": (1170, 1526, 1240, 1592), "stormy": (262, 1597, 310, 1650)}  # x0, y0, x1, y1
H = 64


def main():
    im = cv2.imdecode(np.fromfile(str(SCAN), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    for name, (x0, y0, x1, y1) in BOXES.items():
        c = im[y0:y1, x0:x1]
        bg, ink = np.percentile(c, 90), np.percentile(c, 3)
        a = ((bg - c) / (bg - ink)).clip(0, 1)
        n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.3).astype(np.uint8))
        keep = np.zeros(a.shape, bool)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area >= 20:
                keep |= lab == i
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        a = np.where(keep, a, 0)
        ys, xs = np.nonzero(a > 0.1)
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        a = cv2.resize(a, (round(a.shape[1] * H / a.shape[0]), H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        cv2.imwrite(str(OUT / "icons" / f"{name}.png"), (a * 255).astype(np.uint8))
        print(name, a.shape)


if __name__ == "__main__":
    main()
