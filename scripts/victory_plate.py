"""victory_plate.py - the VICTORY plate for every encounter card with victory points.

Newer packs print victory points on a plate beside the type banner ("VICTORY 5"); older ones as a
"Victory 5." line in the text. The user wants the plate on every card with victory points
(2026-12-23). From the scans that have one:

- per layout (enemy, location, objective) one plate: the sharpest scan's (one digit), its number
  taken out by LaMa; "VICTORY" stays (it is printed the same on every plate);
- digits 0-9: every plate's number cut into its digits (the ink right of the widest gap after
  "VICTORY"), each digit the mean of its samples, lined up on their bottom and centre.

Writes out/encounter/victory/plate_<layout>.png (BGRA: the plate and its frame lines, alpha the
plate's outline), digit_<d>.png (alpha) and victory.json (per layout: where the plate goes on the
card, where the number starts and its baseline). build_encounter.py draws it (draw()).
Run: victory_plate.py OUT
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from cards import CARDS, ENCOUNTER_MANIFEST, file_stem

OUT = Path(sys.argv[1]) if __name__ == "__main__" else None
WIN = (1080, 1890, 1460, 2010)   # x0 y0 x1 y1: where the plate is looked for (bottom right)
LAYOUTS = {"enemy": "enemy", "ship-enemy": "enemy", "location": "location", "objective": "objective"}
PAD = 9                           # the plate's dark rim around its light inside


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def write(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(p))


def plate_of(crop):
    """The plate's light inside (x0, y0, x1, y1 in the crop) or None: a light rectangle about
    220 x 40 px with dark lettering in it."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # light parts enclosed by the plate's dark rim (the parchment around it reaches the window's edge)
    dark = cv2.dilate((g < 120).astype(np.uint8), np.ones((3, 3), np.uint8))
    free = (1 - dark).astype(np.uint8)
    reach = free.copy()
    h, w = g.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    for x in range(w):
        for y in (0, h - 1):
            if reach[y, x] == 1:
                cv2.floodFill(reach, ff, (x, y), 2)
    for y in range(h):
        for x in (0, w - 1):
            if reach[y, x] == 1:
                cv2.floodFill(reach, ff, (x, y), 2)
    inside = (reach == 1).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inside)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if 190 < bw < 300 and 28 < bh < 62 and a > 0.4 * bw * bh:  # (the letters take their share)
            if (g[y + 4:y + bh - 4, x + 4:x + bw - 4] < 100).mean() > 0.05:
                return x, y, x + bw, y + bh
    return None


def split(ink):
    """Columns of the plate's lettering: "VICTORY" and the number, at the widest gap in the right half."""
    cols = np.nonzero(ink.any(0))[0]
    if len(cols) < 10:
        return None
    gaps = np.diff(cols)
    right = cols[:-1] > cols[0] + (cols[-1] - cols[0]) * 0.55
    if not right.any():
        return None
    k = np.argmax(np.where(right, gaps, 0))
    return cols[k] + 1, cols[k + 1]  # end of "VICTORY", start of the number


def samples():
    """Every scanned plate: (layout, code, value, aligned scan, plate box in card coordinates)."""
    out = []
    for e in ENCOUNTER_MANIFEST:
        c = CARDS[e["code"]]
        lay = LAYOUTS.get(c["type_code"])
        v = c.get("victory")
        if e["errata"] or not lay or not v or v > 99:
            continue
        p = OUT / "encounter" / "aligned" / lay / f"{file_stem(e)}.png"
        if not p.exists():
            continue
        scan = read(p)[..., :3]
        x0, y0, x1, y1 = WIN
        b = plate_of(scan[y0:y1, x0:x1])
        if b:
            out.append((lay, e["code"], v, scan, (b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0)))
    return out


def main():
    dest = OUT / "encounter" / "victory"
    plates = samples()
    print(len(plates), "scanned plates")
    digit_samples = defaultdict(list)
    info, best = {}, {}
    for lay, code, v, scan, (x0, y0, x1, y1) in plates:
        inside = cv2.cvtColor(scan[y0 + 4:y1 - 4, x0 + 4:x1 - 4], cv2.COLOR_BGR2GRAY)
        ink = inside < 110
        s = split(ink)
        if s is None:
            continue
        num = ink[:, s[1]:]
        n, lab, st, _ = cv2.connectedComponentsWithStats(num.astype(np.uint8))
        parts = sorted([st[i] for i in range(1, n) if st[i, 4] > 40], key=lambda r: r[0])
        if len(parts) != len(str(v)):
            continue
        alpha = np.clip((185 - inside[:, s[1]:].astype(np.float32)) / 120, 0, 1)
        for d, (x, y, w, h, _) in zip(str(v), parts):
            digit_samples[d].append(alpha[:, max(x - 3, 0):x + w + 3])
        sharp = cv2.Laplacian(inside, cv2.CV_32F).var()
        if len(str(v)) == 1 and sharp > best.get(lay, (0,))[0]:
            best[lay] = (sharp, code, scan, (x0, y0, x1, y1), s)
    # digits: lined up on their bottom row and centre, mean of the samples
    for d, ss in sorted(digit_samples.items()):
        H = max(a.shape[0] for a in ss)
        W = max(a.shape[1] for a in ss) + 6
        acc = np.zeros((H + 10, W), np.float32)
        for a in ss:
            rows = np.nonzero(a.max(1) > 0.5)[0]
            cols = np.nonzero(a.max(0) > 0.5)[0]
            dy = H + 4 - rows.max()
            dx = W // 2 - int(round((cols.min() + cols.max()) / 2))
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            acc += cv2.warpAffine(a, M, (W, H + 10))
        acc /= len(ss)
        write(dest / f"digit_{d}.png", (acc * 255).round().astype(np.uint8))
        print(f"digit {d}: {len(ss)} samples")
    for lay, (_, code, scan, (x0, y0, x1, y1), (vic_end, num_start)) in best.items():
        X0, Y0, X1, Y1 = x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD
        patch = scan[Y0:Y1, X0:X1].astype(np.float32)
        # the number out: the clean column profile of the gap after "VICTORY" (its light, top to
        # bottom), repeated to the plate's right edge inside (LaMa drew a faint copy of the digit back)
        gx0, gx1 = PAD + 4 + vic_end + 3, PAD + 4 + num_start - 3
        prof = np.median(patch[:, gx0:max(gx1, gx0 + 1)], axis=1)
        nx0, nx1 = PAD + 4 + num_start - 6, patch.shape[1] - PAD - 3
        r0, r1 = PAD + 3, patch.shape[0] - PAD - 3
        clean = patch.copy()
        clean[r0:r1, nx0:nx1] = prof[r0:r1, None, :]
        clean = clean.clip(0, 255).astype(np.uint8)
        a = np.zeros(patch.shape[:2], np.uint8)
        a[2:-2, 2:-2] = 255
        a = cv2.GaussianBlur(a, (0, 0), 1.0)
        write(dest / f"plate_{lay}.png", np.dstack([clean, a]))
        g = cv2.cvtColor(scan[y0 + 4:y1 - 4, x0 + 4:x1 - 4], cv2.COLOR_BGR2GRAY)
        rows = np.nonzero((g < 110).any(1))[0]
        info[lay] = {"at": [int(X0), int(Y0)], "number_x": int(x0 + 4 + num_start),
                     "victory_end": int(x0 + 4 + vic_end), "baseline": int(y0 + 4 + rows.max()),
                     "right": int(x1 - 6), "from": code}
        print(f"plate {lay}: from {code}")
    (dest / "victory.json").write_text(json.dumps(info, indent=1))


def draw(img, layout, value, plate_dir):
    """The plate with the number onto the card (img float BGR, card coordinates as the template's).
    Returns False where there is no plate for the layout or the value is no number."""
    lay = LAYOUTS.get(layout, layout)
    info = json.loads((plate_dir / "victory.json").read_text()).get(lay)
    v = str(value)
    if info is None or not v.isdigit() or len(v) > 2:
        return False
    plate = read(plate_dir / f"plate_{lay}.png").astype(np.float32)
    x, y = info["at"]
    h, w = plate.shape[:2]
    a = plate[..., 3:] / 255
    img[y:y + h, x:x + w] = img[y:y + h, x:x + w] * (1 - a) + plate[..., :3] * a
    glyphs = [read(plate_dir / f"digit_{d}.png").astype(np.float32) / 255 for d in v]
    if any(g is None for g in glyphs):
        return False
    gap = 3
    widths = []
    for g in glyphs:
        cols = np.nonzero(g.max(0) > 0.5)[0]
        widths.append((cols.min(), cols.max()))
    total = sum(c1 - c0 + 1 for c0, c1 in widths) + gap * (len(v) - 1)
    # the number: from where the scans start it (one digit), two digits kept inside the plate
    px = min(info["number_x"], info["right"] - total)
    for g, (c0, c1) in zip(glyphs, widths):
        rows = np.nonzero(g.max(1) > 0.5)[0]
        gy = info["baseline"] - rows.max()
        gx = px - c0
        hh, ww = g.shape
        t = img[gy:gy + hh, gx:gx + ww]
        ga = g[:t.shape[0], :t.shape[1], None]
        img[gy:gy + hh, gx:gx + ww] = t * (1 - ga) + 20 * ga  # the plate's near-black ink
        px += c1 - c0 + 1 + gap
    return True


if __name__ == "__main__":
    main()
