"""Averaged single digits for the encounter cards, put together per number by the build.

Encounter numbers run to two digits (engagement cost 0-99, hit points up to 27), and many values
are on only one or two cards, so a master per value (digits.py) does not work. Per slot kind,
every number on the scans is cut out (digits.py's cut_light / cut_ink), split into its digits,
and each digit is averaged over all its samples (digits.py's average).

Kinds: qp (location quest points, orange), lthr (location threat, dark ink on its banner);
enemy layout: eng (engagement cost, orange), estat (threat, attack, defense: dark ink on
the scroll, the player stats' lettering), ehp (hit points, red).
Writes out/encounter/digits/<kind>_<digit>.png (BGRA) and _shade.png, and digits.json: per kind
the number's ink centre across, its baseline, and the gap between two digits.
Run: encounter_digits.py OUT DATA
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import digits as dg  # reads OUT DATA from sys.argv
from cards import ENCOUNTER_LAYOUTS, card_of

OUT = Path(sys.argv[1]) / "encounter"
DIG = OUT / "digits"
DIG.mkdir(parents=True, exist_ok=True)
SLOTS = json.loads((OUT / "templates" / "slots.json").read_text())
# kind: (slot in slots.json or stat row, card field)
LIGHT_KINDS = {"eng": ("engagement", "engagement_cost"), "ehp": ("hit_points", "health"),
               "qp": ("quest_points", "quest_points")}  # location: orange on its dark disc
LTHREAT_BOX = (192, 332, 280, 412)  # location: the threat, dark ink on its light banner (x0 y0 x1 y1)
STAT_INK_X0 = 258  # the stat digits' baseline is measured right of here (the frame's dark edge: ~248)
STAT_KINDS = {"threat_strength": "willpower", "attack": "attack", "defense": "defense"}  # field: row


def cut_warm(scan, cx, cy, rx, ry):
    """Orange (engagement) and red (hit points) digits on their dark slots: brighter than the plate and warm (red well
    above blue; the plate's ornaments are grey). digits.py's cut_light loses the darker lower
    half of their gradient. Returns colour (BGR + an empty shadow channel) and alpha."""
    x0, y0, x1, y1 = dg.slot_box(cx, cy, rx, ry)
    s = scan[y0:y1, x0:x1].astype(np.float32)
    lum = cv2.cvtColor(s.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    ground = cv2.morphologyEx(lum, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    bright = np.clip((lum - ground - 20) / 40, 0, 1)
    warm = np.clip((s[..., 2] - s[..., 0] - 35) / 35, 0, 1)
    oval = np.zeros(lum.shape, np.uint8)
    cv2.ellipse(oval, (cx - x0, cy - y0), (rx, ry), 0, 0, 360, 255, -1)
    a = bright * warm * (oval > 0)
    keep = dg.big_pieces(a, 150, grow=5, drop_edge_of=oval)
    a = cv2.GaussianBlur(a * keep, (0, 0), 0.7)
    return np.dstack([s, np.zeros(lum.shape, np.float32)]), a


SHADING = 1.6


def clean(alpha):
    """Only the digit: specks of texture the average kept (the stat scroll's grain) go."""
    num, lab, st, _ = cv2.connectedComponentsWithStats((alpha > 0.35).astype(np.uint8))
    if num < 2:
        return alpha
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = np.isin(lab, [i for i in range(1, num) if st[i, cv2.CC_STAT_AREA] >= 0.3 * big])
    return alpha * cv2.GaussianBlur(cv2.dilate(keep.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 1.5)


def pieces(a, n):
    """Split a number's alpha into n digit alphas, left to right, or None."""
    num, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.5).astype(np.uint8))
    big = [i for i in range(1, num) if st[i, cv2.CC_STAT_AREA] > 150]
    if len(big) != n:
        return None
    big.sort(key=lambda i: st[i, cv2.CC_STAT_LEFT])
    out = []
    for i in big:
        region = cv2.dilate((lab == i).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        out.append((a * region, region))
    return out


def box(a):
    ys, xs = np.nonzero(a > 0.5)
    return xs.min(), ys.min(), xs.max(), ys.max()


def main():
    samples, geo = {}, {}  # (kind, digit) -> [(colour, alpha)]; kind -> [(centre x, baseline, gap)]
    for layout in ENCOUNTER_LAYOUTS:
        if layout not in SLOTS:
            continue
        tpl = dg.read(OUT / "templates" / f"{layout}_encounter.png")
        for f in sorted((OUT / "aligned" / layout).glob("*.png")):
            if "(errata)" in f.name:
                continue
            card, scan = card_of(f), dg.read(f)
            for kind, (slot, field) in LIGHT_KINDS.items():
                v = str(card.get(field))
                if slot not in SLOTS[layout]["number_ovals_cx_cy_rx_ry"] or not v.isdigit() or len(v) > 2:
                    continue
                if kind == "ehp" and layout != "enemy":  # objective-allies: their own smaller disc, numbers from the scan
                    continue
                cx, cy, rx, ry = SLOTS[layout]["number_ovals_cx_cy_rx_ry"][slot]
                # two digits fill the slot to its rim and past it: cut from the slot's dark ground
                rx, ry = (rx + 24, ry + 30) if kind == "ehp" else (rx + 10, ry + 7)  # ehp: two digits sit lower; cut off, they flattened the averaged 8 and 6
                # warm digits (orange, red): cut_light keeps only pieces near the largest one's
                # size and drops the thin 1 of 10
                col, a = cut_warm(scan, cx, cy, rx, ry)
                ps = pieces(a, len(v))
                if ps is None:
                    continue
                x0, y0, _, _ = dg.slot_box(cx, cy, rx, ry)
                bx = [box(p) for p, _ in ps]
                gap = bx[1][0] - bx[0][2] if len(ps) == 2 else None
                geo.setdefault(kind, []).append((x0 + (bx[0][0] + bx[-1][2]) / 2, y0 + max(b[3] for b in bx), gap))
                for d, (p, region) in zip(v, ps):
                    c = col.copy()
                    c[..., 3] *= cv2.GaussianBlur(region.astype(np.float32), (0, 0), 6)  # this digit's shadow only
                    samples.setdefault((kind, d), []).append(dg.centred(c, p))
            v = str(card.get("threat_strength"))
            if layout == "location" and v.isdigit() and len(v) == 1:
                x0, y0, x1, y1 = LTHREAT_BOX
                a = dg.cut_ink(scan, x0, y0, x1, y1)
                c = dg.ink_centre(a)
                if c is not None:
                    geo.setdefault("lthr", []).append((x0 + c[0], y0 + dg.ink_bottom(a), None))
                    big = np.zeros((a.shape[0] + 120, a.shape[1] + 90), np.float32)
                    big[60:60 + a.shape[0], 45:45 + a.shape[1]] = a
                    bx_, by_ = int(round(c[0])) + 45, int(round(c[1])) + 60
                    samples.setdefault(("lthr", v), []).append(dg.centred(None, big[by_ - 60:by_ + 60, bx_ - 45:bx_ + 45]))
            for field, row in STAT_KINDS.items():
                v = str(card.get(field))
                if layout != "enemy" or not v.isdigit() or len(v) > 1:
                    continue
                y0, y1 = dg.STAT_ROWS[row]
                a = dg.cut_ink(scan, dg.STAT_X[0], y0, dg.STAT_X[1], y1)
                c = dg.ink_centre(a)
                if c is None:
                    continue
                # the baseline from the digit alone: the largest piece of near-black ink (the soft
                # ink took in the cracks in the scroll: willpower, attack came out 9-10 px low,
                # defense 38 px high; the user saw them on the cards)
                g = cv2.cvtColor(scan[y0:y1, STAT_INK_X0:dg.STAT_X[1]], cv2.COLOR_BGR2GRAY)
                n, lab, st, _ = cv2.connectedComponentsWithStats((g < 95).astype(np.uint8))
                if n < 2:
                    continue
                i = 1 + int(np.argmax(st[1:, 4]))
                if st[i, 4] < 150:
                    continue
                # the alpha > 0.5 edge (the build's baseline) lies ~1 px outside the near-black ink
                geo.setdefault(f"estat.{row}", []).append((dg.STAT_X[0] + c[0], y0 + st[i, 1] + st[i, 3], None))
                big = np.zeros((a.shape[0] + 120, a.shape[1] + 90), np.float32)  # as digits.py: 90 x 120
                big[60:60 + a.shape[0], 45:45 + a.shape[1]] = a
                bx_, by_ = int(round(c[0])) + 45, int(round(c[1])) + 60
                samples.setdefault(("estat", v), []).append(dg.centred(None, big[by_ - 60:by_ + 60, bx_ - 45:bx_ + 45]))

    for (kind, d), ss in sorted(samples.items()):
        # red and orange digits: averaging flattens their bevel (dark rims, lighter face); brought back
        colour, alpha, shade, used, total = dg.average(ss, **({"shading": SHADING} if kind in ("ehp", "eng") else {}))
        alpha = clean(alpha)
        cv2.imwrite(str(DIG / f"{kind}_{d}.png"), np.dstack([colour.clip(0, 255), alpha * 255]).round().astype(np.uint8))
        cv2.imwrite(str(DIG / f"{kind}_{d}_shade.png"), (shade * 255).round().clip(0, 255).astype(np.uint8))
        print(f"{kind:6} {d} from {used}/{total}")
    out = {}
    for k, v in geo.items():
        gaps = [g for *_, g in v if g is not None]
        out[k] = {"centre": float(np.median([p[0] for p in v])), "baseline": float(np.median([p[1] for p in v])),
                  "gap": float(np.median(gaps)) if gaps else None, "samples": len(v)}
    (DIG / "digits.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
