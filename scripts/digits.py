"""Averaged digits: one master per slot kind and value, used on every card with that value.

Slot kinds: threat (hero), cost (ally, event, attachment, each its own lettering), hit points (hero
and ally share the slot), stats (willpower, attack, defence on hero and ally: one lettering).

Per sample: the digit cut out of the aligned scan (bright or red on the dark slots, dark ink on the
stat parchment), colour-matched to the template around it, then centred on its ink. Samples of one
kind and value are lined up by phase correlation, outliers dropped, averaged and sharpened.

Writes out/digits/<kind>_<value>.png (BGRA) and out/digits/digits.json (per slot: ink centre across, baseline).
Run: digits.py OUT DATA
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import card_of, geometry, layout_of, sphere_of

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
DIG = OUT / "digits"
DIG.mkdir(exist_ok=True)
SLOTS = json.loads((OUT / "templates" / "slots.json").read_text())
PAD = 30
STAT_X = (245, 325)  # left of the stat icons
STAT_ROWS = {"willpower": (420, 545), "attack": (550, 695), "defense": (700, 830)}
INK = (24, 22, 20)  # RGB


def read(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flags)


def kind_of(layout, slot):
    if slot == "cost":
        return f"cost_{geometry(layout)}"  # treasures: the attachment's digits (same slot)
    if slot == "hit_points":
        return "hp"
    return slot  # threat


def value_of(card, slot):
    return {"cost": card.get("cost"), "threat": card.get("threat"), "hit_points": card.get("health"),
            "willpower": card.get("willpower"), "attack": card.get("attack"),
            "defense": card.get("defense")}[slot]


def slot_box(cx, cy, rx, ry):
    return cx - rx - PAD, cy - ry - PAD, cx + rx + PAD, cy + ry + PAD


WIDE = {("event", "cost"): 76}  # the X reaches past the template's oval


def cut_light(tpl, scan, cx, cy, rx, ry, white=False, thin=False, raw_face=False):
    """The digit: colour (matched to tpl) and alpha. On the dark slots: brighter than the ground
    (white, blue) or strongly red. On the light event leather: white (all channels high).
    Pieces that reach the slot's edge are the slot's own ornament.
    raw_face: keep the scan's own colour for the digit (the matching to the template's slot dims a
    white face to grey); the shadow is still measured on the matched colours."""
    x0, y0, x1, y1 = slot_box(cx, cy, rx, ry)
    t, s = tpl[y0:y1, x0:x1].astype(np.float32), scan[y0:y1, x0:x1].astype(np.float32)
    oval = np.zeros(t.shape[:2], np.uint8)
    cv2.ellipse(oval, (cx - x0, cy - y0), (rx, ry), 0, 0, 360, 255, -1)
    b, g, r = s[..., 0], s[..., 1], s[..., 2]
    lum = cv2.cvtColor(s.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    ground = cv2.morphologyEx(lum, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    bright = np.clip((lum - ground - 25) / 45, 0, 1)
    red = np.clip((np.minimum(r - g, r - b) - 60) / 40, 0, 1)
    a = np.maximum(bright, red) * (oval > 0)
    if thin:
        # the threat's blue digits darken towards their foot (the 2's base in 12): not brighter
        # than the slot there, but blue, where the slot is brown and black
        blue = np.clip((b - r - 20) / 25, 0, 1) * np.clip((b - 35) / 30, 0, 1)
        a = np.maximum(a, blue * (oval > 0))
    k = 3 if thin else 9  # digit strokes are thick, slot texture thin: keep the strokes' cores
    if raw_face:
        # white digits: only whitish pixels (the face and its grey bevel; the slot's brown
        # texture, also inside a 0, has a low blue channel). With the texture gone the cores
        # need no thick opening, which cut off thin tails (the 3's and 5's bottom left)
        a = a * np.clip((s.min(axis=2) - 110) / 40, 0, 1)
        k = 5
    if white:
        # light leather: the white face finds the digit, its grey bevel around it comes along
        seed = (np.clip((s.min(axis=2) - 150) / 50, 0, 1) * (oval > 0) > 0.5).astype(np.uint8)
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        near = big_pieces(seed.astype(np.float32), 150, grow=k + 8)
        a = np.maximum(a, seed) * near
    else:
        core = cv2.morphologyEx((a > 0.5).astype(np.uint8), cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        a = a * big_pieces(core.astype(np.float32), 150, grow=k + (8 if raw_face else 0), drop_edge_of=oval)
    a = a * digit_only(a, 0.3 if thin else 0.45)
    a = cv2.GaussianBlur(a, (0, 0), 0.7)
    ring = (cv2.dilate(oval, np.ones((25, 25), np.uint8)) > 0) & (oval == 0)
    raw = s.copy()
    s = (s - s[ring].mean(0)) / (s[ring].std(0) + 1e-3) * t[ring].std(0) + t[ring].mean(0)
    # the shadow around the digit: how much darker the scan is than the clean template slot,
    # smoothed so the slot's own texture does not count
    # (white digits: less smoothing, so their thin dark edge survives)
    sig = 2 if raw_face else 4
    ls = cv2.GaussianBlur(s.mean(axis=2), (0, 0), sig)
    lt = cv2.GaussianBlur(t.mean(axis=2), (0, 0), sig)
    shade = np.clip(1 - ls / (lt + 1), 0, 0.9) * (cv2.GaussianBlur(oval.astype(np.float32) / 255, (0, 0), 6))
    s = np.dstack([(raw if raw_face else s).clip(0, 255), shade * 255])  # shade rides along as a 4th channel
    return s, a


def digit_only(a, share):
    """The digit's pieces: the largest and those at least `share` of its size (a second digit);
    a bright patch of the slot's texture or a speck beside it would throw the centring off."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.5).astype(np.uint8))
    if n < 3:
        return np.ones(a.shape, np.float32)
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= share * big])
    return cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)


def cut_ink(scan, x0, y0, x1, y1):
    """Dark ink on light parchment: alpha only."""
    s = scan[y0:y1, x0:x1]
    lum = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    a = np.clip((bg - lum - 15) / 110, 0, 1)
    return a * big_pieces(a, 60, 0.3, 5, drop_edge=True)


def big_pieces(a, area, thr=0.5, grow=7, drop_edge=False, drop_edge_of=None):
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > thr).astype(np.uint8))
    keep = np.zeros(a.shape, np.uint8)
    h, w = a.shape
    on_rim = set()
    if drop_edge_of is not None:
        rim = (drop_edge_of > 0) & ~(cv2.erode(drop_edge_of, np.ones((5, 5), np.uint8)) > 0)
        on_rim = set(np.unique(lab[rim])) - {0}
    for i in range(1, n):
        x, y, bw, bh = st[i, :4]
        if i in on_rim:
            continue
        if drop_edge and (x == 0 or y == 0 or x + bw == w or y + bh == h):
            continue  # the scroll's edge, or the next row's digit
        if st[i, cv2.CC_STAT_AREA] > area:
            keep[lab == i] = 1
    return cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))).astype(np.float32)


def ink_bottom(a):
    return float(np.nonzero(a.max(axis=1) > 0.5)[0].max())


def ink_centre(a):
    ys, xs = np.nonzero(a > 0.5)
    if len(xs) == 0:
        return None
    return (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2


def shift(img, dx, dy):
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE if img.ndim == 3 else cv2.BORDER_CONSTANT)


def centred(colour, a):
    """Move the sample so its ink box is in the middle of the crop."""
    c = ink_centre(a)
    h, w = a.shape
    dx, dy = w / 2 - c[0], h / 2 - c[1]
    return (shift(colour, dx, dy) if colour is not None else None), shift(a, dx, dy)


def average(samples, sharp=0.8, shading=0.0):
    """samples: list of (colour or None, alpha), centred. Line up, drop outliers, average, sharpen."""
    H = max(a.shape[0] for _, a in samples)
    W = max(a.shape[1] for _, a in samples)
    def pad(img):  # a sample cut at the scan's edge comes out smaller: pad it to the others' size
        if img is None or img.shape[:2] == (H, W):
            return img
        t, l = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
        return cv2.copyMakeBorder(img, t, H - img.shape[0] - t, l, W - img.shape[1] - l,
                                  cv2.BORDER_REPLICATE if img.ndim == 3 else cv2.BORDER_CONSTANT)
    samples = [(pad(c), pad(a)) for c, a in samples]
    ref = samples[0][1]
    for _ in range(2):  # line up on the running mean
        lined = []
        for col, a in samples:
            (dx, dy), _ = cv2.phaseCorrelate(ref.astype(np.float64), a.astype(np.float64))
            if abs(dx) > 12 or abs(dy) > 12:
                dx = dy = 0
            lined.append(((shift(col, -dx, -dy) if col is not None else None), shift(a, -dx, -dy)))
        ref = np.mean([a for _, a in lined], axis=0)
    def ncc(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
    good = [s for s in lined if ncc(s[1], ref) > 0.8] or lined
    # median: a stray piece in one sample does not survive
    alpha = (np.median if len(good) >= 3 else np.mean)([a for _, a in good], axis=0)
    if len(good) > 1:  # averaging softens the edge a little: sharpen it back
        alpha = np.clip(alpha + sharp * (alpha - cv2.GaussianBlur(alpha, (0, 0), 1.2)), 0, 1)
        alpha = np.clip((alpha - 0.08) / 0.84, 0, 1)
    if good[0][0] is None:
        colour = np.zeros(alpha.shape + (3,), np.float32) + np.array(INK[::-1], np.float32)
        shade = np.zeros(alpha.shape, np.float32)
    else:
        w = np.stack([a for _, a in good])[..., None] + 1e-4
        cols = np.stack([c[..., :3] for c, _ in good])
        colour = (cols * w).sum(0) / w.sum(0)
        if shading:  # averaging flattens the face's bevel shading: bring its contrast back
            # blurred within the face only: the dark ground outside must not darken the digit's rim
            fa = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 3)[..., None] + 1e-4
            face = cv2.GaussianBlur(colour * alpha[..., None], (0, 0), 3) / fa
            colour = colour + shading * (colour - face) * (alpha[..., None] > 0.05)
        shade = np.median(np.stack([c[..., 3] for c, _ in good]), axis=0) / 255
    return colour, alpha, shade, len(good), len(samples)


# bright white faces with a hard edge and bevel shading on the scans: the scan's own colour (no
# dimming to the template slot), more sharpening of edge and shading, a crisper shadow
CRISP = {"cost_ally", "cost_attachment", "cost_event"}


def main():
    scans = [f for f in sorted((OUT / "aligned").glob("*/*.png")) if "(errata)" not in f.name]
    samples, centres = {}, {}  # (kind, value) -> [...]; slot name per layout -> [ink centres]
    for f in scans:
        card = card_of(f)
        layout = layout_of(card)
        tpl_path = OUT / "templates" / f"{layout}_{sphere_of(card)}.png"
        if not tpl_path.exists():
            continue  # no template for this sphere (fellowship, baggins): its slots cannot be matched
        scan = read(f)
        tpl = read(tpl_path)
        for slot, (cx, cy, rx, ry) in SLOTS[layout]["number_ovals_cx_cy_rx_ry"].items():
            v = value_of(card, slot)
            if v is None:
                continue
            rx = WIDE.get((layout, slot), rx)
            col, a = cut_light(tpl, scan, cx, cy, rx, ry, white=layout == "event", thin=slot == "threat",
                               raw_face=kind_of(layout, slot) in CRISP)
            c = ink_centre(a)
            if c is None:
                print("no digit:", f.stem, slot)
                continue
            x0, y0, _, _ = slot_box(cx, cy, rx, ry)
            # placed by baseline: the middle of the ink across, its bottom row
            centres.setdefault(f"{geometry(layout)}.{slot}", []).append((x0 + c[0], y0 + ink_bottom(a)))
            samples.setdefault((kind_of(layout, slot), v), []).append(centred(col, a))
        if layout in ("hero", "ally"):
            for stat, (y0, y1) in STAT_ROWS.items():
                v = value_of(card, stat)
                a = cut_ink(scan, STAT_X[0], y0, STAT_X[1], y1)
                c = ink_centre(a)
                if v is None or c is None:
                    continue
                centres.setdefault(f"stat.{stat}", []).append((STAT_X[0] + c[0], y0 + ink_bottom(a)))
                # one crop size for every stat row: 90 x 120 around the ink
                big = np.zeros((a.shape[0] + 120, a.shape[1] + 90), np.float32)
                big[60:60 + a.shape[0], 45:45 + a.shape[1]] = a
                bx, by = int(round(c[0])) + 45, int(round(c[1])) + 60
                a = big[by - 60:by + 60, bx - 45:bx + 45]
                samples.setdefault(("stat", v), []).append(centred(None, a))

    for (kind, v), ss in sorted(samples.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        colour, alpha, shade, used, total = average(ss, **({"sharp": 2.0, "shading": 1.0} if kind in CRISP else {}))
        cv2.imwrite(str(DIG / f"{kind}_{v}.png"),
                    np.dstack([colour.clip(0, 255), alpha * 255]).round().astype(np.uint8))
        cv2.imwrite(str(DIG / f"{kind}_{v}_shade.png"), (shade * 255).round().clip(0, 255).astype(np.uint8))
        print(f"{kind:16} {str(v):3} from {used}/{total}")

    json.dump({k: [float(np.mean([p[0] for p in v])), float(np.mean([p[1] for p in v]))]
               for k, v in centres.items()}, open(DIG / "digits.json", "w"), indent=1)


if __name__ == "__main__":  # encounter_digits.py imports the helpers
    main()
