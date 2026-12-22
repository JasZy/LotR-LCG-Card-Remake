"""Build the title lettering from the scans: one averaged, sharpened image per letter.

Each scan's title is known (RingsDB), so its letters can be cut out and labelled:
- ink = darker than the scroll around it; letters = connected ink pieces, pieces that overlap
  horizontally merged (accents, the dot of "!"); event titles are turned upright first
- unique cards start with the unique symbol: that piece is dropped
- a card is used only when its piece count equals its letter count
Letters are classed by character (case tells capital from small capital). Titles that do not
split one to one are matched by expected letter widths (broken letters, touching letters, specks).
Every sample is scaled so the card's capitals are CAP px tall, placed on its title's baseline,
centred on its ink centroid, then the samples of a class are averaged and sharpened.

Writes out/font/<code>.png (alpha), out/font/metrics.json, out/font/specimen.png.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import alias, card_of, layout_of

OUT = Path(sys.argv[1])
DATA = Path(sys.argv[2])
FONT = OUT / "font"
FONT.mkdir(exist_ok=True)
CAP = 120  # capital height in the glyph images, px

TITLE = {"hero": [335, 1243, 1190, 1326], "ally": [335, 1243, 1190, 1326],
         "attachment": [420, 165, 1260, 250], "event": [188, 320, 292, 990]}
alias(TITLE)


MAX_SAMPLES = 150  # per letter


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def ink_alpha(region):
    """0..1 ink coverage: how much darker than the scroll (closing) a pixel is."""
    lum = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    d = bg - lum
    full = np.percentile(d[d > 30], 90) if (d > 30).sum() > 50 else 120
    return np.clip((d - 12) / (full - 12), 0, 1)


def pieces(alpha):
    """Letter boxes left to right: ink components not touching the area's edge (frame);
    small pieces (accents, the dot of "!") merged into the letter they overlap."""
    H, W = alpha.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((alpha > 0.45).astype(np.uint8))
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 12 or x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        boxes.append([x, y, w, h, {i}])
    if not boxes:
        return [], lab
    tall = max(b[3] for b in boxes)
    big = sorted([b for b in boxes if b[3] >= 0.45 * tall], key=lambda b: b[0])
    small = [b for b in boxes if b[3] < 0.45 * tall]
    for x, y, w, h, ids in small:
        best, best_ov = None, 0
        for b in big:
            ov = min(b[0] + b[2], x + w) - max(b[0], x)
            if ov > best_ov:
                best, best_ov = b, ov
        if best is not None and best_ov > 0.3 * w:
            nx, ny = min(best[0], x), min(best[1], y)
            best[2], best[3] = max(best[0] + best[2], x + w) - nx, max(best[1] + best[3], y + h) - ny
            best[0], best[1] = nx, ny
            best[4] = best[4] | ids
        else:
            # stands alone: an apostrophe only if it sits high, between letters; else a speck
            first, last = min(b[0] for b in big), max(b[0] + b[2] for b in big)
            top = np.median([b[1] for b in big])
            if first < x and x + w < last and y + h < top + 0.5 * tall:
                big.append([x, y, w, h, ids])
    return sorted(big, key=lambda b: b[0]), lab


def code(ch):
    """Glyph file name: the character's code point; case tells capital from small capital."""
    return f"{ord(ch):04x}"


def assign(boxes, chars, widths, gap):
    """Match pieces to letters by width. A letter takes one piece, two pieces (a broken letter),
    or shares one piece with the next letter (touching letters, split at the expected widths);
    a small piece may be skipped (a speck). widths: expected width per letter, same units as
    the boxes. Returns (cost per letter, [(box, char, was_split)]) or None."""
    m, n = len(boxes), len(chars)
    tall = max(b[3] for b in boxes)
    INF = 1e9
    dp = np.full((m + 1, n + 1), INF)
    back = {}
    dp[0, 0] = 0
    for i in range(m + 1):
        for j in range(n + 1):
            c0 = dp[i, j]
            if c0 >= INF:
                continue
            steps = []
            if i < m and j < n:
                steps.append((1, 1, ((boxes[i][2] - widths[j]) / widths[j]) ** 2, "one"))
            if i + 1 < m and j < n and min(boxes[i][2], boxes[i + 1][2]) < 0.45 * widths[j]:
                w2 = boxes[i + 1][0] + boxes[i + 1][2] - boxes[i][0]
                steps.append((2, 1, ((w2 - widths[j]) / widths[j]) ** 2 + 0.05, "merge"))
            if i < m and j + 1 < n:
                w2 = widths[j] + gap + widths[j + 1]
                steps.append((1, 2, ((boxes[i][2] - w2) / w2) ** 2 + 0.08, "split"))
            if i < m:
                steps.append((1, 0, 0.15 if boxes[i][3] < 0.5 * tall else 3.0, "skip"))
            for di, dj, c, kind in steps:
                if c0 + c < dp[i + di, j + dj]:
                    dp[i + di, j + dj] = c0 + c
                    back[(i + di, j + dj)] = (i, j, kind)
    if dp[m, n] >= INF:
        return None
    out, i, j = [], m, n
    while (i, j) != (0, 0):
        pi, pj, kind = back[(i, j)]
        if kind == "one":
            out.append((boxes[pi], chars[pj], False))
        elif kind == "merge":
            a, b = boxes[pi], boxes[pi + 1]
            x0, y0 = min(a[0], b[0]), min(a[1], b[1])
            out.append(([x0, y0, max(a[0] + a[2], b[0] + b[2]) - x0, max(a[1] + a[3], b[1] + b[3]) - y0,
                         a[4] | b[4]], chars[pj], False))
        elif kind == "split":
            x, y, w, h, ids = boxes[pi]
            cut = int(round(w * widths[pj] / (widths[pj] + widths[pj + 1])))
            out.append(([x + cut, y, w - cut, h, ids], chars[pj + 1], True))
            out.append(([x, y, cut, h, ids], chars[pj], True))
        i, j = pi, pj
    return dp[m, n] / n, out[::-1]


titles, extra = [], {}
for f in sorted((OUT / "aligned").glob("*/*.png")):  # errata scans too: more samples
    card = card_of(f)
    layout = layout_of(card)
    x0, y0, x1, y1 = TITLE[layout]
    region = read(f)[y0:y1, x0:x1]
    if layout == "event":
        region = cv2.rotate(region, cv2.ROTATE_90_CLOCKWISE)  # reads bottom to top on the card
    alpha = ink_alpha(region)
    boxes, lab = pieces(alpha)
    sym = None
    if card["is_unique"] and boxes:
        # the unique symbol: the first piece, plus a second tall one if it broke in two
        sym = boxes.pop(0)[:4]
        if (boxes and boxes[0][0] < sym[0] + sym[2] + 0.3 * sym[3] and boxes[0][2] < 0.6 * sym[2]
                and boxes[0][3] > 0.6 * sym[3]):
            b = boxes.pop(0)
            x0_, y0_ = min(sym[0], b[0]), min(sym[1], b[1])
            sym = [x0_, y0_, max(sym[0] + sym[2], b[0] + b[2]) - x0_, max(sym[1] + sym[3], b[1] + b[3]) - y0_]
    extra[f.stem] = (layout, sym)
    chars = [ch for ch in card["name"] if ch != " "]
    word_start = []
    for word in card["name"].split(" "):
        word_start += [True] + [False] * (len(word) - 1)
    titles.append((f.stem, card["name"], alpha, boxes, chars, word_start, lab))

PLAIN_CAP = set("ABCDEFGHIJKLMNOPRSTUVWXYZ")
PLAIN_SMALL = set("abcdefghijklmnoprstuvwxyz")


def cap_height(boxes, chars, ratio):
    caps = [b[3] for b, ch in zip(boxes, chars) if ch in PLAIN_CAP]
    smalls = [b[3] for b, ch in zip(boxes, chars) if ch in PLAIN_SMALL]
    if caps:
        return np.median(caps)
    if smalls and ratio:
        return np.median(smalls) / ratio
    return None


# round 0: titles whose pieces match one to one give the letter widths, gaps and size ratio
ratios, gaps, spaces, widths_known = [], [], [], {}
for stem, name, alpha, boxes, chars, ws, lab in titles:
    if len(boxes) != len(chars):
        continue
    caps = [b[3] for b, ch in zip(boxes, chars) if ch in PLAIN_CAP]
    smalls = [b[3] for b, ch in zip(boxes, chars) if ch in PLAIN_SMALL]
    if caps and smalls:
        ratios.append(np.median(smalls) / np.median(caps))
SMALL_RATIO = float(np.median(ratios))
for stem, name, alpha, boxes, chars, ws, lab in titles:
    if len(boxes) != len(chars):
        continue
    cap_h = cap_height(boxes, chars, SMALL_RATIO)
    for idx in range(1, len(boxes)):
        a, b = boxes[idx - 1], boxes[idx]
        (spaces if ws[idx] else gaps).append((b[0] - (a[0] + a[2])) / cap_h * CAP)
    for b, ch in zip(boxes, chars):
        widths_known.setdefault(ch, []).append(b[2] / cap_h)
GAP = float(np.median(gaps))

# round 1: every title matched by width (catches labels shifted by a broken + a touching letter)
samples, used, skipped = {}, 0, []
placement, sym_samples = {}, []  # per layout (cap height, baseline, centre); unique symbols
mean_w = np.median([w for v in widths_known.values() for w in v])
for stem, name, alpha, boxes, chars, ws, lab in titles:
    if not boxes:
        skipped.append(f"{stem}: no pieces")
        continue
    cap_h = cap_height(boxes, chars, SMALL_RATIO) if len(boxes) == len(chars) else None
    if cap_h is None:
        cap_h = np.percentile([b[3] for b in boxes], 90)
    exp = [np.median(widths_known[ch]) * cap_h if ch in widths_known else mean_w * cap_h for ch in chars]
    res = assign(boxes, chars, exp, GAP / CAP * cap_h)
    if res is None or res[0] > 0.06:
        skipped.append(f"{stem}: {len(boxes)} pieces for {len(chars)} letters"
                       + ("" if res is None else f", best width match {res[0]:.3f}"))
        continue
    used += 1
    matched = res[1]
    # with the letters known, measure the capital height again on the matched boxes
    cap_h = cap_height([m[0] for m in matched], [m[1] for m in matched], SMALL_RATIO) or cap_h
    scale = CAP / cap_h
    base_boxes = [b for b, ch, _ in matched if ch in PLAIN_CAP | PLAIN_SMALL]
    baseline = np.median([b[1] + b[3] for b in base_boxes])
    layout, sym = extra[stem]
    first_x, last_x = matched[0][0][0], matched[-1][0][0] + matched[-1][0][2]
    group_left = sym[0] if sym is not None else first_x  # the symbol is part of the title
    placement.setdefault(layout, []).append((cap_h, baseline, (group_left + last_x) / 2))
    if sym is not None:
        sx, sy, sw, sh = sym
        crop = alpha[max(sy - 3, 0):sy + sh + 3, max(sx - 3, 0):sx + sw + 3]
        sym_samples.append((cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
                            (max(sy - 3, 0) - baseline) * scale, (first_x - (sx + sw)) * scale, sh * scale))
    for (x, y, w, h, ids), ch, was_split in matched:
        pad = 3
        x0 = max(x - pad, 0) if not was_split else x
        x1 = x + w + pad if not was_split else x + w
        # only this letter's own ink (plus its soft edge): no overhanging neighbour
        own = np.isin(lab, list(ids)).astype(np.uint8)
        own = cv2.dilate(own, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
        crop = (alpha * own)[max(y - pad, 0):y + h + pad, x0:x1]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        top = (max(y - pad, 0) - baseline) * scale  # top of the crop relative to the baseline
        samples.setdefault(code(ch), []).append({"crop": crop, "top": top, "split": was_split,
                                                 "from": stem})


def place(crop, top, dx, dy, W, H, B):
    m = cv2.moments(crop)
    cx = m["m10"] / max(m["m00"], 1e-6)
    M = np.float32([[1, 0, W / 2 - cx + dx], [0, 1, B + top + dy]])
    return cv2.warpAffine(crop, M, (W, H), flags=cv2.INTER_LINEAR)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


metrics = {"cap": CAP, "gap": GAP, "space": float(np.median(spaces)), "small_ratio": SMALL_RATIO,
           "glyphs": {}}
dropped = []
B = int(CAP * 1.6)
H, W = int(CAP * 2.2), int(CAP * 2.4)
for k, ss in samples.items():
    if any(not s["split"] for s in ss):
        ss = [s for s in ss if not s["split"]]  # whole letters are better than split ones
    if len(ss) > MAX_SAMPLES:  # plenty for a median; keeps memory and time in check
        ss = random.Random(1).sample(ss, MAX_SAMPLES)
    shifts = [[0.0, 0.0] for _ in ss]
    for it in range(4):
        imgs = [place(s["crop"], s["top"], d[0], d[1], W, H, B) for s, d in zip(ss, shifts)]
        mean = np.mean(imgs, axis=0)
        if it == 3:
            break
        if it == 2 and len(ss) >= 3:
            # drop samples that do not look like the rest of their class (mislabelled pieces)
            scores = [ncc(im, mean) for im in imgs]
            keep = [i for i, sc in enumerate(scores) if sc >= 0.6]
            for i, sc in enumerate(scores):
                if sc < 0.6:
                    dropped.append(f"{chr(int(k, 16))} from {ss[i]['from']} ({sc:.2f})")
            if keep:
                ss, shifts = [ss[i] for i in keep], [shifts[i] for i in keep]
            continue
        # line every sample up with the mean by shape (phase correlation), within limits
        for i, im in enumerate(imgs):
            (sx, sy), _ = cv2.phaseCorrelate(im.astype(np.float64), mean.astype(np.float64))
            if abs(sx) < CAP * 0.3 and abs(sy) < CAP * 0.15:
                shifts[i][0] += sx
                shifts[i][1] += sy
    # sharpen: a steep curve around half coverage gives crisp edges back
    sharp = np.clip((mean - 0.5) * 3 + 0.5, 0, 1)
    sharp = cv2.GaussianBlur(sharp, (0, 0), 0.6)
    # specks: ink pieces under 2 % of the letter's ink (accents and dots are bigger)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats((sharp > 0.3).astype(np.uint8))
    total = st_[1:, cv2.CC_STAT_AREA].sum()
    for i in range(1, n_):
        if st_[i, cv2.CC_STAT_AREA] < 0.02 * total:
            sharp[cv2.dilate((lab_ == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
    ys, xs = np.nonzero(sharp > 0.02)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if chr(int(k, 16)) in ".,'" and y1 - y0 > CAP * 0.5:  # a letter cut out as punctuation: Times instead
        skipped.append(f"{chr(int(k, 16))}: {y1 - y0} px high, a misread letter")
        continue
    cv2.imwrite(str(FONT / f"{k}.png"), (sharp[y0:y1, x0:x1] * 255).astype(np.uint8))
    metrics["glyphs"][k] = {"top": int(y0 - B), "width": int(x1 - x0), "height": int(y1 - y0),
                            "samples": len(ss)}



def compose_accented(base_k, accent_from_k, out_k):
    """A letter with an accent: the base glyph, the accent cut from another accented letter."""
    base = cv2.imread(str(FONT / f"{base_k}.png"), cv2.IMREAD_GRAYSCALE)
    acc_src = cv2.imread(str(FONT / f"{accent_from_k}.png"), cv2.IMREAD_GRAYSCALE)
    rows = np.nonzero(acc_src.max(axis=1) > 60)[0]
    gaps_ = np.nonzero(np.diff(rows) > 1)[0]
    if not len(gaps_):
        return
    accent = acc_src[:rows[gaps_[0]] + 1]
    ys, xs = np.nonzero(accent > 20)
    accent = accent[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    space = int(round(CAP * 0.06))
    W = max(base.shape[1], accent.shape[1])
    out = np.zeros((accent.shape[0] + space + base.shape[0], W), np.uint8)
    ax = (W - accent.shape[1]) // 2 + int(round(base.shape[1] * 0.05))
    out[:accent.shape[0], ax:ax + accent.shape[1]] = accent
    bx = (W - base.shape[1]) // 2
    out[accent.shape[0] + space:, bx:bx + base.shape[1]] = base
    cv2.imwrite(str(FONT / f"{out_k}.png"), out)
    bm = metrics["glyphs"][base_k]
    metrics["glyphs"][out_k] = {"top": bm["top"] - accent.shape[0] - space, "width": W,
                                "height": out.shape[0], "samples": 0, "composed": True}


def stems(a, cover=0.75):
    """Vertical stems: runs of columns inked over most of the letter's height; (start, end) each."""
    ys = np.nonzero(a.max(axis=1) > 0.5)[0]
    if not len(ys):
        return []
    h = ys.max() - ys.min() + 1
    col = (a > 0.5).sum(axis=0) >= cover * h
    runs, start = [], None
    for x, c in enumerate(list(col) + [False]):
        if c and start is None:
            start = x
        elif not c and start is not None:
            runs.append((start, x))
            start = None
    return runs


def complete_H():
    """The capital H's crossbar does not reach its right leg, so the right leg is a piece of its own
    and most H samples are the left leg and the bar only. Add the right leg: the averaged left leg
    mirrored, at the leg spacing of the H samples that came through whole."""
    k = "0048"
    whole = []
    for smp in samples.get(k, []):
        r = stems(np.clip(smp["crop"], 0, 1))
        if len(r) >= 2:
            whole.append(((r[-1][0] + r[-1][1]) - (r[0][0] + r[0][1])) / 2)
    g = cv2.imread(str(FONT / f"{k}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    r = stems(g)
    if not whole or len(r) != 1:
        return  # already whole, or nothing to measure the spacing on
    d = int(round(np.median(whole)))
    s0, s1 = r[0]
    leg = g[:, s0:s1][:, ::-1]
    W = max(g.shape[1], s0 + d + (s1 - s0))
    out = np.zeros((g.shape[0], W), np.float32)
    out[:, :g.shape[1]] = g
    out[:, s0 + d:s1 + d] = np.maximum(out[:, s0 + d:s1 + d], leg)
    cv2.imwrite(str(FONT / f"{k}.png"), (out * 255).astype(np.uint8))
    metrics["glyphs"][k]["width"] = W
    metrics["glyphs"][k]["completed"] = f"right leg from {len(whole)} whole sample(s)"


complete_H()

# title size and place per layout, in the title area's own pixels (events: turned upright)
metrics["layouts"] = {lay: {"cap_px": float(np.median([v[0] for v in vs])),
                            "baseline": float(np.median([v[1] for v in vs])),
                            "centre": float(np.median([v[2] for v in vs]))}
                      for lay, vs in placement.items()}
# the unique symbol: averaged like a letter, centred on its ink
B_, H_, W_ = int(CAP * 1.6), int(CAP * 2.2), int(CAP * 2.4)
acc = np.mean([place(c, t, 0, 0, W_, H_, B_) for c, t, _, _ in sym_samples], axis=0)
sharp = cv2.GaussianBlur(np.clip((acc - 0.5) * 3 + 0.5, 0, 1), (0, 0), 0.6)
ys, xs = np.nonzero(sharp > 0.02)
cv2.imwrite(str(FONT / "unique.png"), (sharp[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8))
metrics["unique"] = {"top": int(ys.min() - B_), "width": int(xs.max() + 1 - xs.min()),
                     "height": int(ys.max() + 1 - ys.min()), "samples": len(sym_samples),
                     "gap": float(np.median([g for _, _, g, _ in sym_samples]))}

# the only é and É (Théodred, Éowyn) are touching or mis-sized on their cards: compose them
compose_accented("0065", "00fa", "00e9")  # é = e + the accent of ú (Dúnhere)
compose_accented("0045", "00fa", "00c9")  # É = E + the same accent
# the only í (Celebrían's Stone) was taken as a capital I: compose it from the small i as well
compose_accented("0069", "00fa", "00ed")
(FONT / "metrics.json").write_text(json.dumps(metrics, indent=1))
print(f"{used} of {len(titles)} titles used, {len(samples)} letter classes, gap {GAP:.1f}, "
      f"space {metrics['space']:.1f}, small/cap {SMALL_RATIO:.2f}")
for s in skipped:
    print("  skipped", s)
for s in dropped:
    print("  dropped", s)
few = sorted((v["samples"], k) for k, v in metrics["glyphs"].items())[:12]
print("fewest samples:", ", ".join(f"{chr(int(k, 16))}={n}" for n, k in few))
