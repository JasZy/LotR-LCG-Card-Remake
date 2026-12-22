"""Set a title with the letters built by title_font.py.

render(text, cap_px) -> (alpha float32 0..1, baseline_row). Glyphs are placed left to right with
the measured letter gap and word space, scaled so capitals are cap_px tall.
"""
import json
from pathlib import Path

import cv2
import numpy as np

_cache = {}


def _load(font_dir):
    if font_dir not in _cache:
        m = json.loads((Path(font_dir) / "metrics.json").read_text())
        g = {k: cv2.imread(str(Path(font_dir) / f"{k}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
             for k in m["glyphs"]}
        if "002e" not in g and "002c" in g:
            # no "." on any scanned title (Mr. Underhill): a round dot, a fifth of the capital height, on the baseline
            d = int(round(m["cap"] * 0.2))
            dot = np.zeros((d, d), np.float32)
            cv2.circle(dot, (d // 2, d // 2), d // 2, 1.0, -1, lineType=cv2.LINE_AA)
            g["002e"] = cv2.GaussianBlur(dot, (0, 0), 0.6)
            m["glyphs"]["002e"] = {"width": d, "height": d, "top": -d}
        # the "," title_font.py found (2 samples) is a mis-cut letter: a dot with a tail down to the
        # left instead, sitting on the baseline like the dot
        d = int(round(m["cap"] * 0.2))
        h = int(round(d * 1.9))
        com = np.zeros((h, d + 2), np.float32)
        cv2.circle(com, (d // 2 + 1, d // 2), d // 2, 1.0, -1, lineType=cv2.LINE_AA)
        tail = np.array([[d - 1, d // 2], [d // 2 + 2, d // 2 + 2], [2, h - 1], [d // 2 + 3, h - 2]], np.int32)
        cv2.fillConvexPoly(com, tail, 1.0, lineType=cv2.LINE_AA)
        g["002c"] = cv2.GaussianBlur(com, (0, 0), 0.6)
        m["glyphs"]["002c"] = {"width": d + 2, "height": h, "top": -d}
        # the averaged small "h" is smeared (two widths averaged): the capital H at small-capital
        # size instead (n is N at 0.71, h's measured width is H's at that scale)
        if "0048" in g and "006e" in g:
            k = m["glyphs"]["006e"]["height"] / m["glyphs"]["0048"]["height"]
            H = m["glyphs"]["0048"]
            w, h = round(H["width"] * k), round(H["height"] * k)
            g["0068"] = cv2.resize(g["0048"], (w, h), interpolation=cv2.INTER_AREA)
            m["glyphs"]["0068"] = {"width": w, "height": h, "top": round(H["top"] * k)}
        _cache[font_dir] = (m, g)
    return _cache[font_dir]


def _fallback(ch, m, glyphs):
    """A character no scanned title has (the encounter cards: Injured Companion, It Likes
    Riddles?, "Seize Them!"): a small letter is its capital at small-capital size (as the h);
    anything else is set in Times New Roman Bold with capitals the lettering's height."""
    k, K = f"{ord(ch):04x}", f"{ord(ch.upper()):04x}"
    if ch.islower() and K in glyphs:
        r = m["small_ratio"]
        G = m["glyphs"][K]
        w, h = max(1, round(G["width"] * r)), max(1, round(G["height"] * r))
        glyphs[k] = cv2.resize(glyphs[K], (w, h), interpolation=cv2.INTER_AREA)
        m["glyphs"][k] = {"width": w, "height": h, "top": round(G["top"] * r)}
        return
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype("C:/Windows/Fonts/timesbd.ttf", int(round(m["cap"] / 0.66)))
    im = Image.new("L", (int(m["cap"] * 3), int(m["cap"] * 3)), 0)
    ImageDraw.Draw(im).text((m["cap"], m["cap"] * 2), ch, font=f, fill=255, anchor="ls")
    a = np.array(im, np.float32) / 255
    ys, xs = np.nonzero(a > 0.05)
    glyphs[k] = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m["glyphs"][k] = {"width": int(xs.max() - xs.min() + 1), "height": int(ys.max() - ys.min() + 1),
                      "top": int(ys.min() - m["cap"] * 2)}


def render(text, cap_px, font_dir, tracking=1.0):
    m, glyphs = _load(str(font_dir))
    s = cap_px / m["cap"]
    pad = int(cap_px)
    parts, x = [], pad
    for ch in text:
        if ch == " ":
            x += m["space"] * s * tracking
            continue
        k = f"{ord(ch):04x}"
        if k not in glyphs:
            _fallback(ch, m, glyphs)
        gm = m["glyphs"][k]
        img = cv2.resize(glyphs[k], (max(1, round(gm["width"] * s)), max(1, round(gm["height"] * s))),
                         interpolation=cv2.INTER_AREA)
        parts.append((x, gm["top"] * s, img))
        x += gm["width"] * s + m["gap"] * s * tracking
    x -= m["gap"] * s * tracking
    base = int(round(cap_px * 1.4))
    H, W = int(cap_px * 2.2), int(x + pad)
    out = np.zeros((H, W), np.float32)
    for gx, top, img in parts:
        ix, iy = int(round(gx)), int(round(base + top))
        h, w = img.shape
        out[iy:iy + h, ix:ix + w] = np.maximum(out[iy:iy + h, ix:ix + w], img)
    ys, xs = np.nonzero(out > 0.02)
    x0, x1 = xs.min(), xs.max() + 1
    return out[:, x0:x1], base
