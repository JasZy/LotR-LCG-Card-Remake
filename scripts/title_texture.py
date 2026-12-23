"""title_texture.py - the title bars' own texture back into the templates.

The templates' title bars came out as soft white clouds where the scans show grey marble with fine
crack veins (enemies, ship-enemies) or the burdens' blotchy parchment, and the burdens' spikes at the
column's ends were cut short (user, 2026-12-23). The per-pixel median over hundreds of scans that
are a pixel or two apart, with a loose ink mask (the grey veins counted as ink), smoothed it away.

Here, per bar: every scan of the type is lined up on the others by phase correlation on the bar
itself (lettering left out), each scan's tint is brought to the common one, and the median is
taken over the scans without near-black lettering at each pixel. Where every scan has ink (the
frame's lines, the spikes' dark shading: on every card) the plain median of the lined-up scans is
kept. Only the template's colour changes; its alpha (the hand-finished mask) stays.

Run after templates.py, banner_templates.py and treasures_other.py: title_texture.py OUT
(banner_templates.py and treasures_other.py call it for their own templates.)
"""
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

from cards import CARDS, ENCOUNTER_MANIFEST, file_stem

# per template: its scans, the bar (x0, y0, x1, y1: the inside, where the median replaces the
# template) and the padding around it the scans are lined up on
BARS = {
    "enemy": {"tpl": "encounter/templates/enemy_encounter.png", "scans": ("enemy", "enemy"),
              "bar": (300, 1238, 1280, 1324)},
    # the ship's frame: dragon jaws over both ends of the bar (they stay, from the ship scans)
    "ship-enemy": {"tpl": "encounter/templates/enemy_ship-enemy.png", "scans": ("enemy", "ship-enemy"),
                   "bar": (190, 1205, 1380, 1345),
                   # the bar's light inside between the jaws: all 12 titles cover its middle, so the
                   # median keeps their ghost letters there; LaMa fills what is darker than the marble
                   "fill": (390, 1232, 1180, 1318),
                   "keep": [(1238, 1170, 1395, 1244)]},  # the set number's plate: the template's (no digits)
    "treachery": {"tpl": "encounter/templates/treachery_encounter.png", "scans": ("treachery", "treachery"),
                  "bar": (176, 330, 280, 1090)},   # the column, reading upward
    "location": {"tpl": "encounter/templates/location_encounter.png", "scans": ("location", "location"),
                 "bar": (315, 142, 1238, 242)},
    "objective": {"tpl": "encounter/templates/objective_encounter.png", "scans": ("objective", "objective"),
                  "bar": (205, 168, 1355, 272)},
    "objective-ally": {"tpl": "encounter/templates/objective-ally_encounter.png",
                       "scans": ("objective-ally", "objective-ally"), "bar": (205, 168, 1355, 272)},
    "objective-location": {"tpl": "encounter/templates/objective-location_encounter.png",
                           "scans": ("objective-location", "objective-location"), "bar": (205, 168, 1355, 272),
                           "donor": (220, 178, 1340, 262)},  # 8 scans: the median keeps ghost letters
    # the burden's title column, its spiked ends included
    # 14 scans, every title over the column's middle: a median keeps ghost letters there, so the
    # column is one scan's (the one with the least lettering), its letters filled by LaMa
    "burden": {"tpl": "treasures/burden.png", "dir": "treasures/aligned/burden",
               "bar": (170, 280, 302, 1160), "donor": (196, 372, 278, 1070)},
}
PAD = 30
INK = 60  # lettering: darker than its surroundings by this much (the marble's veins are lighter)


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def write(p, img):
    cv2.imencode(".png", img)[1].tofile(str(p))


def ink_mask(img, threshold=INK):
    """Near-black, unsaturated strokes: the lettering (as templates.ink_mask, stricter)."""
    u8 = img.clip(0, 255).astype(np.uint8)
    lum = cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY)
    bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    diff = bg.astype(np.int16) - lum
    sat = u8.max(axis=2).astype(np.int16) - u8.min(axis=2)
    ink = (diff > threshold) & ((sat < 30) | (diff > 70))
    return cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


def nanmedian(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(a, axis=0)


def highpass(c, ink):
    g = c.mean(-1)
    return np.where(ink, 0, g - cv2.GaussianBlur(g, (0, 0), 2)).astype(np.float32)


def shift(img, dx, dy, nearest=False):
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, M, img.shape[1::-1], borderMode=cv2.BORDER_REFLECT,
                          flags=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC)


def bar_texture(stack):
    """The lined-up, ink-free median of the crops, and the plain median of the lined-up crops."""
    stack = stack.astype(np.float32)
    inks = np.stack([ink_mask(c) for c in stack])
    ref = np.median(stack, 0)
    for i in range(len(stack)):  # one tint: each crop's ink-free part onto the common one
        ok = ~inks[i]
        stack[i] *= np.median(ref[ok], 0) / np.maximum(np.median(stack[i][ok], 0), 1)
    cur, cink = stack, inks
    for _ in range(2):
        med = nanmedian(np.where(cink[..., None], np.nan, cur))
        rh = highpass(np.nan_to_num(med), np.isnan(med[..., 0]))
        moved = []
        for c, ik in zip(stack, inks):
            (dx, dy), _ = cv2.phaseCorrelate(rh, highpass(c, ik))
            if abs(dx) > 6 or abs(dy) > 6:
                dx = dy = 0
            moved.append((shift(c, dx, dy), shift(ik.astype(np.uint8), dx, dy, True) > 0))
        cur = np.stack([m[0] for m in moved])
        cink = np.stack([m[1] for m in moved])
    clean = nanmedian(np.where(cink[..., None], np.nan, cur))
    return clean, np.median(cur, 0)


def scans_of(name, out):
    b = BARS[name]
    if "dir" in b:
        return sorted((out / b["dir"]).glob("*.png"))
    layout, typ = b["scans"]
    return [out / "encounter" / "aligned" / layout / f"{file_stem(e)}.png" for e in ENCOUNTER_MANIFEST
            if CARDS[e["code"]]["type_code"] == typ and not e["errata"]]


def donor(name, b, stack, out, box):
    """The bar from the one scan with the least lettering inside `donor`, its letters filled by LaMa;
    the template's colour level kept (the scan's tint brought to the template's)."""
    import lama
    X0, Y0, X1, Y1 = box
    dx0, dy0, dx1, dy1 = b["donor"]
    sub = (slice(dy0 - Y0, dy1 - Y0), slice(dx0 - X0, dx1 - X0))
    inks = [ink_mask(c.astype(np.float32), 25) for c in stack]
    i = int(np.argmin([ik[sub].sum() for ik in inks]))
    m = np.zeros(inks[i].shape, np.uint8)
    m[sub] = inks[i][sub]
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    tex = lama.fill(np.ascontiguousarray(stack[i]), m * 255).astype(np.float32)
    tp = out / b["tpl"]
    tpl = read(tp)
    part = tpl[Y0:Y1, X0:X1, :3].astype(np.float32)
    inner = (slice(PAD, -PAD), slice(PAD, -PAD))
    tex *= np.median(part[inner].reshape(-1, 3), 0) / np.maximum(np.median(tex[inner].reshape(-1, 3), 0), 1)
    w = np.zeros(m.shape, np.float32)
    w[PAD + 3:-PAD - 3, PAD + 3:-PAD - 3] = 1
    w = cv2.GaussianBlur(w, (0, 0), 2)[..., None]
    tpl[Y0:Y1, X0:X1, :3] = (w * tex + (1 - w) * part).clip(0, 255).astype(np.uint8)
    write(tp, tpl)
    print(f"title_texture {name}: from one scan (#{i} of {len(stack)}), {int(m.sum())} px of its letters filled by LaMa")


def apply(out, names=None):
    out = Path(out)
    for name in names or BARS:
        b = BARS[name]
        tp = out / b["tpl"]
        files = [p for p in scans_of(name, out) if p.exists()]
        if not tp.exists() or len(files) < 3:
            print(f"title_texture {name}: skipped ({len(files)} scans)")
            continue
        x0, y0, x1, y1 = b["bar"]
        X0, Y0, X1, Y1 = x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD
        stack = np.stack([read(p)[Y0:Y1, X0:X1, :3] for p in files])
        if "donor" in b:
            donor(name, b, stack, out, (X0, Y0, X1, Y1))
            continue
        clean, plain = bar_texture(stack)
        holes = np.isnan(clean[..., 0])
        tex = np.where(holes[..., None], plain, np.nan_to_num(clean))  # ink on every scan: frame, kept
        # lettering every scan has at the same spot would come through the plain median: filled
        ghost = ink_mask(tex) & holes & ~ink_mask(plain, 120)
        if ghost.any():
            tex = cv2.inpaint(tex.clip(0, 255).astype(np.uint8), ghost.astype(np.uint8) * 255, 5,
                              cv2.INPAINT_TELEA).astype(np.float32)
        if "fill" in b:
            import lama
            fx0, fy0, fx1, fy1 = b["fill"]
            m = np.zeros(holes.shape, np.uint8)
            sub = (slice(fy0 - Y0, fy1 - Y0), slice(fx0 - X0, fx1 - X0))
            m[sub] = (holes | ink_mask(tex, 20))[sub]
            m = cv2.dilate(m, np.ones((5, 5), np.uint8))
            tex = lama.fill(np.ascontiguousarray(tex.clip(0, 255).astype(np.uint8)), m * 255).astype(np.float32)
            print(f"  {name}: {int(m.sum())} px of the title's middle filled by LaMa")
        tpl = read(tp)
        w = np.zeros((Y1 - Y0, X1 - X0), np.float32)
        w[PAD + 3:-PAD - 3, PAD + 3:-PAD - 3] = 1
        for kx0, ky0, kx1, ky1 in b.get("keep", []):
            w[max(ky0 - Y0, 0):ky1 - Y0, max(kx0 - X0, 0):kx1 - X0] = 0
        w = cv2.GaussianBlur(w, (0, 0), 2)[..., None]
        part = tpl[Y0:Y1, X0:X1, :3].astype(np.float32)
        tpl[Y0:Y1, X0:X1, :3] = (w * tex + (1 - w) * part).clip(0, 255).astype(np.uint8)
        write(tp, tpl)
        print(f"title_texture {name}: {len(files)} scans, {int(holes[PAD:-PAD, PAD:-PAD].sum())} px kept plain, "
              f"{int(ghost.sum())} px of ghost letters filled")


if __name__ == "__main__":
    apply(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else None)
