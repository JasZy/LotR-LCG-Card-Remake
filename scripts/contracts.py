"""Contracts: their own layout (art on top, a grey text box with a title banner, a "SIDE A/B" label
and a "CONTRACT" bar). Only 12 scans, so this script does the whole chain for them by itself:

1. align every contract scan to Council of the Wise (out/contracts/aligned/<code> - <name> (Side X).png)
2. templates out/contracts/contract_{A,B,none}.png: the median of all 12 with each scan's text
   left out (title, rules text, flavour sit at other places on each card), each scan's light evened
   first; the SIDE A / SIDE B label from the median of the scans of that side; "none" (the one-sided
   contracts) has no label: that band comes from those two scans. Alpha: the box and its frame,
   plus the vine ornaments where they lie over the art (where the scans agree).
3. build every contract side with build_cards' text setting, footer and bleed.
Run: contracts.py OUT DATA [--templates]   (templates are made when missing or with --templates)
"""
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

REDO = "--templates" in sys.argv
sys.argv = [a for a in sys.argv if a != "--templates"]  # build_cards reads sys.argv when imported
import build_cards as bc  # noqa: E402
import titletype  # noqa: E402
from cards import CARDS  # noqa: E402

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
WORK = OUT / "contracts"
ALIGNED = WORK / "aligned"
REF = "22091"  # Council of the Wise

# geometry (aligned to Council of the Wise)
CENTRE_X = 784
BOX = (145, 1050, 1423, 2005)          # x0 y0 x1 y1 of the text box with its frame
BANNER = (190, 878, 1378, 1065)        # title banner with its frame
INTERIOR = (172, 1168, 1396, 1884)     # parchment where the rules text sits: text is removed here
TITLE_ZONE = (222, 922, 1346, 1040)    # inside the title banner: the title is removed here
LABEL = (440, 1062, 1128, 1162)        # the SIDE A / SIDE B label
NOLABEL = (172, 1062, 1396, 1170)      # one-sided contracts: parchment where the others have the label
TITLE_CAP, TITLE_BASE, TITLE_MAX_W = 53, 1003, 1080
SIZE_MAX = 58  # the contracts print their text a little smaller than the other cards
TEXT_BOX = {"A": (208, 1345, 1200, 1878), "B": (208, 1345, 1200, 1878), "none": (208, 1345, 1190, 1878)}

FIXES = {  # RingsDB typos and lost line breaks, checked against the scans
    "21074": [("flavor", "choose you companions", "choose your companions")],
    "22024": [("flavor", "reasonably Reward", "reasonable Reward"), ("flavor", 'that"s', "that's"),
              ("flavor", "door - the", "door \u2013 the")],
    "22091": [("text", "deck. <b>Response</b>", "deck.\n<b>Response</b>"), ("flavor", 'lords"', "lords'")],
    "22134": [("text", "hero card type\r\n", "hero card type.\r\n"),
              ("text", "once per phase\r\n", "once per phase.\r\n"),
              ("flavor", 'of the King" he said', 'of the King," he said')],
    "22147": [("text", "50 players cards", "50 player cards"), ("flavor", "think and thin", "thick and thin"), ("flavor", "thin - to", "thin \u2013 to")],
}


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def write(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(p))


def side_of(path):
    m = re.search(r"\(Side ([AB])\)", Path(path).name)
    return m.group(1) if m else "none"


SCANS = [m for m in bc.MANIFEST if m["type"] == "contract"]


def stem(m):
    s = side_of(m["path"])
    name = re.sub(r'[<>:"/\\|?*]', "_", m["name"])
    return f"{m['code']} - {name}" + (f" (Side {s})" if s != "none" else "")


# ---------- 1. align ----------

def align():
    sift = cv2.SIFT_create(nfeatures=8000)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def feat(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        return sift.detectAndCompute(cv2.createCLAHE(2.0, (8, 8)).apply(g), None)

    ref = read(next(m["path"] for m in SCANS if m["code"] == REF))[..., :3]
    rk, rd = feat(ref)
    for m in SCANS:
        out = ALIGNED / (stem(m) + ".png")
        if out.exists():
            continue
        im = read(m["path"])[..., :3]
        k, d = feat(im)
        good = [a for a, b in bf.knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
        s = np.float32([k[a.queryIdx].pt for a in good]) * 2
        t = np.float32([rk[a.trainIdx].pt for a in good]) * 2
        A, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=4,
                                            maxIters=20000, confidence=.999)
        write(out, cv2.warpAffine(im, A, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_REPLICATE))
        print(f"aligned {out.stem:45} inliers {int(inl.sum()):5} scale {math.hypot(A[0, 0], A[1, 0]):.4f}")


# ---------- 2. templates ----------

def ink_mask(img):
    """Dark marks (letters) on the light parchment: darker than the local background."""
    g = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(g, 41).astype(np.float32)
    ink = g.astype(np.float32) < bg - 18
    return cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def zone(mask_shape, *rects):
    z = np.zeros(mask_shape, bool)
    for x0, y0, x1, y1 in rects:
        z[y0:y1, x0:x1] = True
    return z


def masked_median(stack, keep):
    """Per pixel median of the scans where keep is True; NaN where none is kept."""
    s = stack.copy()
    s[~keep] = np.nan
    return np.nanmedian(s, axis=0)


def even_light(stack, region):
    """Scale each scan's colour so its parchment matches the group's (scans differ in exposure)."""
    x0, y0, x1, y1 = region
    means = np.array([np.median(s[y0:y1, x0:x1].reshape(-1, 3), 0) for s in stack])
    target = np.median(means, 0)
    return stack * (target / means)[:, None, None, :]


def fill(img, hole):
    """Inpaint the pixels no scan could give (rare)."""
    if not hole.any():
        return img
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.inpaint(u8, hole.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA).astype(np.float32)


def make_templates():
    names = sorted(ALIGNED.glob("*.png"))
    sides = [side_of(n) for n in names]
    stack = np.stack([read(n)[..., :3] for n in names]).astype(np.float32)
    H, W = stack.shape[1:3]
    stack = even_light(stack, INTERIOR)
    inks = np.stack([ink_mask(s) for s in stack])
    plain = np.median(stack, 0)

    # text removed in the parchment and the title banner: the median of the scans without ink there
    text_zone = zone((H, W), INTERIOR, TITLE_ZONE)
    clean = masked_median(stack, ~inks[..., None].repeat(3, -1))
    hole = np.isnan(clean[..., 0]) & text_zone
    base = np.where(text_zone[..., None], np.nan_to_num(clean), plain)
    base = fill(base, hole)

    # where the scans agree (frame, vines, banner): the template; elsewhere the art shows
    dev = np.median(np.abs(stack - plain).mean(3), 0)
    core = zone((H, W), BOX, BANNER)
    near = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) > 0
    agree = np.clip((16 - cv2.GaussianBlur(dev, (0, 0), 2)) / 8, 0, 1) * near
    # only agreement connected to the box counts (art that happens to agree stays art)
    n, lab = cv2.connectedComponents(((agree > 0.5) | core).astype(np.uint8))
    keep = np.isin(lab, np.unique(lab[core]))
    alpha = np.maximum(core.astype(np.float32), agree * keep)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    alpha[core] = 1

    def label_from(which, rect):
        idx = [i for i, s in enumerate(sides) if s == which]
        x0, y0, x1, y1 = rect
        out = base.copy()
        part = stack[idx][:, y0:y1, x0:x1]
        if which == "none":  # two scans: leave out their ink, average the rest
            k = ~inks[idx][:, y0:y1, x0:x1]
            p = masked_median(part, k[..., None].repeat(3, -1))
            p = fill(np.nan_to_num(p), np.isnan(p[..., 0]))
        else:
            p = np.median(part, 0)
        # feather the patch into the base
        f = np.zeros((y1 - y0, x1 - x0), np.float32)
        f[6:-6, 6:-6] = 1
        f = cv2.GaussianBlur(f, (0, 0), 3)[..., None]
        out[y0:y1, x0:x1] = p * f + out[y0:y1, x0:x1] * (1 - f)
        return out

    for which, rect in (("A", LABEL), ("B", LABEL), ("none", NOLABEL)):
        t = label_from(which, rect)
        rgba = np.dstack([np.clip(t, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])
        write(WORK / f"contract_{which}.png", rgba)
        print("template", which, "from", sides.count(which), "scans")


# ---------- 3. build ----------

def flavours(flavor):
    """The quotes with their sources: side A gets the first, side B the second (or the only one)."""
    lines = [l for l in re.split(r"\r?\n", flavor or "") if l.strip()]
    out, cur = [], []
    for l in lines:
        cur.append(l)
        if re.match(r"^\s*[-\u2013\u2014]", l):
            out.append("\n".join(cur))
            cur = []
    if cur:
        out.append("\n".join(cur))
    return out


def side_text(card, side):
    text = card.get("text") or ""
    if side == "none":
        return text
    parts = re.split(r"<b>Side ([AB])</b>\s*", text)
    d = dict(zip(parts[1::2], parts[2::2]))
    return d[side].strip()


def build(card, side, scan):
    tpl = read(WORK / f"contract_{side}.png")
    a = tpl[..., 3].astype(np.float32) / 255
    a = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bc.ART_OVERLAP + 1,) * 2))
    a = cv2.GaussianBlur(a, (0, 0), bc.ART_FADE)[..., None]
    img = tpl[..., :3].astype(np.float32) * a + scan.astype(np.float32) * (1 - a)

    mask = np.zeros(img.shape[:2], np.float32)
    title, base = titletype.render(card["name"], TITLE_CAP, bc.FONT_DIR)
    if title.shape[1] > TITLE_MAX_W:
        title = cv2.resize(title, (TITLE_MAX_W, title.shape[0]), interpolation=cv2.INTER_AREA)
    ty, tx = TITLE_BASE - base, int(round(CENTRE_X - title.shape[1] / 2))
    h, w = title.shape
    mask[ty:ty + h, tx:tx + w] = np.maximum(mask[ty:ty + h, tx:tx + w], title)

    q = flavours(card.get("flavor"))
    c = dict(card, traits=None, text=side_text(card, side),
             flavor=(q[1] if side == "B" and len(q) > 1 else q[0]) if q else "")
    bc.TEXT_BOX["contract"] = TEXT_BOX[side]
    for size in range(SIZE_MAX, bc.SIZE_MIN - 1, -1):
        blocks, end = bc.layout_text(c, "contract", size)
        if end <= TEXT_BOX[side][3]:
            break
    from PIL import Image
    pm = Image.fromarray((mask * 255).astype(np.uint8))
    for lines, sz in blocks:
        bc.draw_tokens(pm, lines, sz)
    ink = np.array(pm, np.float32)[..., None] / 255
    img = img * (1 - ink) + np.array(bc.INK[::-1], np.float32) * ink
    img = bc.rebleed(img)
    bc.footer(img, card)
    return img.clip(0, 255).astype(np.uint8), size


def main():
    align()
    if REDO or not all((WORK / f"contract_{s}.png").exists() for s in ("A", "B", "none")):
        make_templates()
    for m in SCANS:
        card = dict(CARDS[m["code"]])
        for field, bad, good in FIXES.get(card["code"], []):
            assert bad in card[field], f"{card['code']}: fix no longer matches: {bad}"
            card[field] = card[field].replace(bad, good)
        side = side_of(m["path"])
        scan = read(ALIGNED / (stem(m) + ".png"))[..., :3]
        img, size = build(card, side, scan)
        rel = Path(m["path"]).relative_to(bc.ROOT).with_suffix("")
        for sub, opts in bc.FORMATS.items():
            out = bc.card_path(rel, sub)
            out.parent.mkdir(parents=True, exist_ok=True)
            bc.save(out, img, **opts)
        print(f"{stem(m):45} text {size}px", flush=True)


if __name__ == "__main__":
    main()
