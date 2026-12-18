"""Player side quests: landscape cards, scanned turned a quarter (1384 x 1889, title reading down).
Only 10 scans, 2 per sphere, so this script does their whole chain by itself, on the card turned
upright (1889 x 1384), and turns the result back:

1. align every scan to Delay the Enemy (out/side_quests/aligned/)
2. templates out/side_quests/psq_<sphere>.png, only the title banner's and the text box's inside
   (everything else, frame, cost shield, quest points, sphere medallion, VICTORY box, comes from
   the card's own scan): the parchment of all 10 with their text left out and their colour evened,
   then tinted per sphere with the colour of that sphere's two scans, measured around their text
   at a fine scale where it can and a coarse one where text covers both (keeps the faint watermark)
3. build: title, flavour on top, rules text below it (narrower beside the VICTORY box), footer
Run: side_quests.py OUT DATA [--templates]
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REDO = "--templates" in sys.argv
sys.argv = [a for a in sys.argv if a != "--templates"]  # build_cards reads sys.argv when imported
import build_cards as bc  # noqa: E402
import titletype  # noqa: E402
from cards import CARDS  # noqa: E402

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
WORK = OUT / "side_quests"
ALIGNED = WORK / "aligned"
REF = "10058"  # Delay the Enemy

# geometry, card upright (1889 x 1384)
BANNER_IN = (415, 95, 1780, 228)  # searched: the light inside of the banner in it      # inside of the title banner: the title is removed here
BOX_IN = (118, 830, 1768, 1245)        # inside of the text box
VICTORY = (1505, 1170, 1768, 1250)     # the VICTORY 1 box (from the scan)
MEDALLION = (1590, 790, 1790, 842)     # the medallion's foot over the box (from the scan)
TITLE_CX, TITLE_BASE, TITLE_CAP, TITLE_MAX_W = 1096, 188, 52, 1250
TEXT_X0, TEXT_X1, TEXT_TOP, TEXT_BOTTOM = 160, 1735, 814, 1232  # flavour starts half a line lower
VICTORY_LEFT, VICTORY_TOP = 1490, 1168  # lines reaching below VICTORY_TOP stop left of the box
SIZE_MAX, SIZE_MIN = 54, 26
FOOTER = dict(FOOTER_TOP=1262, FOOTER_BASELINE=1294, FOOTER_SIZE=25, FOOTER_LEFT=245, FOOTER_RIGHT=1700,
              CARD_EDGE=(60, 40, 1820, 1340))

FIXES = {  # RingsDB typos and missing parts, checked against the scans
    "09014": [("flavor", "The Tower Towers", "The Two Towers")],
    "17087": [("flavor", "-Theoden", "-Th\u00e9oden")],
    "10058": [("text", "Battle.\nLimit 1 per deck.\n",
               "Limit 1 per deck.\nBattle. <i>(Characters use their [attack] instead of [willpower] when questing here.)</i>\n")],
}
FLAVOR = {  # flavour RingsDB lacks
    "10058": '"We must do something to delay the enemy first." -Aragorn, The Fellowship of the Ring',
}


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def write(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(p))


def upright(img):
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


SCANS = [m for m in bc.MANIFEST if m["type"] == "player-side-quest"]


def stem(m):
    return f"{m['code']} - " + re.sub(r'[<>:"/\\|?*]', "_", m["name"])


def align():
    sift = cv2.SIFT_create(nfeatures=8000)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def feat(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        return sift.detectAndCompute(cv2.createCLAHE(2.0, (8, 8)).apply(g), None)

    ref = upright(read(next(m["path"] for m in SCANS if m["code"] == REF))[..., :3])
    rk, rd = feat(ref)
    for m in SCANS:
        out = ALIGNED / (stem(m) + ".png")
        if out.exists():
            continue
        im = upright(read(m["path"])[..., :3])
        k, d = feat(im)
        good = [a for a, b in bf.knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
        s = np.float32([k[a.queryIdx].pt for a in good]) * 2
        t = np.float32([rk[a.trainIdx].pt for a in good]) * 2
        A, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=4,
                                            maxIters=20000, confidence=.999)
        write(out, cv2.warpAffine(im, A, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_REPLICATE))
        print(f"aligned {out.stem:35} inliers {int(inl.sum()):5} dx {A[0, 2]:6.1f} dy {A[1, 2]:6.1f}")


def ink_mask(img):
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(g, 41).astype(np.float32)
    ink = g.astype(np.float32) < bg - 16
    return cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0


def zone(shape, *rects):
    z = np.zeros(shape, bool)
    for x0, y0, x1, y1 in rects:
        z[y0:y1, x0:x1] = True
    return z


def smooth_mean(values, weight, sigma):
    """Normalised convolution: the mean of values where weight is 1, spread over sigma px."""
    w = cv2.GaussianBlur(weight.astype(np.float32), (0, 0), sigma)
    v = cv2.GaussianBlur(values * weight[..., None], (0, 0), sigma)
    return v / np.maximum(w, 1e-6)[..., None], w


def make_templates():
    names = sorted(ALIGNED.glob("*.png"))
    spheres = [CARDS[n.name.split(" - ")[0]]["sphere_code"] for n in names]
    lab = np.stack([cv2.cvtColor(read(n)[..., :3], cv2.COLOR_BGR2LAB) for n in names]).astype(np.float32)
    H, W = lab.shape[1:3]
    # the banner's inside: its light part (the median, letters closed over), not the frame round it
    # (the gold frame is light too, but strongly coloured: parchment is light and nearly grey)
    med = np.median(lab, axis=0)
    chroma = np.hypot(med[..., 1] - 128, med[..., 2] - 128)
    light = ((med[..., 0] > 165) & (chroma < 16) & zone((H, W), BANNER_IN)).astype(np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(light)
    light = (lab_ == 1 + np.argmax(st[1:, 4])).astype(np.uint8) if n > 1 else light  # the banner's inside
    cnt, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    light = cv2.drawContours(np.zeros_like(light), cnt, -1, 1, -1)  # letters and gaps filled
    light = cv2.erode(light, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0  # the shade along the frame stays the scan's
    banner = np.zeros((H, W), bool)
    x0, y0, x1, y1 = BANNER_IN
    banner[y0:y1, x0:x1] = light[y0:y1, x0:x1]
    inside = zone((H, W), BOX_IN) | banner
    inks = np.stack([ink_mask(cv2.cvtColor(l.astype(np.uint8), cv2.COLOR_LAB2BGR)) for l in lab])
    free = ~inks & inside

    # neutral parchment: each scan's tint (its smooth colour) taken off, then the median without ink
    flat = np.empty_like(lab)
    for i in range(len(lab)):
        m, _ = smooth_mean(lab[i], free[i], 40)
        flat[i] = lab[i] - m
    s = flat.copy()
    s[~free] = np.nan
    texture = np.nan_to_num(np.nanmedian(s, axis=0))  # the parchment's grain, around 0

    for sp in sorted(set(spheres)):
        idx = [i for i, x in enumerate(spheres) if x == sp]
        # the sphere's colour around the text: fine where the scans have parchment, coarse elsewhere
        vals = np.zeros((H, W, 3), np.float32)
        wsum = np.zeros((H, W), np.float32)
        for i in idx:
            vals += lab[i] * free[i][..., None]
            wsum += free[i]
        mean = vals / np.maximum(wsum, 1)[..., None]
        have = wsum > 0
        tint = np.zeros((H, W, 3), np.float32)
        done = np.zeros((H, W), np.float32)
        for sigma in (4, 12, 40, 120):
            m, w = smooth_mean(mean, have, sigma)
            t = np.clip(w / 0.25, 0, 1) * (1 - done)
            tint += m * t[..., None]
            done += t
        colour = tint + texture
        bgr = cv2.cvtColor(np.clip(colour, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        a = inside.astype(np.float32)
        a[zone((H, W), VICTORY, MEDALLION)] = 0
        a = cv2.GaussianBlur(a, (0, 0), 1.5)
        write(WORK / f"psq_{sp}.png", np.dstack([bgr, (a * 255).astype(np.uint8)]))
        print("template", sp, "from", len(idx), "scans")


def build(card, scan):
    tpl = read(WORK / f"psq_{card['sphere_code']}.png")
    a = tpl[..., 3:].astype(np.float32) / 255
    img = tpl[..., :3].astype(np.float32) * a + scan.astype(np.float32) * (1 - a)

    mask = np.zeros(img.shape[:2], np.float32)
    title, base = titletype.render(card["name"], TITLE_CAP, bc.FONT_DIR)
    if title.shape[1] > TITLE_MAX_W:
        title = cv2.resize(title, (TITLE_MAX_W, title.shape[0]), interpolation=cv2.INTER_AREA)
    ty, tx = TITLE_BASE - base, int(round(TITLE_CX - title.shape[1] / 2))
    h, w = title.shape
    mask[ty:ty + h, tx:tx + w] = np.maximum(mask[ty:ty + h, tx:tx + w], title)

    wrap = bc.wrap

    def wrap_beside_victory(toks, size, left_at, right, y0, leading):
        return wrap(toks, size, left_at,
                    lambda y: min(right, VICTORY_LEFT) if y + size > VICTORY_TOP else right, y0, leading)

    bc.wrap = wrap_beside_victory
    try:
        for size in range(SIZE_MAX, SIZE_MIN - 1, -1):
            # flavour first (quest cards print it on top), then the rules text
            bc.TEXT_BOX["psq"] = (TEXT_X0, TEXT_X1, TEXT_TOP, TEXT_BOTTOM)
            # (side quests print the flavour as large as the rules: layout_text sets it at 0.82)
            fl, y = bc.layout_text(dict(card, traits=None, text="", victory=None), "psq", round(size / 0.82)) \
                if (card.get("flavor") or "").strip() else ([], TEXT_TOP - size * 0.4)
            bc.TEXT_BOX["psq"] = (TEXT_X0, TEXT_X1, int(y + size * 0.15), TEXT_BOTTOM)
            tx_, end = bc.layout_text(dict(card, traits=None, flavor="", victory=None), "psq", size)
            if end <= TEXT_BOTTOM:
                break
    finally:
        bc.wrap = wrap
    pm = Image.fromarray((mask * 255).astype(np.uint8))
    for lines, sz in fl + tx_:
        bc.draw_tokens(pm, lines, sz)
    ink = np.array(pm, np.float32)[..., None] / 255
    img = img * (1 - ink) + np.array(bc.INK[::-1], np.float32) * ink

    saved = {k: getattr(bc, k) for k in FOOTER}
    for k, v in FOOTER.items():
        setattr(bc, k, v)
    try:
        bc.footer(img, card)
    finally:
        for k, v in saved.items():
            setattr(bc, k, v)
    return cv2.rotate(img.clip(0, 255).astype(np.uint8), cv2.ROTATE_90_CLOCKWISE), size


def main():
    align()
    if REDO or not list(WORK.glob("psq_*.png")):
        make_templates()
    for m in SCANS:
        card = dict(CARDS[m["code"]])
        if not (card.get("flavor") or "").strip() and card["code"] in FLAVOR:
            card["flavor"] = FLAVOR[card["code"]]
        for field, bad, good in FIXES.get(card["code"], []) + bc.FIXES.get(card["code"], []):
            assert bad in card[field], f"{card['code']}: fix no longer matches: {bad}"
            card[field] = card[field].replace(bad, good)
        scan = read(ALIGNED / (stem(m) + ".png"))[..., :3]
        img, size = build(card, scan)
        rel = Path(m["path"]).relative_to(bc.ROOT).with_suffix("")
        for sub, opts in bc.FORMATS.items():
            out = bc.card_path(rel, sub)
            out.parent.mkdir(parents=True, exist_ok=True)
            bc.save(out, img, **opts)
        print(f"{stem(m):35} text {size}px", flush=True)


if __name__ == "__main__":
    main()
