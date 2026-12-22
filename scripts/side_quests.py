"""Player side quests: landscape cards, scanned turned a quarter (1384 x 1889, title reading down).
Only 10 scans, 2 per sphere, so this script does their whole chain by itself, on the card turned
upright (1889 x 1384), and turns the result back:

1. align every scan to Delay the Enemy (out/side_quests/aligned/)
2. templates out/side_quests/psq_<sphere>.png: the whole frame (title banner, cost shield, the
   text box's border and ornaments, quest points circle, VICTORY box; the hand marks of
   data/frame_marks/psq.png) from the median of all 10 scans, the sphere medallion and its gems from
   the sphere's own two (neutral has none: art there). The parchment: all 10 with their text left
   out and their colour evened, tinted per sphere with the colour of that sphere's two scans,
   measured around their text at a fine scale where it can and a coarse one where text covers
   both (keeps the faint watermark). The art is the card's own scan.
   Numbers: psq_cost_<v>.png and psq_quest_<v>.png, per value the mean of the scans printing it.
3. build: the averaged cost and quest points, title, flavour on top, rules text below it
   (narrower beside the VICTORY box), footer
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
from cards import CARDS, prepared  # noqa: E402

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
WORK = OUT / "side_quests"
ALIGNED = WORK / "aligned"
REF = "10058"  # Delay the Enemy

# geometry, card upright (1889 x 1384)
BANNER_IN = (415, 95, 1780, 228)  # searched: the light inside of the banner in it      # inside of the title banner: the title is removed here
BOX_IN = (118, 830, 1768, 1245)        # inside of the text box
VICTORY = (1505, 1170, 1768, 1250)     # the VICTORY 1 box (from the scan)
MEDALLION = (1590, 790, 1790, 842)     # the medallion's foot over the box (from the scan)
COST_DIGIT = (232, 202, 52, 72)       # centre and radii of the cost number in the shield
QUEST_DIGIT = (235, 722, 46, 50)       # centre and radii of the quest points in their circle
SPHERE_DISC = (1675, 700, 90)          # the sphere medallion top right of the box: the sphere's own scans
QUEST_DISC = (233, 743, 92)            # the quest points circle left above the box
BOX_OUT = (98, 812, 1788, 1264)        # the text box with its border
SPHERE_PART = (1540, 600, 1810, 860)   # the medallion and the gems on its foot: from the sphere's own scans
FRAME_BAND = (60, 600, 1830, 1262)     # where the text box's frame and its ornaments are looked for
FRAME_DEV = 16                         # luminance spread (median abs. deviation, blurred) below which the scans agree: frame
MEDALLION_TIP = (1590, 836, 1790, 880)  # the foot's point, below MEDALLION
EDGE_SHADE = 18                        # px along the parchment's edge taken from the scans (their shade)
RIM = 90                               # the band along the box's inside edge where printed ornaments are kept
SHIELD = (100, 40, 420, 380)           # the sphere shield top left: from the sphere's own scans (hand marks)
TITLE_CX, TITLE_BASE, TITLE_CAP, TITLE_MAX_W = 1096, 188, 52, 1250
TEXT_X0, TEXT_X1, TEXT_TOP, TEXT_BOTTOM = 160, 1735, 814, 1232  # flavour starts half a line lower
VICTORY_LEFT, VICTORY_TOP = 1490, 1168  # lines reaching below VICTORY_TOP stop left of the box
SIZE_MAX, SIZE_MIN = 54, 26
FOOTER = dict(FOOTER_TOP=1262, FOOTER_BASELINE=1294, FOOTER_SIZE=25, FOOTER_LEFT=245, FOOTER_RIGHT=1700, FOOTER_NUMBER_X=None,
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

    # the frame round the text box (its border, corner ornaments, the quest points circle, the
    # VICTORY box, the medallion's foot): where all scans agree, inside FRAME_BAND, holes filled;
    # plus the two discs (the sphere medallion differs per sphere, so the scans disagree there)
    dev = cv2.GaussianBlur(np.median(np.abs(lab[..., 0] - med[..., 0]), axis=0), (0, 0), 4)
    x0, y0, x1, y1 = FRAME_BAND
    fr = ((dev < FRAME_DEV) & zone((H, W), FRAME_BAND)).astype(np.uint8)
    fr = cv2.morphologyEx(fr, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(fr)
    fr = (lab_ == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    fr = cv2.morphologyEx(fr, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cv2.circle(fr, QUEST_DISC[:2], QUEST_DISC[2], 1, -1)
    fr[zone((H, W), VICTORY, MEDALLION, BOX_OUT)] = 1
    n, lab_, st, _ = cv2.connectedComponentsWithStats((1 - fr).astype(np.uint8), connectivity=4)
    for i in range(1, n):  # holes inside the frame
        bx, by, bw, bh, _ = st[i]
        if bx > 0 and by > 0 and bx + bw < W and by + bh < H:
            fr[lab_ == i] = 1
    frame = fr > 0
    disc = np.zeros((H, W), np.uint8)
    cv2.circle(disc, SPHERE_DISC[:2], SPHERE_DISC[2], 1, -1)
    disc = disc > 0
    sphere_part = zone((H, W), SPHERE_PART)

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
        own_med = np.median(lab[idx], axis=0)
        # outside the parchment the scans' median (the sphere's own in the medallion and its gems);
        # also just outside the frame, where its soft edge shows
        fo = ~inside
        colour[fo] = np.where(sphere_part[fo][..., None], own_med[fo], med[fo])
        strip = zone((H, W), BOX_OUT) & ~inside  # between the parchment and the frame: the sphere's tint,
        cm = np.hypot(med[..., 1] - 128, med[..., 2] - 128)  # but the frame's gold from all scans
        gold = (med[..., 0] < 150) | (cm > 22)
        colour[strip] = np.where(gold[strip][..., None], med[strip], own_med[strip])
        # in the parchment: what the scans print over it (VICTORY box, the medallion's foot, the
        # corner ornament) from their median, the parchment's tint between
        z = zone((H, W), VICTORY, MEDALLION, (1700, 1160, 1800, 1264))
        ref = own_med  # the sphere's own scans: their parchment has the sphere's tint
        printed = (np.linalg.norm(ref - colour, axis=2) > 14) & z
        # and along the box's inside edge whatever every scan prints there (the vines and leaves
        # reaching over the border): the scans agree there, the text does not
        x0, y0, x1, y1 = BOX_IN
        rim = zone((H, W), BOX_IN) & ~zone((H, W), (x0 + RIM, y0 + RIM, x1 - RIM, y1 - RIM))
        printed = cv2.dilate(printed.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
        printed = (cv2.GaussianBlur(printed, (0, 0), 2) * z)[..., None]
        colour = printed * ref + (1 - printed) * colour
        chroma_m = np.hypot(med[..., 1] - 128, med[..., 2] - 128)
        dark_gold = (med[..., 0] < 150) | (chroma_m > 22)
        x0, y0, x1, y1 = BOX_IN
        hug = zone((H, W), BOX_IN) & ~zone((H, W), (x0 + 22, y0 + 22, x1 - 22, y1 - 22))  # no text this close to the frame
        vine = ((rim & (dev < FRAME_DEV)) | zone((H, W), MEDALLION_TIP) | hug) & dark_gold  # dark or gold, the same on every scan
        vine = cv2.dilate(vine.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        vine = (cv2.GaussianBlur(vine, (0, 0), 1.5) * rim)[..., None]
        colour = vine * med + (1 - vine) * colour  # all scans' median: no text, no sphere tint
        # the parchment's edge: into the shade the scans have along the frame, no square corners
        x0, y0, x1, y1 = BOX_IN
        d = np.full((H, W), 1e9, np.float32)
        yy, xx = np.mgrid[0:H, 0:W]
        d = np.minimum.reduce([xx - x0, x1 - 1 - xx, yy - y0, y1 - 1 - yy]).astype(np.float32)
        ew = np.clip(1 - d / EDGE_SHADE, 0, 1) * zone((H, W), BOX_IN) * (own_med[..., 0] > 120) * (1 - vine[..., 0])
        ew = ew[..., None]
        colour = ew * own_med + (1 - ew) * colour
        fr_sp = frame | (disc if sp != "neutral" else False)  # neutral side quests have no medallion
        a = (inside | fr_sp).astype(np.float32)
        a = cv2.GaussianBlur(a, (0, 0), 1.5)
        # hand marks (template_check "psq <sphere>.jpg", read as data/frame_marks/psq.png for every
        # sphere, psq_<sphere>.png for one): red is solid template, outside the parchment taken from
        # the scans: the median of all of them (the banner's frame), the sphere's own in the shield
        for name, value in ((f"psq.png", 1), (f"psq_{sp}.png", 1), ("psq_art.png", 0), (f"psq_{sp}_art.png", 0)):
            mp = bc.DATA / "frame_marks" / name
            if not mp.exists():
                continue
            mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
            if value:
                own = mk & ~inside
                src = np.where(zone((H, W), SHIELD, SPHERE_PART)[..., None], own_med, med)  # sphere parts: its own scans
                colour[own] = src[own]
                a[mk] = 1
            else:
                a[mk] = 0
        bgr = cv2.cvtColor(np.clip(colour, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        write(WORK / f"psq_{sp}.png", np.dstack([bgr, (a * 255).astype(np.uint8)]))
        print("template", sp, "from", len(idx), "scans")

    # the numbers, as the other cards' averaged digits: per value the mean of the scans printing it
    # (cost in the shield, quest points in their circle), placed by build()
    bgr_all = np.stack([read(n)[..., :3] for n in names]).astype(np.float32)
    for kind, field, (cx, cy, rx, ry) in (("cost", "cost", COST_DIGIT), ("quest", "quest", QUEST_DIGIT)):
        vals = [str(CARDS[n.name.split(" - ")[0]].get(field)) for n in names]
        for v in sorted(set(vals)):
            k = [i for i, x in enumerate(vals) if x == v]
            m = np.zeros((H, W), np.float32)
            cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
            m = cv2.GaussianBlur(m, (0, 0), 3)
            y0_, y1_, x0_, x1_ = cy - ry - 12, cy + ry + 12, cx - rx - 12, cx + rx + 12
            patch = np.dstack([bgr_all[k].mean(axis=0)[y0_:y1_, x0_:x1_], m[y0_:y1_, x0_:x1_] * 255])
            write(WORK / f"psq_{kind}_{v}.png", patch.clip(0, 255).astype(np.uint8))
            print(f"{kind} {v}: from {len(k)} scans")


def build(card, scan):
    tpl = read(WORK / f"psq_{card['sphere_code']}.png")
    a = tpl[..., 3:].astype(np.float32) / 255
    img = tpl[..., :3].astype(np.float32) * a + scan.astype(np.float32) * (1 - a)
    for kind, (cx, cy, rx, ry) in (("cost", COST_DIGIT), ("quest", QUEST_DIGIT)):  # the averaged numbers
        p = WORK / f"psq_{kind}_{card.get(kind)}.png"
        if p.exists():
            d = read(p).astype(np.float32)
            y0_, x0_ = cy - ry - 12, cx - rx - 12
            h_, w_ = d.shape[:2]
            da = d[..., 3:] / 255
            img[y0_:y0_ + h_, x0_:x0_ + w_] = img[y0_:y0_ + h_, x0_:x0_ + w_] * (1 - da) + d[..., :3] * da
        else:
            print(f"  {card['code']}: no averaged {kind} {card.get(kind)!r}")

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
        import final_masks; final_masks.apply()  # the hand-finished masks are the alpha, as they are
    for m in SCANS:
        extra = {"flavor": FLAVOR[m["code"]]} if m["code"] in FLAVOR and not (CARDS[m["code"]].get("flavor") or "").strip() else {}
        card = prepared(m["code"], FIXES.get(m["code"], []) + bc.FIXES.get(m["code"], []), extra)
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
