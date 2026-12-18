"""The three saga treasures in other frames (cards.NOT_BOON):

- burdens, Poisoned Counsels and The Searching Eye: the encounter "BURDEN" treachery frame. The
  sagas' encounter burdens (Encounter folders of the collection) have the same frame, so the
  template is the median of those 12 plus these 2 (text, title left out), as for contracts.
- Brace of Coneys: a boon event, the only scan of its frame. Its own scan is the template: the
  text box's inside comes from the boon attachments' template (the same box), tinted to this
  card's parchment, and the title is painted out of its bar.
The encounter set icon, the cost and the VICTORY box come from each card's own scan.
Run: treasures_other.py OUT DATA [--templates]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import contracts as ct  # the template helpers (and build_cards as ct.bc)
from cards import CARDS

bc = ct.bc
OUT = Path(sys.argv[1])
WORK = OUT / "treasures"
ALIGNED = WORK / "aligned"
REF = "143021"  # Poisoned Counsels
MIN_INLIERS = 200  # encounter scans that share the burden frame (found by find_burdens)

# burden geometry
B_TEXT_ZONE = (200, 1240, 1392, 1905)   # parchment: text removed
B_TITLE_ZONE = (180, 370, 292, 1075)    # title bar: title removed
B_CHAINS_BELOW = 1345                   # the chains hang over the box's top down to here
B_CORE = [(150, 90, 335, 1210), (95, 1150, 1475, 2005)]
B_OWN = (1305, 1114, 100)               # encounter set icon: x, y, r, from the card's scan
B_TEXT = (215, 1378, 1338, 1900)  # top: below the hanging chains
# Brace of Coneys
C_BOX_IN = (150, 1262, 1418, 1912)      # inside of the text box (from the boon template)
C_VICTORY = (1140, 1900, 1330, 1985)
C_TITLE_ZONE = (192, 330, 300, 1075)
C_TEXT = (215, 1378, 1300, 1895)
TRAITS = {"144014": "Gift."}  # on the scan, not in RingsDB
SIZE_MAX = 57  # these print their text smaller than the player cards
TITLE = {"burden": (255, 722, 46, 690), "boon": (257, 672, 46, 700)}  # baseline x, centre y, cap, max length


def ink_mask(img):
    """As contracts', but stricter: the burden parchment is blotchy and its ink lighter (reddish)."""
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(g, 51).astype(np.float32)
    ink = g.astype(np.float32) < bg - 10
    return cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0


def find_burdens():
    """The saga encounter cards whose frame matches Poisoned Counsels' (out/treasures/matches.json)."""
    import os
    sift = cv2.SIFT_create(nfeatures=3000)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def feat(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        return sift.detectAndCompute(cv2.createCLAHE(2.0, (8, 8)).apply(g), None)

    rk, rd = feat(ct.read(next(e["path"] for e in bc.MANIFEST if e["code"] == REF))[..., :3])
    found = []
    for top in ("19 - The Hobbit Saga", "20 - The Lord of the Rings Saga"):
        for d, _, fs in os.walk(bc.ROOT / top):
            if "Encounter" not in Path(d).parts:
                continue
            for f in fs:
                if not f.endswith(".jpg"):
                    continue
                im = ct.read(Path(d) / f)
                if im is None or im.shape[0] < im.shape[1]:
                    continue
                k, des = feat(im[..., :3])
                if des is None:
                    continue
                good = [a for a, b in bf.knnMatch(des, rd, k=2) if a.distance < .75 * b.distance]
                if len(good) < 8:
                    continue
                A, inl = cv2.estimateAffinePartial2D(np.float32([k[a.queryIdx].pt for a in good]),
                                                     np.float32([rk[a.trainIdx].pt for a in good]),
                                                     method=cv2.RANSAC, ransacReprojThreshold=3)
                found.append((int(inl.sum()) if inl is not None else 0, str(Path(d) / f)))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "matches.json").write_text(json.dumps({"burden": sorted(found, reverse=True)}))


def burden_scans():
    if not (WORK / "matches.json").exists():
        find_burdens()
    m = json.loads((WORK / "matches.json").read_text())
    enc = [f for n, f in m["burden"] if n >= MIN_INLIERS]
    own = [e["path"] for e in bc.MANIFEST if e["code"] in ("143021", "144015")]
    return own, enc


def align_to(ref, paths, outdir):
    sift = cv2.SIFT_create(nfeatures=8000)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def feat(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        return sift.detectAndCompute(cv2.createCLAHE(2.0, (8, 8)).apply(g), None)

    rk, rd = feat(ref)
    out = []
    for p in paths:
        o = outdir / (Path(p).stem + ".png")
        out.append(o)
        if o.exists():
            continue
        im = ct.read(p)[..., :3]
        k, d = feat(im)
        good = [a for a, b in bf.knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
        s = np.float32([k[a.queryIdx].pt for a in good]) * 2
        t = np.float32([rk[a.trainIdx].pt for a in good]) * 2
        A, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=4,
                                            maxIters=20000, confidence=.999)
        ct.write(o, cv2.warpAffine(im, A, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LANCZOS4,
                                   borderMode=cv2.BORDER_REPLICATE))
        print(f"aligned {o.stem:40} inliers {int(inl.sum()):5}")
    return out


def burden_template():
    own, enc = burden_scans()
    ref = ct.read(next(p for p in own if "Poisoned" in p))[..., :3]
    files = align_to(ref, own + enc, ALIGNED / "burden")
    stack = np.stack([ct.read(f)[..., :3] for f in files]).astype(np.float32)
    H, W = stack.shape[1:3]
    stack = ct.even_light(stack, B_TEXT_ZONE)
    inks = np.stack([ink_mask(s) for s in stack])
    plain = np.median(stack, 0)
    zone = ct.zone((H, W), B_TEXT_ZONE, B_TITLE_ZONE)
    # without the ink; of what is left the lighter part (faint letter edges the mask missed are darker)
    s_ = stack.copy()
    s_[inks] = np.nan
    lum = np.nanmean(s_, axis=3)
    rank = np.nanpercentile(lum, 65, axis=0)
    s_[lum < rank[None] - 6] = np.nan
    clean = np.nanmedian(s_, axis=0)
    clean[(~np.isnan(s_[..., 0])).sum(0) < 3] = np.nan  # one or two scans left: too few to trust
    # dark on (nearly) every scan is frame, not text: the chains hanging over the box
    frame = inks.all(0)  # (the encounter burdens' "When Revealed" is on most, not all)
    frame[B_CHAINS_BELOW:] = False  # lower down, dark on every scan is text on every scan (a hole)
    hole = np.isnan(clean[..., 0]) & zone & ~frame
    have = ~np.isnan(clean[..., 0])
    for sigma in (6, 15, 40, 120):  # holes (text on every scan there): the parchment around them, smoothly
        w = cv2.GaussianBlur(have.astype(np.float32), (0, 0), sigma)
        v = cv2.GaussianBlur(np.where(have[..., None], np.nan_to_num(clean), 0), (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
        take = hole & (w > (0.2 if sigma < 120 else 1e-4))
        clean[take] = v[take]
        hole &= ~take
        have |= take
    base = np.where((zone & ~frame)[..., None], np.nan_to_num(clean), plain)

    dev = np.median(np.abs(stack - plain).mean(3), 0)
    core = ct.zone((H, W), *B_CORE)
    near = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) > 0
    agree = np.clip((16 - cv2.GaussianBlur(dev, (0, 0), 2)) / 8, 0, 1) * near
    n, lab = cv2.connectedComponents(((agree > 0.5) | core).astype(np.uint8))
    keep = np.isin(lab, np.unique(lab[core]))
    alpha = np.maximum(core.astype(np.float32), agree * keep)
    alpha[core] = 1
    x, y, r = B_OWN
    cv2.circle(alpha, (x, y), r, 0, -1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    ct.write(WORK / "burden.png", np.dstack([np.clip(base, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)]))
    print("template burden from", len(files), "scans")


def brace_template():
    scan_path = next(e["path"] for e in bc.MANIFEST if e["code"] == "144014")
    scan = ct.read(scan_path)[..., :3].astype(np.float32)
    boon = ct.read(OUT / "templates" / "treasure_boon.png")
    # register the boon attachments' text box onto this card's (same box, a few px apart)
    sift = cv2.SIFT_create(nfeatures=6000)
    band = np.zeros(scan.shape[:2], np.uint8)
    band[1150:2010] = 255
    g = lambda im: cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g(boon[..., :3]), band)
    k2, d2 = sift.detectAndCompute(g(scan), band)
    good = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2) if a.distance < .75 * b.distance]
    A, inl = cv2.estimateAffinePartial2D(np.float32([k1[a.queryIdx].pt for a in good]),
                                         np.float32([k2[a.trainIdx].pt for a in good]), method=cv2.RANSAC,
                                         ransacReprojThreshold=3)
    print(f"boon box onto Brace of Coneys: {int(inl.sum())} inliers, dx {A[0, 2]:.1f} dy {A[1, 2]:.1f}")
    box = cv2.warpAffine(boon[..., :3], A, (scan.shape[1], scan.shape[0]), flags=cv2.INTER_LANCZOS4).astype(np.float32)
    H, W = scan.shape[:2]
    inside = ct.zone((H, W), C_BOX_IN)
    inside[C_VICTORY[1]:C_VICTORY[3], C_VICTORY[0]:C_VICTORY[2]] = False
    # tint: the boon box's colour swapped for this card's, both measured smooth (this card around its text)
    lab_s = cv2.cvtColor(scan.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b = cv2.cvtColor(box.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    free = inside & ~ct.ink_mask(scan)
    ms = np.zeros_like(lab_s)
    for i in range(3):
        w = cv2.GaussianBlur(free.astype(np.float32), (0, 0), 60)
        ms[..., i] = cv2.GaussianBlur(lab_s[..., i] * free, (0, 0), 60) / np.maximum(w, 1e-6)
    mb = np.stack([cv2.GaussianBlur(lab_b[..., i], (0, 0), 60) for i in range(3)], -1)
    parch = cv2.cvtColor(np.clip(lab_b - mb + ms, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    a = cv2.GaussianBlur(cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2)[..., None]
    out = parch * a + scan * (1 - a)
    # the title painted out of its bar
    x0, y0, x1, y1 = C_TITLE_ZONE
    t = ct.zone((H, W), C_TITLE_ZONE) & ct.ink_mask(scan)
    out = ct.fill(out, t)
    ct.write(WORK / "brace.png", np.dstack([np.clip(out, 0, 255).astype(np.uint8), np.full((H, W), 255, np.uint8)]))
    print("template Brace of Coneys from its own scan")


def build(card, kind, scan):
    tpl = ct.read(WORK / ("burden.png" if kind == "burden" else "brace.png"))
    a = tpl[..., 3].astype(np.float32) / 255
    if kind == "burden":
        a = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bc.ART_OVERLAP + 1,) * 2))
        a = cv2.GaussianBlur(a, (0, 0), bc.ART_FADE)
    a = a[..., None]
    img = tpl[..., :3].astype(np.float32) * a + scan.astype(np.float32) * (1 - a)

    mask = np.zeros(img.shape[:2], np.float32)
    bx, cy, cap, maxw = TITLE["burden" if kind == "burden" else "boon"]
    title, base = ct.titletype.render(card["name"], cap, bc.FONT_DIR)
    if title.shape[1] > maxw:
        title = cv2.resize(title, (maxw, title.shape[0]), interpolation=cv2.INTER_AREA)
    rot = cv2.rotate(title, cv2.ROTATE_90_COUNTERCLOCKWISE)  # reads upwards; the baseline row becomes column `base`
    X0, Y0 = bx - base, int(round(cy - rot.shape[0] / 2))
    h, w = rot.shape
    mask[Y0:Y0 + h, X0:X0 + w] = np.maximum(mask[Y0:Y0 + h, X0:X0 + w], rot)

    box = B_TEXT if kind == "burden" else C_TEXT
    bc.TEXT_BOX["treasure-other"] = box
    c = dict(card, victory=None)  # Brace prints its victory in the box at the bottom (from the scan)
    if card["code"] in TRAITS and not card.get("traits"):
        c["traits"] = TRAITS[card["code"]]
    for size in range(SIZE_MAX, bc.SIZE_MIN - 1, -1):
        blocks, end = bc.layout_text(c, "treasure-other", size)
        if end <= box[3]:
            break
    pm = Image.fromarray((mask * 255).astype(np.uint8))
    for lines, sz in blocks:
        bc.draw_tokens(pm, lines, sz)
    ink = np.array(pm, np.float32)[..., None] / 255
    img = img * (1 - ink) + np.array(bc.INK[::-1], np.float32) * ink
    img = bc.rebleed(img)
    bc.footer(img, card)
    return img.clip(0, 255).astype(np.uint8), size


def main():
    if ct.REDO or not (WORK / "burden.png").exists():
        burden_template()
    if ct.REDO or not (WORK / "brace.png").exists():
        brace_template()
    for e in bc.MANIFEST:
        if e["code"] not in ("143021", "144015", "144014"):
            continue
        card = dict(CARDS[e["code"]])
        for field, bad, good in bc.FIXES.get(card["code"], []):
            card[field] = card[field].replace(bad, good)
        if e["code"] == "144014":
            kind, scan = "boon", ct.read(e["path"])[..., :3]
        else:
            kind, scan = "burden", ct.read(ALIGNED / "burden" / (Path(e["path"]).stem + ".png"))[..., :3]
        img, size = build(card, kind, scan)
        rel = Path(e["path"]).relative_to(bc.ROOT).with_suffix("")
        for sub, opts in bc.FORMATS.items():
            out = bc.card_path(rel, sub)
            out.parent.mkdir(parents=True, exist_ok=True)
            bc.save(out, img, **opts)
        print(f"{e['code']} - {card['name']:30} text {size}px", flush=True)


if __name__ == "__main__":
    main()
