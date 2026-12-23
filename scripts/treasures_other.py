"""The three saga treasures in other frames (cards.NOT_BOON):

- burdens, Poisoned Counsels and The Searching Eye: the encounter "BURDEN" treachery frame. The
  sagas' encounter burdens (Encounter folders of the collection) have the same frame, so the
  template is the median of those 12 plus these 2 (text, title left out), as for contracts.
- Brace of Coneys: a boon event, the only scan of its frame. Its own scan is the template: the
  text box's inside comes from the boon attachments' template (the same box), tinted to this
  card's parchment, and the title is painted out of its bar.
The cost and the VICTORY box come from each card's own scan; the burdens' set icon is drawn (BURDEN_ICON).
Run: treasures_other.py OUT DATA [--templates]
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import contracts as ct  # the template helpers (and build_cards as ct.bc)
import mark_fade
from cards import CARDS, prepared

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
B_CHAINS_LOWEST = 1350                  # (their lowest loops, hanging on them, to here)
B_CHAINS_LOWEST_R = 1400                # the right-hand chain, right of B_CHAINS_SPLIT, hangs lower
B_CHAINS_SPLIT = 900
B_BANNER_TOP = 1930                     # the cleaned parchment reaches the TREACHERY banner's line
B_CORE = [(150, 90, 335, 1210), (95, 1150, 1475, 2005)]
# the player burdens' set icons (matched against their scans' discs: 0.84, 0.88)
BURDEN_ICON = {"143021": "Helm_s_Deep", "144015": "The_Passage_of_the_Marshes"}
B_BURDEN_BANNER = (470, 1126, 1122, 1180)  # x0 y0 x1 y1: the BURDEN banner from just above its top line
B_DISC = (1311, 1095, 75)               # encounter set icon's disc: x, y, inner r of the red ring (template; icon drawn)
B_TEXT = (215, 1378, 1338, 1900)  # top: below the hanging chains
B_CHAIN_R = (1200, 1405)  # the right-hand chain: lines starting above y stop at x
# the BURDEN banner's plate, from one sharp scan: the word sits ~20 px further right on the three
# treasures than on the encounter burdens, so the median doubles its letters
B_BANNER = (600, 1138, 1000, 1218)
B_BANNER_FROM = "084 - Overcome by Terror"
# Brace of Coneys
C_BOX_IN = (150, 1262, 1418, 1912)      # inside of the text box (from the boon template)
C_VICTORY = (1140, 1900, 1330, 1985)
C_TITLE_ZONE = (192, 330, 300, 1010)  # stops above the circle at the column foot
C_TEXT = (242, 1318, 1300, 1860)  # bottom: above the EVENT banner's top (y ~1880)
BRACE_EDGE = 45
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


def clean_title_bar(img, zone):
    """The title bar's grey ghost letters (titles at the same place on every scan): darker than the
    bar's tone along its length, on the light bar only; filled by LaMa, twice (the first fill leaves
    specks), and only the filled pixels taken over."""
    import lama
    x0, y0, x1, y1 = zone
    out = img.copy()
    for thr, grow in ((7, 7), (4, 9)):
        patch = np.ascontiguousarray(out[y0:y1, x0:x1])
        g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        along = cv2.blur(g, (1, 151))                       # the bar's tone, letters averaged away
        ghost = (g < along - thr) & (along > 150)
        ghost = cv2.morphologyEx(ghost.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        ghost = cv2.dilate(ghost, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
        filled = lama.fill(patch, ghost * 255).astype(np.float32)
        w = cv2.GaussianBlur(ghost.astype(np.float32), (0, 0), 1.5)
        ramp = np.clip(np.minimum(np.arange(w.shape[0]), np.arange(w.shape[0])[::-1]) / 40, 0, 1)
        w = (w * ramp[:, None])[..., None]  # no step at the zone's ends
        out[y0:y1, x0:x1] = (w * filled + (1 - w) * patch).clip(0, 255).astype(np.uint8)
        print(f"  title bar: {int(ghost.sum())} px of ghost letters filled")
    # small dark specks left (also right under the crest, where the passes above fade out)
    patch = np.ascontiguousarray(out[y0:y1, x0:x1])
    g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    along = cv2.blur(g, (1, 151))
    speck = ((g < cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32) - 10) & (along > 140)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(speck)
    speck = np.isin(lab, [i for i in range(1, n) if st[i, 4] < 400]).astype(np.uint8)
    speck = cv2.dilate(speck, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if speck.any():
        filled = lama.fill(patch, speck * 255).astype(np.float32)
        w = cv2.GaussianBlur(speck.astype(np.float32), (0, 0), 1.0)
        ramp = np.clip(np.minimum(np.arange(w.shape[0]), np.arange(w.shape[0])[::-1]) / 6, 0, 1)
        w = (w * ramp[:, None])[..., None]
        out[y0:y1, x0:x1] = (w * filled + (1 - w) * patch).clip(0, 255).astype(np.uint8)
        print(f"  title bar: {int(speck.sum())} px of specks filled")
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
    # (down to the TREACHERY banner's top line: the cleaned parchment, not the plain median with
    # some scans' shapes in it, reaches the banner)
    zone = ct.zone((H, W), B_TEXT_ZONE[:3] + (B_BANNER_TOP,), B_TITLE_ZONE)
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
    # lower down, dark on every scan is text on every scan (a hole), unless it hangs on the chains above
    # (their lowest loops reach below B_CHAINS_BELOW); at the bottom the banner's line
    upper = frame.copy()
    upper[B_CHAINS_BELOW:] = False
    n, lab = cv2.connectedComponents(frame.astype(np.uint8), connectivity=8)
    hung = np.isin(lab, np.unique(lab[upper])) & (lab > 0)
    low = np.zeros_like(frame)
    low[B_CHAINS_BELOW:B_TEXT_ZONE[3] - 20] = True
    frame[low & ~hung] = False
    # the loops end here; below, all-scan ink is text. Right of B_CHAINS_SPLIT the chain hangs lower
    # (to B_CHAINS_LOWEST_R) and no card's text starts there, so nothing is baked in
    frame[B_CHAINS_LOWEST:B_TEXT_ZONE[3] - 20, :B_CHAINS_SPLIT] = False
    frame[B_CHAINS_LOWEST_R:B_TEXT_ZONE[3] - 20, B_CHAINS_SPLIT:] = False
    hole = np.isnan(clean[..., 0]) & zone & ~frame
    have = ~np.isnan(clean[..., 0])
    for sigma in (6, 15, 40, 120):  # holes (text on every scan there): the parchment around them, smoothly
        w = cv2.GaussianBlur(have.astype(np.float32), (0, 0), sigma)
        v = cv2.GaussianBlur(np.where(have[..., None], np.nan_to_num(clean), 0), (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
        take = hole & (w > (0.2 if sigma < 120 else 1e-4))
        clean[take] = v[take]
        hole &= ~take
        have |= take
    # the cleaned parchment into the plain one over ~30 px (a hard switch showed the zone's straight
    # edges); the chains hanging over the box keep their own edge
    wz = cv2.GaussianBlur(cv2.erode(zone.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(np.float32), (0, 0), 10)
    wz = np.maximum(wz, zone & ~cv2.dilate(~zone.astype(bool) * np.uint8(1), np.ones((61, 61), np.uint8)).astype(bool))
    wz = (wz * (zone & ~frame))[..., None]  # (outside the zone there is no cleaned parchment)
    base = wz * np.nan_to_num(clean) + (1 - wz) * plain

    dev = np.median(np.abs(stack - plain).mean(3), 0)
    core = ct.zone((H, W), *B_CORE)
    near = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) > 0
    agree = np.clip((16 - cv2.GaussianBlur(dev, (0, 0), 2)) / 8, 0, 1) * near
    n, lab = cv2.connectedComponents(((agree > 0.5) | core).astype(np.uint8))
    keep = np.isin(lab, np.unique(lab[core]))
    alpha = np.maximum(core.astype(np.float32), agree * keep)
    alpha[core] = 1
    # hand marks (template_check "burden.jpg"): red = template, green = the card's art
    for name, value in (("burden.png", 1), ("burden_art.png", 0)):
        mp = ct.DATA / "frame_marks" / name
        if mp.exists():
            m = cv2.GaussianBlur(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (0, 0), 1.5).astype(np.float32) / 255
            alpha = np.maximum(alpha, m) if value else np.minimum(alpha, 1 - m)
    if False and (ct.DATA / "frame_marks" / "burden.png").exists():  # off: marks stay solid template (user, 2026-12-21)  # the marks' straight edges against the art: soft
        alpha = mark_fade.soften(alpha, cv2.imread(str(ct.DATA / "frame_marks" / "burden.png"), cv2.IMREAD_GRAYSCALE))
    x0, y0, x1, y1 = B_BURDEN_BANNER  # the BURDEN banner, its top lines too
    alpha[y0:y1, x0:x1] = 1
    # the set icon's disc is template (build_encounter draws the icon on it): its dark inside from the
    # scans without their white icons
    x, y, r = B_DISC
    cv2.circle(alpha, (x, y), r + 25, 1, -1)
    d = np.zeros((H, W), np.uint8)
    cv2.circle(d, (x, y), r + 6, 1, -1)
    ys, xs = np.nonzero(d)
    px = stack[:, ys, xs]                      # scans x pixels x 3
    px[px.mean(2) > 110] = np.nan             # the icon (white) left out
    m = np.nanmedian(px, axis=0)
    ok = ~np.isnan(m[:, 0])
    base[ys[ok], xs[ok]] = m[ok]
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    one = ct.read(ALIGNED / "burden" / (B_BANNER_FROM + ".png"))[..., :3].astype(np.float32)
    x0, y0, x1, y1 = B_BANNER
    m = np.zeros((H, W), np.float32)
    m[y0:y1, x0:x1] = 1
    m = cv2.GaussianBlur(m, (0, 0), 6)[..., None]
    base = one * m + base * (1 - m)
    base = clean_title_bar(np.clip(base, 0, 255).astype(np.uint8), B_TITLE_ZONE)
    ct.write(WORK / "burden.png", np.dstack([base, (alpha * 255).astype(np.uint8)]))
    print("template burden from", len(files), "scans")
    import title_texture  # the title column: one scan's texture and spikes (the median smoothed them)
    title_texture.apply(WORK.parent, ["burden"])


# the boon events: each card's own scan is its template (the text box is see-through over its own
# art); Mendor's Support (extra_cards) is first aligned onto Brace's scan, whose positions the code uses
OWN_BOON = {"144014": "brace.png", "01132": "brace_01132.png"}
BOON_INK = {"01132": 160}  # lighter text: the half-size scan, scaled up (specks of text were left at 105)
TITLE_ZONE_OF = {"01132": (192, 330, 268, 1010)}  # clear of the column's right edge (user mark: a dark strip)


def boon_scan(code):
    """(the raw scan, the scan in Brace of Coneys' coordinates, the 3x3 raw -> Brace transform)."""
    raw = ct.read(next(e["path"] for e in bc.MANIFEST if e["code"] == code))[..., :3]
    if code == "144014":
        return raw, raw, np.eye(3)
    ref = ct.read(next(e["path"] for e in bc.MANIFEST if e["code"] == "144014"))[..., :3]
    sift = cv2.SIFT_create(nfeatures=8000)
    g = lambda im: cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g(raw), None)
    k2, d2 = sift.detectAndCompute(g(ref), None)
    good = [m for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    M, inl = cv2.estimateAffinePartial2D(np.float32([k1[m.queryIdx].pt for m in good]),
                                         np.float32([k2[m.trainIdx].pt for m in good]), method=cv2.RANSAC,
                                         ransacReprojThreshold=4)
    print(f"{code} aligned onto Brace of Coneys: {int(inl.sum())} inliers, scale {np.hypot(*M[:, 0]):.3f}")
    scan = cv2.warpAffine(raw, M, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return raw, scan, np.vstack([M, [0, 0, 1]])


def brace_template(code="144014"):
    """The boon event's own scan with its text painted out by LaMa: its text box is see-through
    over the art (light spots and all), so no other card's parchment fits it (user: a boon patch
    gave a near-white box)."""
    import lama
    scan = boon_scan(code)[1]
    H, W = scan.shape[:2]
    inside = ct.zone((H, W), C_BOX_IN)
    inside[C_VICTORY[1]:C_VICTORY[3], C_VICTORY[0]:C_VICTORY[2]] = False
    # the text only: black strokes (the brown burn marks are lighter), and no shape touching the box's
    # edge (frame, burns reaching in; user: the burn marks did not reach in as far as on the scan)
    inner = ct.zone((H, W), (C_BOX_IN[0] + 28, C_BOX_IN[1] + 6, C_BOX_IN[2] - 28, C_BOX_IN[3] - 10))
    lum = cv2.cvtColor(scan.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    ink = ((lum < BOON_INK.get(code, 105)) & inner).astype(np.uint8)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((3, 3), np.uint8)))
    bx0, by0, bx1, by1 = C_BOX_IN[0] + 30, C_BOX_IN[1] + 8, C_BOX_IN[2] - 30, C_BOX_IN[3] - 12
    ok = np.zeros(n_, bool)
    for i in range(1, n_):
        x, y, w, h, area = st_[i]
        ok[i] = area < 4000 and x > bx0 and y > by0 and x + w < bx1 and y + h < by1
    hole = cv2.dilate((ok[lab_] & (ink > 0)).astype(np.uint8), np.ones((7, 7), np.uint8))
    out = lama.fill(np.ascontiguousarray(scan.astype(np.uint8)), hole * 255).astype(np.float32)
    # the title painted out of its bar
    t = ct.zone((H, W), TITLE_ZONE_OF.get(code, C_TITLE_ZONE)) & ct.ink_mask(scan.astype(np.float32))
    out = ct.fill(out, t)
    ct.write(WORK / OWN_BOON[code], np.dstack([np.clip(out, 0, 255).astype(np.uint8), np.full((H, W), 255, np.uint8)]))
    print(f"template {code} from its own scan, text painted out")


def set_icon(img, code):
    """The encounter set icon on the burden's dark disc, as build_encounter draws it."""
    x, y, _ = B_DISC
    disc = np.zeros(img.shape[:2], np.float32)
    cv2.circle(disc, (x, y), 72, 1, -1, lineType=cv2.LINE_AA)
    disc = cv2.GaussianBlur(disc, (0, 0), 1.5)[..., None]
    img[:] = img * (1 - disc) + np.array((28, 28, 30), np.float32) * disc
    p = OUT / "encounter" / "seticons" / f"{BURDEN_ICON[code]}.png"
    ic = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)[..., None] / 255
    h, w = ic.shape[:2]
    y0, x0 = y - h // 2, x - w // 2
    img[y0:y0 + h, x0:x0 + w] = img[y0:y0 + h, x0:x0 + w] * (1 - ic) + 238 * ic


def build(card, kind, scan, e, A=None):
    """Burden or brace in one resampling: template and art (the original scan) through the width
    correction once, the set icon as a layer, the title and text set on the finished card."""
    tpl = ct.read(WORK / ("burden.png" if kind == "burden" else OWN_BOON[e["code"]])).astype(np.float32)
    F, size = bc.narrowing(tpl.shape)
    t = bc.warp_once(tpl, F, size)
    a = (t[..., 3] / 255).clip(0, 1)
    if kind == "burden":
        if bc.ART_OVERLAP:
            a = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bc.ART_OVERLAP + 1,) * 2))
        a = cv2.GaussianBlur(a, (0, 0), bc.ART_FADE)
    a = a[..., None]
    orig = ct.read(e["path"])[..., :3]
    if kind == "burden":
        al = ALIGNED / "burden" / (Path(e["path"]).stem + ".png")
        A = bc.recovered_alignment(orig, scan, ALIGNED / "burden" / "alignment.json", al.stem, os.path.getmtime(al))
    elif A is None:
        A = np.eye(3)  # the boon event is its own scan
    img = t[..., :3].clip(0, 255) * a + bc.art_once(orig, scan, A, F, size, e["code"]) * (1 - a)
    if kind == "burden":
        col, na = bc.capture_layer(lambda canvas: set_icon(canvas, card["code"]), scan.shape, F, size)
        img = img * (1 - na[..., None]) + col

    mask = np.zeros((size[1], size[0]), np.float32)
    bx, cy, cap, maxw = TITLE["burden" if kind == "burden" else "boon"]
    title, base = ct.titletype.render(card["name"], cap, bc.FONT_DIR)
    if title.shape[1] > maxw:  # (along y: the narrowing leaves it)
        title = cv2.resize(title, (maxw, title.shape[0]), interpolation=cv2.INTER_AREA)
    rot = cv2.rotate(title, cv2.ROTATE_90_COUNTERCLOCKWISE)  # reads upwards; the baseline row becomes column `base`
    fx, fy = bc.mapped(F, bx, cy)  # the baseline's x and the title's middle, on the finished card
    X0, Y0 = int(round(fx - base)), int(round(fy - rot.shape[0] / 2))
    h, w = rot.shape
    mask[Y0:Y0 + h, X0:X0 + w] = np.maximum(mask[Y0:Y0 + h, X0:X0 + w], rot)

    box = bc.TEXT_BOX["treasure-other"] = bc.mapped_box(F, *(B_TEXT if kind == "burden" else C_TEXT))
    bc.RIGHT_AT.pop("treasure-other", None)
    bc.TRAIT_SIZE["treasure-other"] = 61.5  # traits at one size (the scans)
    if kind == "burden":  # the traits right under the BURDEN banner, the text where it is
        bc.TRAIT_TOP["treasure-other"] = 1279
    else:
        bc.TRAIT_TOP.pop("treasure-other", None)
    if kind == "burden":  # the right-hand chain hangs into the box's top right: lines up there stop before it
        cx, cy = bc.mapped(F, *B_CHAIN_R)
        bc.RIGHT_AT["treasure-other"] = lambda y, cx=cx, cy=cy, r=box[1]: cx if y < cy else r
    c = dict(card, victory=None)  # Brace prints its victory in the box at the bottom (from the scan)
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
        import final_masks; final_masks.apply()  # the hand-finished masks are the alpha, as they are
    for code, f in OWN_BOON.items():
        if (ct.REDO or not (WORK / f).exists()) and any(e["code"] == code for e in bc.MANIFEST):
            brace_template(code)
    for e in bc.MANIFEST:
        if e["code"] not in ("143021", "144015", "144014", "01132"):  # 01132 Mendor's Support (extra_cards)
            continue
        extra = {"traits": TRAITS[e["code"]]} if e["code"] in TRAITS and not CARDS[e["code"]].get("traits") else {}
        card = prepared(e["code"], bc.FIXES.get(e["code"], []), extra)
        A = None
        if e["code"] in OWN_BOON:
            kind, (_, scan, A) = "boon", boon_scan(e["code"])
        else:
            kind, scan = "burden", ct.read(ALIGNED / "burden" / (Path(e["path"]).stem + ".png"))[..., :3]
        img, size = build(card, kind, scan, e, A)
        rel = Path(e["path"]).relative_to(bc.ROOT).with_suffix("")
        for sub, opts in bc.FORMATS.items():
            out = bc.card_path(rel, sub)
            out.parent.mkdir(parents=True, exist_ok=True)
            bc.save(out, img, **opts)
        print(f"{e['code']} - {card['name']:30} text {size}px", flush=True)


if __name__ == "__main__":
    main()
