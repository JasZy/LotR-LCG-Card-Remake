"""Campaign cards (28 cards, both sides: the LotR saga boxes, the standalone scenarios, the Revised
Core Set's three; data/campaign_manifest.json, text data/campaign_text.json):

1. align every scan to its side's reference (out/campaign/aligned/A, .../B): scans of other sizes
   (Revised Core 816 x 1110, Attack on Dol Guldur 1412 x 1927) first scaled to the reference's height
2. templates out/campaign/front.png and back.png (RGBA), from the scans of the shared frame
   (NOT_IN_TEMPLATE left out): the median where they agree, the art (front) left open; the front's
   alpha is the hand-finished mask data/final_masks/campaign.png once there is one
3. build both sides into CARDS_OUT (as the collection: "<code> - <name>.jpg", "<code> - Reverse.jpg"):
   front: title, the banner under the art, set icon, rules text (the burden icons it lists copied from
   the card's own scan, in a row), flavour, footer; back: its text and flavour on the page
4. review images (REVIEW, default D:/LotR LCG/_campaign_review): scan | new | new tinted with the
   template's mask (red template, green the scan's own)
Run: campaign.py OUT DATA [--templates] [codes or prefixes, comma separated]
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

REDO = "--templates" in sys.argv
sys.argv = [a for a in sys.argv if a != "--templates"]

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
WORK = OUT / "campaign"
ALIGNED = WORK / "aligned"
MANIFEST = json.loads((DATA / "campaign_manifest.json").read_text(encoding="utf-8"))
REF = {"A": "TLoS-069", "B": "ToS-077"}  # Journey to the Cross-roads, Helm's Deep: the whole frame on the scan
# the scans of the shared frame: the Siege of Annuminas' backs and Attack on Dol Guldur's (no frame at
# all) are other prints; both their fronts have the text box and its banner elsewhere (another layout)
NOT_IN_TEMPLATE = {"A": ("AoDG", "TSoA"), "B": ("AoDG", "TSoA")}
# card space: the fronts are printed as the saga encounter scans (same footer, frame and size), so the
# reference front is already in the encounter cards' space (build_cards.CARD_EDGE). The backs are
# printed larger: the Revised Core's back and front are pages of one PDF at one crop, so its back's
# parchment (82..732 x 90..1027 on the 816 x 1110 page) is put in card space by its front's alignment
# (x 1.9415, -5.3 / -14.3); the saga backs' parchment (129..1450 x 125..2038 on the reference back)
# is fitted onto that: x 0.955, y 0.951 -> one scale 0.953, centred (so the backs match the fronts;
# the frame is smaller than on the saga scans, which print the back larger)
BACK_SCALE = 0.953
BACK_FROM, BACK_TO = (789.5, 1081.5), (784.9, 1070.0)
# and stretched down a little (top kept, at the parchment's top edge): the frame's bottom edge onto the
# front's text box frame (y 1988 -> 2005)
BACK_STRETCH_Y, BACK_ANCHOR_Y = 1.00928, 156
CANON = {"A": np.eye(3),
         "B": np.array([[1, 0, 0], [0, BACK_STRETCH_Y, BACK_ANCHOR_Y * (1 - BACK_STRETCH_Y)], [0, 0, 1]])
         @ np.array([[BACK_SCALE, 0, BACK_TO[0] - BACK_SCALE * BACK_FROM[0]],
                     [0, BACK_SCALE, BACK_TO[1] - BACK_SCALE * BACK_FROM[1]], [0, 0, 1]])}


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def write(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(p))


def stem(e):
    return e["code"] + (" errata" if e["errata"] else "")


def aligned_path(e):
    return ALIGNED / e["side"] / (stem(e) + ".png")


def align():
    sift = cv2.SIFT_create(nfeatures=10000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    rows = []

    def feat(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        return sift.detectAndCompute(cv2.createCLAHE(2.0, (8, 8)).apply(g), None)

    for side, code in REF.items():
        ref = read(next(e["path"] for e in MANIFEST if e["code"] == code and e["side"] == side and not e["errata"]))[..., :3]
        H, W = ref.shape[:2]
        rk, rd = feat(ref)
        for e in MANIFEST:
            if e["side"] != side:
                continue
            if side == "B" and e["code"].startswith(NOT_IN_TEMPLATE["B"]):
                continue  # a back is built from the template alone: only the template's scans are aligned
            out = aligned_path(e)
            if out.exists():
                continue
            im = read(e["path"])[..., :3]
            pre = H / im.shape[0]  # to the reference's height first: SIFT at one scale
            if abs(pre - 1) > .01:
                im = cv2.resize(im, None, fx=pre, fy=pre, interpolation=cv2.INTER_CUBIC if pre > 1 else cv2.INTER_AREA)
            if side == "A" and e["code"] in LANDMARKS:
                A, score = landmark_matrix(e["code"]), 0
                img = cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
                write(out, extend_art(img, e["code"]) if e["code"] in ART_X else img)
                sc, rot = np.hypot(A[0, 0], A[1, 0]), np.degrees(np.arctan2(A[1, 0], A[0, 0]))
                rows.append((side, stem(e), -1, A[0, 2], A[1, 2], sc * pre, rot))
                print(f"aligned {side} {stem(e):22} by hand          dx {A[0, 2]:7.1f} dy {A[1, 2]:7.1f}"
                      f" scale {sc * pre:.4f} rot {rot:+.2f}", flush=True)
                continue
            k, d = feat(im)
            good = [a for a, b in bf.knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
            s = np.float32([k[a.queryIdx].pt for a in good]) * 2
            t = np.float32([rk[a.trainIdx].pt for a in good]) * 2
            A, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=4,
                                                maxIters=20000, confidence=.999)
            A = (CANON[side] @ np.vstack([A, [0, 0, 1]]))[:2]
            if side == "A":  # SIFT can settle a few dozen px off on a weak match (TFotW-066: 71 inliers, 28 px)
                A[:, 2] += shift_check(cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_LINEAR), ref, e)
            write(out, cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
            sc = np.hypot(A[0, 0], A[1, 0])
            rot = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
            rows.append((side, stem(e), int(inl.sum()), A[0, 2], A[1, 2], sc * pre, rot))
            print(f"aligned {side} {stem(e):22} inliers {int(inl.sum()):5} dx {A[0, 2]:7.1f} dy {A[1, 2]:7.1f}"
                  f" scale {sc * pre:.4f} rot {rot:+.2f}", flush=True)
    if rows:
        with open(WORK / "alignment.csv", "a", encoding="utf-8") as f:
            for r in rows:
                f.write(",".join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in r) + "\n")


# fronts whose frame is printed from another source (blurrier, the text box narrower): too few SIFT
# matches, and template matching slides on their lettered banners. Only their art is used (the build
# puts them on the standard front), so they are placed by the art window: the centres of the title
# banner and of the banner under the art, read off the scans (brought to 2140 px high), go onto the
# template's (L_TO); scale from their distance, no rotation
L_TO = ((790, 188), (785, 977))
LANDMARKS = {"TSoA-001": ((760, 150), (760, 940)), "TSoA-002": ((822, 256), (822, 1010)),
             "AoDG-032": ((830, 60), (820, 986)), "AoDG-031": ((772, 70), (802, 1006))}

# where their art ends, once placed (x0, x1): Attack on Dol Guldur's scans are cut inside the card
# (a black strip with "Fan Made" down it left); the rest of the art window is filled by LaMa
ART_X = {"AoDG-032": (208, 1568), "AoDG-031": (250, 1444)}
ART_X_MARGIN = 8   # px more taken in (the cut's edge)


def extend_art(img, code):
    """The art past the scan's cut, made up by LaMa from the art beside it."""
    x0, x1 = ART_X[code]
    m = np.zeros(img.shape[:2], np.uint8)
    m[:FOOTER_TOP, :x0 + ART_X_MARGIN] = 255
    m[:FOOTER_TOP, x1 - ART_X_MARGIN:] = 255
    import lama
    return lama.fill(img, m)


# frame zones for shift_check: the title banner and the text box (y0, y1, x0, x1)
SHIFT_ZONES = ((100, 260, 100, 1470), (1000, 2000, 100, 1470))


def shift_check(img, ref, e):
    """The translation that puts img onto ref, where both frame zones agree on it (else none)."""
    g = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    a, b = g(ref), g(img)
    d = np.array([cv2.phaseCorrelate(b[y0:y1, x0:x1], a[y0:y1, x0:x1])[0] for y0, y1, x0, x1 in SHIFT_ZONES])
    out = np.zeros(2)
    for k in (0, 1):
        if abs(d[0, k] - d[1, k]) < 2 and abs(d[:, k].mean()) > 2:
            out[k] = d[:, k].mean()
    if out.any():
        print(f"  {stem(e)}: SIFT off by {out.round(1)} px: corrected", flush=True)
    return out


def landmark_matrix(code):
    src, dst = np.float32(LANDMARKS[code]), np.float32(L_TO)
    k = (dst[1, 1] - dst[0, 1]) / (src[1, 1] - src[0, 1])
    t = dst.mean(0) - k * src.mean(0)
    return np.float32([[k, 0, t[0]], [0, k, t[1]]])


def template_scans(side):
    return [e for e in MANIFEST if e["side"] == side and not e["errata"]
            and not e["code"].startswith(NOT_IN_TEMPLATE[side])]


# ---------- templates ----------

# front geometry (card space), x0 y0 x1 y1
F_TITLE_IN = (385, 130, 1175, 235)      # the title banner's inside, between the claw ornaments at its
                                        # ends (their outlines are dark on every scan: taken for letters)
F_SUB_IN = (195, 930, 1365, 1014)       # the banner under the art ("The Lord of the Rings Part 1")
F_BOX_IN = (140, 1025, 1430, 1995)      # the text box: text, flavour and burden icons removed
F_CAMPAIGN = (320, 1872, 1262, 2005)    # the CAMPAIGN banner: the same word on all, the median
F_DISC = (1321, 803, 66)                # the set icon's dark disc, cx cy r
F_DISC_BOX = (1245, 727, 1397, 879)
F_CORE = [(135, 115, 1445, 262), (125, 920, 1480, 2005)]  # frame for certain
F_CORE_DISC = (1321, 803, 95)           # the disc's silver ring
F_REF_ROWS = slice(1900, 1985)          # the box's bottom, round the CAMPAIGN banner: brightness reference
FOOTER_TOP = 2000                       # the black footer band (painted by build_cards.footer)
# back: one parchment page in its frame
B_BOX_IN = (150, 152, 1420, 2029)
B_FRAME_X = (86, 1476)                  # the frame's outer edges (x 84, 1478): outside them the scans show
                                        # their paper or the next card; the frame is mirrored out over that
B_SPOTS = [(1452, 1953, 24)]            # a white dot on (nearly) every saga back's frame: filled from around
EDGE_BAND = 80                          # px along a box's edges where the frame's ornaments are looked for
ICON_HOLE = 20000                       # px: holes in the box's ink up to this are the burden icons' figures
ZONE_TAPER = 24                         # px: a cleaned banner zone fades into the median at its ends
STRIP = 360                             # parchment() in strips of rows (memory), overlapping by 3 x its sigma


def esq():
    import encounter_side_quests  # (its helpers: ink_mask, light_mask, parchment)
    return encounter_side_quests


def inside_light(plain, rect):
    """A banner's light inside (the median, its letters closed over), not its rim. Worked out on the
    zone with a margin round it: at the zone's own edge the closing and the erosion (border taken as
    light) made the whole zone "inside", the banner's dark rim lightened with it."""
    M = 40
    x0, y0, x1, y1 = rect[0] - M, rect[1] - M, rect[2] + M, rect[3] + M
    lab = cv2.cvtColor(np.clip(plain[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    light = ((lab[..., 0] > 150) & (chroma < 18)).astype(np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(light)
    light = (lab_ == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cnt, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    light = cv2.drawContours(np.zeros_like(light), cnt, -1, 1, -1)
    return cv2.erode(light, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))[M:-M, M:-M] > 0


BANNER_INK = 165  # grey: darker than this on a banner's light inside is lettering
INK_DARKER = 35  # grey levels below the ground around: ink (the scans' coarse grain reaches ~20)


def ink_mask(img):
    """Dark print on the light parchment: darker than the ground around it by INK_DARKER, after a
    light blur (these scans are grainy and sharpened: encounter_side_quests' 10 caught 90% of the box)."""
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gs = cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)
    bg = cv2.medianBlur(g, 51).astype(np.float32)
    m = (gs < bg - INK_DARKER).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0


def banner_ink(img):
    """The large dark letters on a light banner: dark outright (the ground-relative test misses
    letters this size), or ink_mask's."""
    g = cv2.GaussianBlur(cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    m = ((g < BANNER_INK) | ink_mask(img)).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def box_ink(img):
    """Text and the burden set icons (dark discs with a white figure: the figure, a hole in the ink,
    filled) on the parchment."""
    m = ink_mask(img).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < ICON_HOLE and x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]:
            m[lab == i] = 1
    return m > 0


def edge_ornaments(plain_zone, where):
    """The frame's ornaments reaching over a box's edge (dark in the median, hanging on the edge)."""
    h, w = where.shape
    edge = np.zeros((h, w), bool)
    edge[:EDGE_BAND], edge[-EDGE_BAND:], edge[:, :EDGE_BAND], edge[:, -EDGE_BAND:] = True, True, True, True
    g = cv2.cvtColor(np.clip(plain_zone, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    orn = (g < 140) & edge
    n, lab = cv2.connectedComponents(orn.astype(np.uint8))
    touch = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    orn = np.isin(lab, touch[touch > 0])
    return cv2.dilate(orn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


MIN_FREE = 6       # scans free of print at a pixel, below which its grain is left out
TINT_SIGMA = 60


def parchment_part(scans, free, cast):
    """Light parchment without its print, from N scans and where each is free of print. Each scan's
    colour cast (cast: its mean Lab on its free parchment, less the median of those) comes off first;
    the smooth tint is then the scans' local tints blended by how much free parchment each has near
    (a median of tints jumps where the set of scans changes: hard-edged blotches), the grain the
    median of what is left over the scans free of print there (as encounter_side_quests.parchment)."""
    lab = np.stack([cv2.cvtColor(s, cv2.COLOR_BGR2LAB) for s in scans]).astype(np.float32) - cast[:, None, None]
    num = np.zeros(lab.shape[1:], np.float32)
    den = np.zeros(lab.shape[1:3], np.float32)
    flat = np.empty_like(lab)
    for i in range(len(lab)):
        w = cv2.GaussianBlur(free[i].astype(np.float32), (0, 0), TINT_SIGMA)
        v = cv2.GaussianBlur(lab[i] * free[i][..., None], (0, 0), TINT_SIGMA) / np.maximum(w, 1e-6)[..., None]
        num += v * (w * w)[..., None]
        den += w * w
        flat[i] = lab[i] - v
    tint = num / np.maximum(den, 1e-9)[..., None]
    flat[~free] = np.nan
    rank = np.nanpercentile(flat[..., 0], 75, axis=0)  # the lighter part: faint letter edges are darker
    flat[flat[..., 0] < rank[None] - 3] = np.nan
    texture = np.nanmedian(flat, axis=0)
    texture[(~np.isnan(flat[..., 0])).sum(0) < MIN_FREE] = np.nan
    texture = np.nan_to_num(texture)
    rgb = cv2.cvtColor(np.clip(tint + texture, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    rgb[den < 1e-4] = np.nan  # no scan has parchment near: fill_from
    return rgb


def parchment(scans, free):
    """parchment_part in strips of rows (the whole page at once does not fit in memory)."""
    means = np.array([cv2.cvtColor(s, cv2.COLOR_BGR2LAB)[f].reshape(-1, 3).astype(np.float32).mean(0)
                      if f.any() else np.full(3, np.nan, np.float32) for s, f in zip(scans, free)])
    cast = np.nan_to_num(means - np.nanmedian(means, axis=0))
    H = scans.shape[1]
    pad = 3 * TINT_SIGMA
    out = np.empty(scans.shape[1:], np.float32)
    for y in range(0, H, STRIP):
        a, b = max(0, y - pad), min(H, y + STRIP + pad)
        part = parchment_part(scans[:, a:b], free[:, a:b], cast)
        out[y:min(H, y + STRIP)] = part[y - a:y - a + min(STRIP, H - y)]
    return out


def clean_light(stack, plain, base, rect, where, mask_fn):
    """A zone of light parchment (banner, box) without its print: parchment of the scans free of it."""
    x0, y0, x1, y1 = rect
    m = np.stack([mask_fn(s[y0:y1, x0:x1]) for s in stack])
    free = ~m & where
    clean = parchment(stack[:, y0:y1, x0:x1], free)
    # no scan free of print anywhere near (parchment's tint needs some): filled from around
    near = cv2.GaussianBlur(free.any(0).astype(np.float32), (0, 0), 40)
    clean = fill_from(clean, (near < 0.02) | np.isnan(clean).any(-1))
    wz = cv2.GaussianBlur(where.astype(np.float32), (0, 0), 1.5) * where
    base[y0:y1, x0:x1] = wz[..., None] * clean + (1 - wz[..., None]) * plain[y0:y1, x0:x1]
    print(f"  zone {rect}: {int((m & where).sum(0).max())} scans with print at most")


def fill_from(img, hole):
    """Pixels in hole taken from the pixels round them (normalised convolution, wider and wider)."""
    img, hole = img.copy(), hole.copy()
    have = ~hole
    for sigma in (4, 10, 25, 60, 150):
        if not hole.any():
            break
        w = cv2.GaussianBlur(have.astype(np.float32), (0, 0), sigma)
        v = cv2.GaussianBlur(np.where(have[..., None], np.nan_to_num(img), 0), (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
        take = hole & (w > 0.15)
        img[take] = v[take]
        hole &= ~take
        have |= take
    return img


def clean_median(stack, plain, base, rect, where, mask_fn):
    """A zone without its print (set icon on the disc, lettering on a banner): per pixel the median of
    the scans free of it there; where fewer than 3 are, filled from around."""
    x0, y0, x1, y1 = rect
    m = np.stack([mask_fn(s[y0:y1, x0:x1]) for s in stack])
    s = stack[:, y0:y1, x0:x1].astype(np.float32)
    s[m] = np.nan
    clean = np.nanmedian(s, axis=0)
    hole = np.isnan(clean[..., 0]) | ((~np.isnan(s[..., 0])).sum(0) < 3)
    have = ~hole
    for sigma in (4, 10, 25, 60):  # print on (nearly) every scan: filled from around it
        w = cv2.GaussianBlur(have.astype(np.float32), (0, 0), sigma)
        v = cv2.GaussianBlur(np.where(have[..., None], np.nan_to_num(clean), 0), (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
        take = hole & (w > 0.15)
        clean[take] = v[take]
        hole &= ~take
        have |= take
    clean[hole] = plain[y0:y1, x0:x1][hole]
    wz = cv2.GaussianBlur(where.astype(np.float32), (0, 0), ZONE_TAPER / 2)[..., None]  # no hard seam
    base[y0:y1, x0:x1] = wz * clean + (1 - wz) * plain[y0:y1, x0:x1]


def zone(shape, *rects):
    z = np.zeros(shape, bool)
    for x0, y0, x1, y1 in rects:
        z[y0:y1, x0:x1] = True
    return z


def disc(shape, cx, cy, r):
    z = np.zeros(shape, np.uint8)
    cv2.circle(z, (cx, cy), r, 1, -1)
    return z > 0


def sub(mask, rect):
    x0, y0, x1, y1 = rect
    return mask[y0:y1, x0:x1]


def median(stack):
    N, H, W = stack.shape[:3]
    plain = np.empty((H, W, 3), np.float32)
    for y in range(0, H, 64):
        plain[y:y + 64] = np.median(stack[:, y:y + 64].astype(np.float32), 0)
    return plain


def art_mask(stack):
    """255 where the card's own art shows (the scans disagree with their median), 0 frame."""
    import art_masks as am
    grey = np.stack([cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in stack]).astype(np.float32)
    med = np.median(grey, 0)
    total = sum(am.disagreement(c, med, ref=F_REF_ROWS) for c in grey) / len(grey)
    fine = sum(am.disagreement(c, med, am.FINE_WIN, ref=F_REF_ROWS) for c in grey) / len(grey)
    mask = (cv2.GaussianBlur(total, (0, 0), 2) > am.ART_SCORE).astype(np.uint8) * 255
    fine = cv2.GaussianBlur(fine, (0, 0), 1)
    band = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * am.EDGE_BAND + 1,) * 2)) > 0
    mask[band & (fine > am.FINE_SCORE)] = 255
    mask[zone(mask.shape, *F_CORE)] = 0
    mask[disc(mask.shape, *F_CORE_DISC)] = 0
    mask[FOOTER_TOP:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = am.fill_enclosed(mask, 60000)
    mask = 255 - am.fill_enclosed(255 - mask, 2500)  # frame specks in the art
    write(WORK / "front_art.png", mask)
    return mask


def make_front():
    es = template_scans("A")
    stack = np.stack([read(aligned_path(e))[..., :3] for e in es])
    plain = median(stack)
    base = plain.copy()
    H, W = plain.shape[:2]
    for rect in (F_TITLE_IN, F_SUB_IN):  # the median of the scans free of lettering, per pixel
        inside = inside_light(plain, rect)
        inside[:, :ZONE_TAPER] = inside[:, -ZONE_TAPER:] = False  # faded in from the zone's ends (blur below)
        clean_median(stack, plain, base, rect, inside, lambda im: banner_ink(im) & inside)
    where = sub(~zone((H, W), F_CAMPAIGN), F_BOX_IN)
    where &= ~edge_ornaments(sub(plain, F_BOX_IN), where)
    clean_light(stack, plain, base, F_BOX_IN, where, box_ink)
    d_in = sub(disc((H, W), F_DISC[0], F_DISC[1], F_DISC[2] - 4), F_DISC_BOX)
    clean_median(stack, plain, base, F_DISC_BOX, d_in, lambda im: esq().light_mask(im, d_in))
    base = mirror_side(base.astype(np.float32), **F_SIDE)
    alpha = 1 - art_mask(stack).astype(np.float32) / 255
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    write(WORK / "front.png", np.dstack([np.clip(base, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)]))
    print("front template from", len(es), "scans")


# The frame bars beside the text box: one side's texture mirrored onto the other, so both match
# (the cleaner side is the source). x0, x1 the strip to replace, y0, y1 its rows, axis the frame's
# middle; the strip feathers into what is there over SIDE_FEATHER px at its inner edge and its ends.
F_SIDE = dict(x0=40, x1=158, y0=1240, y1=1980, axis=786.5)      # front: the right bar onto the left
B_SIDE = dict(x0=1385, x1=1568, y0=301, y1=1755, axis=779.0)    # back: the left bar onto the right
SIDE_FEATHER = (8, 30)


def mirror_side(img, x0, x1, y0, y1, axis):
    h, w = img.shape[:2]
    xs = np.arange(x0, x1)
    src = np.clip(np.round(2 * axis - xs).astype(int), 0, w - 1)
    fx, fy = SIDE_FEATHER
    inner = (xs - x0) if x0 > w / 2 else (x1 - 1 - xs)  # distance from the side facing the box
    wx = np.clip(inner / fx, 0, 1)
    ys = np.arange(y0, y1)
    wy = np.clip(np.minimum(ys - y0, y1 - 1 - ys) / fy, 0, 1)
    wgt = (wy[:, None] * wx[None, :])[..., None]
    block = img[y0:y1][:, src]
    img[y0:y1, x0:x1] = wgt * block + (1 - wgt) * img[y0:y1, x0:x1]
    return img


def make_back():
    es = template_scans("B")
    stack = np.stack([read(aligned_path(e))[..., :3] for e in es])
    plain = median(stack)
    base = plain.copy()
    x0, y0, x1, y1 = B_BOX_IN
    where = np.ones((y1 - y0, x1 - x0), bool)
    where &= ~edge_ornaments(sub(plain, B_BOX_IN), where)
    clean_light(stack, plain, base, B_BOX_IN, where, ink_mask)
    for cx, cy, r in B_SPOTS:  # before the mirroring below, which would copy them outward
        base = fill_from(base, disc(base.shape[:2], cx, cy, r))
    x0, x1 = B_FRAME_X
    base = mirror_side(base.astype(np.float32), **B_SIDE)
    base = cv2.copyMakeBorder(np.ascontiguousarray(base[:, x0:x1]), 0, 0, x0, base.shape[1] - x1, cv2.BORDER_REFLECT_101)
    write(WORK / "back.png", np.dstack([np.clip(base, 0, 255).astype(np.uint8),
                                        np.full(base.shape[:2], 255, np.uint8)]))
    print("back template from", len(es), "scans")


# ---------- build ----------

FOOTER_PACK = {"RevCore": "Core"}
FOOTER_YEAR = {"RevCore": 2021}
SIDES = __import__("os").environ.get("SIDES") or "AB"  # SIDES=A: build the fronts only
REVIEW = Path(__import__("os").environ.get("REVIEW") or "D:/LotR LCG/_campaign_review")
TITLE_CX, TITLE_BASE, TITLE_CAP, TITLE_MAX_W = 780, 211, 48, 760  # (user: smaller; inside the cleaned zone)
SUB_CX, SUB_BASE, SUB_CAP, SUB_MAX_W = 785, 1000, 42, 1100
# the set icon: centred on the disc as found on the scans and the template (ring r ~95, inner r ~75),
# at its file's size (the scans' icons measure 1.008 x the icon files, median of 22)
SET_DISC = (1317, 808, 75)              # cx cy, inner r
ICON_SCALE = 1.0
# text: x0, x1, top, bottom (layout_text's top: the first line's top; it returns the next line's)
F_TEXT = (196, 1384, 1055, 1862)        # first capitals at y 1072 as on the scans; bottom: above CAMPAIGN
B_TEXT = (256, 1319, 247, 1967)  # as on the scans, at this scale: text x ~258..1317, first line ~260         # clear of the frame's corner ornaments
SIZE_MAX, SIZE_MIN = 60, 30
B_SIZE_MAX = 61                         # backs: the scans' ~68 px line pitch x 0.953             # the scans: lines 56..64 px apart (60 at 1.07), smaller where they are full
B_FLAVOR_GAP = 1.6                      # back: the flavour a blank line below the rules (x size)
# burden icons: the discs as printed, from the card's own scan (found in its box); the set names Hall
# of Beorn writes after "...burden set icons ...:" are what the icons show, not printed
ICON_R, ICON_FIND = 100, (66, 80)       # paste radius (the silver ring's outside ~97), Hough radii
ICON_GAP = 0.35                         # x size, above and below the row
ICON_PITCH = 300                        # px between disc centres at most
ICON_LIST = re.compile(r"burden set icons[^:<\n]*?(?:,? (?:<b>)?then flip this card over(?:</b>)?)?(?=[:.]|$)", re.M)


def find_discs(scan):
    """The burden icon discs in the scan's text box: centres (x, y), left to right."""
    x0, y0, x1, y1 = F_BOX_IN
    g = cv2.medianBlur(cv2.cvtColor(scan[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), 5)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.5, 150, param1=100, param2=60,
                          minRadius=ICON_FIND[0], maxRadius=ICON_FIND[1])
    out = []
    for cx, cy, r in (cs[0] if cs is not None else []):
        cx, cy = int(cx), int(cy)
        inner = g[max(0, cy - 40):cy + 40, max(0, cx - 40):cx + 40]
        if (inner < 90).mean() > 0.25:  # a dark disc (not a round letter or a smudge)
            out.append((cx + x0, cy + y0))
    if out:  # a disc the strict search missed (the white horse fills its disc): looser, on the same row
        row = np.median([y for _, y in out])
        cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.5, 150, param1=100, param2=40,
                              minRadius=ICON_FIND[0] - 4, maxRadius=ICON_FIND[1] + 4)
        for cx, cy, r in (cs[0] if cs is not None else []):
            cx, cy = int(cx) + x0, int(cy) + y0
            if abs(cy - row) < 40 and all(abs(cx - x) > 150 for x, _ in out):
                out.append((cx, cy))
    gray = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return sorted(ring_fit(gray, x, y) for x, y in out)


# the burden sets whose icons a card shows, where its text has no list of them (the scans: the same
# five as The Passing of the Grey Company)
BURDEN_SETS = {"TFotW-070": ["A Shadow of the Past", "Flight to the Ford", "The Ring Goes South",
                             "The Passage of the Marshes", "Shelob's Lair"]}
BURDEN_SETS["TFotW-078"] = BURDEN_SETS["TFotW-070"]
BURDEN_ICON_SCALE = 1.0                 # the icon files at their size in the ring (as the set icon)


def burden_sets(code, text):
    """The burden sets listed after "...burden set icons ...:" (what the icons show), in order."""
    if code in BURDEN_SETS:
        return BURDEN_SETS[code]
    m = ICON_LIST.search(text)
    if not m:
        return []
    rest = text[m.end():].lstrip(":. ")
    lines = [l for l in rest.split("\n") if l.strip()]
    if not lines or "<b>" in lines[0] or lines[0].rstrip().endswith("."):
        return []
    return [re.sub(r"^and ", "", n.strip()) for n in re.split(r",\s*|\s+and\s+", lines[0]) if n.strip()]


def make_burden_ring():
    """One burden icon ring for all: the discs off every front scan (ring fitted, scaled to the median
    radius), their median; inside, the icons (light) left out of it, filled from around."""
    discs = []
    for e in MANIFEST:
        if e["side"] != "A" or e["errata"] or not aligned_path(e).exists():
            continue
        scan = read(aligned_path(e))[..., :3]
        for x, y, r in find_discs(scan):
            discs.append((scan, x, y, r))
    R = float(np.median([d[3] for d in discs]))
    P = int(np.ceil(R)) + 14
    stack = []
    for scan, x, y, r in discs:
        k = R / r
        M = np.float32([[k, 0, P - k * x], [0, k, P - k * y]])
        stack.append(cv2.warpAffine(scan, M, (2 * P, 2 * P), flags=cv2.INTER_LANCZOS4).astype(np.float32))
    stack = np.stack(stack)
    yy, xx = np.mgrid[:2 * P, :2 * P]
    rr = np.hypot(xx - P + 0.5, yy - P + 0.5)
    g = stack.mean(-1)
    icon = (g > 110) & (rr < R * 0.80)[None]          # the white figure on the dark inside
    icon = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0 for m in icon]) & (rr < R * 0.82)[None]
    s = stack.copy()
    s[icon] = np.nan
    ring = np.nanmedian(s, axis=0)
    hole = np.isnan(ring[..., 0])
    if hole.any():
        have = ~hole
        for sigma in (3, 8, 20):
            w = cv2.GaussianBlur(have.astype(np.float32), (0, 0), sigma)
            v = cv2.GaussianBlur(np.where(have[..., None], np.nan_to_num(ring), 0), (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
            take = hole & (w > 0.1)
            ring[take] = v[take]
            hole &= ~take
            have |= take
    # inside: the icons' ghosts (median of many shapes) smoothed away, the ring kept
    inner = np.clip((R * 0.76 - rr) / 4, 0, 1)[..., None]
    dark = np.median(ring[rr < R * 0.7], axis=0)
    ring = inner * (0.75 * dark + 0.25 * cv2.GaussianBlur(ring, (0, 0), 12)) + (1 - inner) * ring
    a = np.clip((R + 4 - rr) / 2 + 0.5, 0, 1)            # soft edge just outside the ring's outline
    write(WORK / "burden_ring.png", np.dstack([np.clip(ring, 0, 255).astype(np.uint8), (a * 255).astype(np.uint8)]))
    print(f"burden ring from {len(discs)} discs, outer radius {R:.1f}")


def ring_fit(gray, x, y):
    """The disc's centre and outer radius from the ring's outside edge (where the parchment starts),
    36 directions, least-squares circle: Hough's centre is a few px off, and the ring is not always
    the same size (94..109 px)."""
    pts = []
    for a in np.radians(np.arange(0, 360, 10)):
        dx, dy = np.cos(a), np.sin(a)
        for r in range(130, 80, -1):  # from the parchment inward: the ring's dark outline (its silver
            if gray[int(round(y + dy * r)), int(round(x + dx * r))] < 130:  # is light too: not from inside)
                pts.append((x + dx * r, y + dy * r))
                break
    pts = np.float32(pts)
    A = np.c_[2 * pts, np.ones(len(pts))]
    cx, cy, k = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
    return int(round(cx)), int(round(cy)), float(np.sqrt(k + cx * cx + cy * cy))


def split_icons(text):
    """(before, after): the text up to the paragraph that introduces the burden icons (its list of set
    names dropped, the colon kept), and the rest; (text, None) if it has none."""
    m = ICON_LIST.search(text)
    if not m:
        return text, None
    head = text[:m.end()] + ":"  # the scans: a colon before the icons, also after "then flip this card over"
    rest = text[m.end():].lstrip(":. ")
    # the set names, on the same line or the next: no bold label, no full stop at the end
    line, nl, after = rest.lstrip(" ").partition("\n")
    if not line.strip() and nl:
        line, nl, after = after.partition("\n")
    if line.strip() and not re.search(r"<b>[^<]*:</b>", line) and not line.rstrip().endswith("."):
        rest = after
    return head, rest.lstrip(" \n")


def lay_text(card, side, box, size, discs):
    """blocks, bottom and the icon row's centres for one size."""
    x0, x1, top, bottom = box
    text, flavor = card["text"] or "", card["flavor"] or ""
    head, rest = split_icons(text) if discs else (text, None)
    blocks, rows = [], []
    bc.TEXT_BOX["campaign"] = (x0, x1, top, bottom)
    b, y = bc.layout_text(dict(card, traits=None, text=head, flavor="" if rest is not None or side == "B" else flavor,
                               victory=None), "campaign", size)
    blocks += b
    if rest is not None:  # y: where a next line's top would be
        cy = y - size * (bc.LEAD - 1) + size * ICON_GAP + ICON_R
        pitch = min(ICON_PITCH, (x1 - x0) / len(discs))
        rows = [((x0 + x1) / 2 + (i - (len(discs) - 1) / 2) * pitch, cy) for i in range(len(discs))]
        top_rest = cy + ICON_R + size * ICON_GAP
        if rest.strip():
            bc.TEXT_BOX["campaign"] = (x0, x1, int(round(top_rest)), bottom)
            b, y = bc.layout_text(dict(card, traits=None, text=rest, flavor=flavor, victory=None), "campaign", size)
        else:  # only the flavour after the icons (layout_text puts 0.5 x size above it)
            bc.TEXT_BOX["campaign"] = (x0, x1, int(round(top_rest - size * 0.5)), bottom)
            b, y = bc.layout_text(dict(card, traits=None, text="", flavor=flavor, victory=None), "campaign", size)
        blocks += b
    if side == "B" and flavor.strip():  # the back's flavour a blank line below (layout_text adds 0.5 x size)
        bc.TEXT_BOX["campaign"] = (x0, x1, int(round(y + size * (B_FLAVOR_GAP - 0.5))), bottom)
        b, y = bc.layout_text(dict(card, traits=None, text="", flavor=flavor, victory=None), "campaign",
                              size)
        blocks += b
    return blocks, y, rows


def set_text(img, card, side, box, discs=(), scan=None):
    """Rules text and flavour at the largest size that fits; returns the size."""
    for size in range(B_SIZE_MAX if side == "B" else SIZE_MAX, SIZE_MIN - 1, -1):
        blocks, end, rows = lay_text(card, side, box, size, discs)
        if end <= box[3]:
            break
    from PIL import Image
    pm = Image.new("L", (img.shape[1], img.shape[0]), 0)
    for lines, sz in blocks:
        bc.draw_tokens(pm, lines, sz)
    ink = np.array(pm, np.float32)[..., None] / 255
    img[:] = img * (1 - ink) + np.array(bc.INK[::-1], np.float32) * ink
    if discs:
        ring = read(WORK / "burden_ring.png").astype(np.float32)
        P = ring.shape[0] // 2
        ra = ring[..., 3:] / 255
    for name, (tx, ty) in zip(discs, rows):  # the burden icons: the one ring, the set's icon drawn in
        tx, ty = int(round(tx)), int(round(ty))
        img[ty - P:ty + P, tx - P:tx + P] = img[ty - P:ty + P, tx - P:tx + P] * (1 - ra) + ring[..., :3] * ra
        key = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        icon = cv2.imread(str(be.ENC / "seticons" / f"{key}.png"), cv2.IMREAD_GRAYSCALE)
        if icon is None:
            print(f"  burden icon {name!r}: no icon file")
            continue
        n = round(icon.shape[0] * BURDEN_ICON_SCALE)
        ia = cv2.resize(icon, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
        y0, x0 = ty - n // 2, tx - n // 2
        img[y0:y0 + n, x0:x0 + n] = img[y0:y0 + n, x0:x0 + n] * (1 - ia) + be.ICON_WHITE * ia
    return size


def put_lettering(img, text, cx, base, cap, max_w):
    import titletype
    a, b = titletype.render(text, cap, bc.FONT_DIR)
    if a.shape[1] > max_w:  # too long: smaller as a whole (not squeezed), still centred on the banner
        k = max_w / a.shape[1]
        a = cv2.resize(a, (max_w, max(1, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
        b = round(b * k)
        base = int(round(base - cap / 2 * (1 - k)))
    y0, x0 = base - b, int(round(cx - a.shape[1] / 2))
    h, w = a.shape
    a = a.astype(np.float32)[..., None]
    if a.max() > 1.5:  # (0..255, not 0..1)
        a /= 255
    img[y0:y0 + h, x0:x0 + w] = img[y0:y0 + h, x0:x0 + w] * (1 - a) + np.array(bc.INK[::-1], np.float32) * a


def set_icon(img, card, scan):
    key = re.sub(r"[^A-Za-z0-9]+", "_", re.sub(r"\s*\(Campaign\)$", "", card.get("encounter_set") or "")).strip("_")
    p = be.ENC / "seticons" / f"{key}.png"
    icon = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
    cx, cy, r = SET_DISC
    if icon is None or (icon > 127).mean() < 0.02:
        print(f"  set icon {card.get('encounter_set')!r}: taken from the scan")
        m = cv2.GaussianBlur(disc(img.shape[:2], cx, cy, r - 2).astype(np.float32), (0, 0), 1.5)[..., None]
        img[:] = img * (1 - m) + scan.astype(np.float32) * m
        return
    n = round(icon.shape[0] * ICON_SCALE)
    ia = cv2.resize(icon, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    y0, x0 = cy - n // 2, cx - n // 2
    img[y0:y0 + n, x0:x0 + n] = img[y0:y0 + n, x0:x0 + n] * (1 - ia) + be.ICON_WHITE * ia


def side_card(code, side, texts):
    """The card's fields for one side, in RingsDB's markup (build_encounter.hob_text)."""
    from cards import prepared
    card = prepared(code, [])
    t = texts[code]
    card["text"] = campaign_traits(be.hob_text(apply_fixes(code, side, "text", t[side]["text"]), card["name"]))
    card["flavor"] = be.hob_text(apply_fixes(code, side, "flavor", t[side]["flavor"]), traits=False)
    card["pack_code"] = be.rdb_pack(card)
    card["burdens"] = burden_sets(code, t[side]["text"] or "")
    card["subtitle"] = SUBTITLE.get(code[:code.index("-")]) or t.get("subtitle") or ""
    return card


# The cards print a trait bold italic only where the text means the trait ("each Harad enemy", "an Item
# boon", "Gondor side faceup"); card and scenario names that hold a trait word stay plain.
TRAIT_WORD = re.compile(r"<b><i>([^<]*)</i></b>(?!\s+(?:enemy|enemies|boons?|side|characters?|cards?)\b)")
FLIP = re.compile(r",? then flip this card over(?=[:.])")


def campaign_traits(s):
    s = TRAIT_WORD.sub(r"\1", s)
    return FLIP.sub(lambda m: m.group(0).replace("then flip this card over", "<b>then flip this card over</b>"), s)


# The scenario's name under the art where the title is the game mode (the databases repeat the title)
SUBTITLE = {"TSoA": "The Siege of Annúminas", "AoDG": "Attack on Dol Guldur"}

FIXES = {  # (code, side) -> [(field, wrong, right)]: the text against the scans
    ("TBR-030", "A"): [("flavor", "if has has", "if he has")],
    ("TBR-030", "B"): [("flavor", "stange", "strange")],
    ("FotBD-020", "A"): [("flavor", "tale than any", "tale that any")],
    ("ToS-071", "B"): [("flavor", "hight ot heaven", "high to heaven")],
    ("TSoA-002", "A"): [("text", "separate staging area, one", "separate staging areas, one")],
    ("TSoA-002", "B"): [("text", "complete.While", "complete. While")],
    ("TLoS-067", "B"): [("text", "campaign log.-The Two Towers", "campaign log.")],
    ("RevCore-129", "B"): [("text", "boon crd.", "boon card.")],
    ("RevCore-130", "A"): [("text", "set-side", "set-aside"), ("text", "lose the game", "lose the game.")],
    ("RevCore-131", "A"): [("text", "Attached Appointed", "Attach Appointed")],
    ("TMoF-079", "A"): [("text", "Then, if there are no resource tokens here, the players lose the game.",
                         "<b>Then, if there are no resource tokens here, the players lose the game.</b>")],
}


def apply_fixes(code, side, field, s):
    for f, bad, good in FIXES.get((code, side), []):
        if f == field:
            assert bad in s, f"{code} {side}: fix no longer matches: {bad}"
            s = s.replace(bad, good)
    return s


def build_front(card, scan):
    tpl = read(WORK / "front.png")
    a = cv2.GaussianBlur(tpl[..., 3].astype(np.float32) / 255, (0, 0), bc.ART_FADE)[..., None]
    img = tpl[..., :3].astype(np.float32) * a + scan.astype(np.float32) * (1 - a)
    put_lettering(img, card["name"], TITLE_CX, TITLE_BASE, TITLE_CAP, TITLE_MAX_W)
    if card["subtitle"]:
        put_lettering(img, card["subtitle"], SUB_CX, SUB_BASE, SUB_CAP, SUB_MAX_W)
    set_icon(img, card, scan)
    discs = card["burdens"]
    if ICON_LIST.search(card["text"] or "") and not discs:
        print("  burden icons: no list of burden sets")
    size = set_text(img, card, "A", F_TEXT, discs, scan)
    img = bc.rebleed(img)
    bc.footer(img, card)
    return img, size


# the back template as finished by hand (painted on directly); the generated one until there is one.
# --templates never touches it.
BACK_FINAL = Path("D:/LotR LCG/_final_masks/campaign back template.png")


def back_template():
    return BACK_FINAL if BACK_FINAL.exists() else WORK / "back.png"


def build_back(card):
    """One image, the back template, with the text set on it."""
    img = read(back_template())[..., :3].astype(np.float32)
    size = set_text(img, card, "B", B_TEXT)
    return bc.rebleed(img), size


def review(e, built_path, alpha):
    """scan | new | new tinted with the template's mask, side by side (as compare_extra.py)."""
    new, old = read(built_path)[..., :3], read(e["path"])[..., :3]
    h = new.shape[0]
    old = cv2.resize(old, (round(old.shape[1] * h / old.shape[0]), h), interpolation=cv2.INTER_AREA)
    a = cv2.resize(alpha, (new.shape[1], new.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    red, green, tint = np.float32([40, 40, 230]), np.float32([40, 200, 40]), 0.3
    over = new.astype(np.float32) * (1 - tint) + (red * a + green * (1 - a)) * tint
    gap = np.full((h, 24, 3), 255, np.uint8)
    out = np.hstack([old, gap, new, gap, over.clip(0, 255).astype(np.uint8)])
    name = f"{e['side']} {e['code']}{' errata' if e['errata'] else ''} - {re.sub(r'[<>:\"/|?*]', '_', e['name'])}.jpg"
    REVIEW.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(REVIEW / name))


def build(only):
    global bc, be
    saved = sys.argv
    sys.argv = [saved[0], str(OUT), str(DATA)]
    try:
        import build_encounter as be_  # (sets build_cards up for encounter cards: width, set icons)
    finally:
        sys.argv = saved
    be, bc = be_, be_.bc
    # the Revised Core's campaign cards (Mirkwood Paths): the Core Set's ring in the footer and the
    # year they print (2021), as on their scans
    pack_icon = bc.set_icon
    bc.set_icon = lambda pack: pack_icon(FOOTER_PACK.get(pack, pack))
    bc.YEAR_FIX.update(FOOTER_YEAR)
    texts = json.loads((DATA / "campaign_text.json").read_text(encoding="utf-8"))
    alpha = {"A": read(WORK / "front.png")[..., 3], "B": read(WORK / "back.png")[..., 3]}
    for e in sorted(MANIFEST, key=lambda e: e["side"]):  # all fronts, then all backs
        if (only and not e["code"].startswith(tuple(only))) or e["side"] not in SIDES:
            continue
        card = side_card(e["code"], e["side"], texts)
        if e["side"] == "A":
            img, size = build_front(card, read(aligned_path(e))[..., :3])
        else:
            img, size = build_back(card)
        rel = Path(e["path"]).relative_to(bc.ROOT).with_suffix("")
        out = bc.card_path(rel, "jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        bc.save(out, img.clip(0, 255).astype(np.uint8), **bc.FORMATS["jpg"])
        review(e, out, alpha[e["side"]])
        print(f"{e['code']:12} {e['side']}{' errata' if e['errata'] else '':7} text {size}px  {e['name']}", flush=True)


def main():
    align()
    if REDO or not (WORK / "front.png").exists():
        make_front()
        import final_masks; final_masks.apply(["campaign"])  # the hand-finished mask, once there is one
    if REDO or not (WORK / "burden_ring.png").exists():
        make_burden_ring()
    if REDO or not (WORK / "back.png").exists():
        make_back()
    build([k for k in (sys.argv[3].split(",") if len(sys.argv) > 3 else []) if k])


if __name__ == "__main__":
    main()
