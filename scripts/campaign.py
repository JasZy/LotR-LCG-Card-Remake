"""Campaign cards (28 cards, both sides: the LotR saga boxes, the standalone scenarios, the Revised
Core Set's three; data/campaign_manifest.json, text data/campaign_text.json):

1. align every scan to its side's reference (out/campaign/aligned/A, .../B): scans of other sizes
   (Revised Core 816 x 1110, Attack on Dol Guldur 1412 x 1927) first scaled to the reference's height
2. templates out/campaign/front.png and back.png (RGBA), from the scans of the shared frame
   (TEMPLATE_GROUPS): the median where they agree, the art (front) left open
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
# is fitted onto that: x 0.955, y 0.951 -> one scale 0.953, centred
BACK_SCALE = 0.953
BACK_FROM, BACK_TO = (789.5, 1081.5), (784.9, 1070.0)
CANON = {"A": np.eye(3), "B": np.array([[BACK_SCALE, 0, BACK_TO[0] - BACK_SCALE * BACK_FROM[0]],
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
            out = aligned_path(e)
            if out.exists():
                continue
            im = read(e["path"])[..., :3]
            pre = H / im.shape[0]  # to the reference's height first: SIFT at one scale
            if abs(pre - 1) > .01:
                im = cv2.resize(im, None, fx=pre, fy=pre, interpolation=cv2.INTER_CUBIC if pre > 1 else cv2.INTER_AREA)
            k, d = feat(im)
            good = [a for a, b in bf.knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
            s = np.float32([k[a.queryIdx].pt for a in good]) * 2
            t = np.float32([rk[a.trainIdx].pt for a in good]) * 2
            A, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=4,
                                                maxIters=20000, confidence=.999)
            A = (CANON[side] @ np.vstack([A, [0, 0, 1]]))[:2]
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


def template_scans(side):
    return [e for e in MANIFEST if e["side"] == side and not e["errata"]
            and not e["code"].startswith(NOT_IN_TEMPLATE[side])]


# ---------- templates ----------

# front geometry (card space), x0 y0 x1 y1
F_TITLE_IN = (300, 130, 1260, 235)      # the title banner's inside: the title removed
F_SUB_IN = (195, 930, 1365, 1020)       # the banner under the art ("The Lord of the Rings Part 1")
F_BOX_IN = (140, 1025, 1430, 1995)      # the text box: text, flavour and burden icons removed
F_CAMPAIGN = (320, 1872, 1262, 2005)    # the CAMPAIGN banner: the same word on all, the median
F_DISC = (1321, 803, 66)                # the set icon's dark disc, cx cy r
F_DISC_BOX = (1245, 727, 1397, 879)
F_CORE = [(135, 115, 1445, 262), (125, 920, 1480, 2005)]  # frame for certain
F_CORE_DISC = (1321, 803, 95)           # the disc's silver ring
F_REF_ROWS = slice(1900, 1985)          # the box's bottom, round the CAMPAIGN banner: brightness reference
FOOTER_TOP = 2000                       # the black footer band (painted by build_cards.footer)
# back: one parchment page in its frame
B_BOX_IN = (150, 152, 1420, 2012)
EDGE_BAND = 80                          # px along a box's edges where the frame's ornaments are looked for
ICON_HOLE = 20000                       # px: holes in the box's ink up to this are the burden icons' figures
STRIP = 360                             # parchment() in strips of rows (memory), overlapping by 3 x its sigma


def esq():
    import encounter_side_quests  # (its helpers: ink_mask, light_mask, parchment)
    return encounter_side_quests


def inside_light(plain, rect):
    """A banner's light inside (the median, its letters closed over), not its rim."""
    x0, y0, x1, y1 = rect
    lab = cv2.cvtColor(np.clip(plain[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    light = ((lab[..., 0] > 150) & (chroma < 18)).astype(np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(light)
    light = (lab_ == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cnt, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    light = cv2.drawContours(np.zeros_like(light), cnt, -1, 1, -1)
    return cv2.erode(light, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0


INK_DARKER = 35  # grey levels below the ground around: ink (the scans' coarse grain reaches ~20)


def ink_mask(img):
    """Dark print on the light parchment: darker than the ground around it by INK_DARKER, after a
    light blur (these scans are grainy and sharpened: encounter_side_quests' 10 caught 90% of the box)."""
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gs = cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)
    bg = cv2.medianBlur(g, 51).astype(np.float32)
    m = (gs < bg - INK_DARKER).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0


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


def clean_dark(stack, plain, base, rect, where, mask_fn):
    """A dark zone (the set disc) without its light print: the median of the scans free of it there."""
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
    base[y0:y1, x0:x1] = np.where(where[..., None], clean, plain[y0:y1, x0:x1])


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
    for rect in (F_TITLE_IN, F_SUB_IN):
        clean_light(stack, plain, base, rect, inside_light(plain, rect), ink_mask)
    where = sub(~zone((H, W), F_CAMPAIGN), F_BOX_IN)
    where &= ~edge_ornaments(sub(plain, F_BOX_IN), where)
    clean_light(stack, plain, base, F_BOX_IN, where, box_ink)
    d_in = sub(disc((H, W), F_DISC[0], F_DISC[1], F_DISC[2] - 4), F_DISC_BOX)
    clean_dark(stack, plain, base, F_DISC_BOX, d_in, lambda im: esq().light_mask(im, d_in))
    alpha = 1 - art_mask(stack).astype(np.float32) / 255
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    write(WORK / "front.png", np.dstack([np.clip(base, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)]))
    print("front template from", len(es), "scans")


def make_back():
    es = template_scans("B")
    stack = np.stack([read(aligned_path(e))[..., :3] for e in es])
    plain = median(stack)
    base = plain.copy()
    x0, y0, x1, y1 = B_BOX_IN
    where = np.ones((y1 - y0, x1 - x0), bool)
    where &= ~edge_ornaments(sub(plain, B_BOX_IN), where)
    clean_light(stack, plain, base, B_BOX_IN, where, ink_mask)
    write(WORK / "back.png", np.dstack([np.clip(base, 0, 255).astype(np.uint8),
                                        np.full(base.shape[:2], 255, np.uint8)]))
    print("back template from", len(es), "scans")


def main():
    align()
    if REDO or not (WORK / "front.png").exists():
        make_front()
    if REDO or not (WORK / "back.png").exists():
        make_back()


if __name__ == "__main__":
    main()
