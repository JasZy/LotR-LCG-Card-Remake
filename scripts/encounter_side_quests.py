"""Encounter side quests (47 cards, The Lost Realm .. The Vengeance of Mordor): landscape cards in the
encounter's dark silver frame, scanned turned a quarter (1384 x 1889, title reading down). As
side_quests.py, the whole chain on the card turned upright (1889 x 1384), the result turned back:

1. align every scan to REF (out/encounter/side_quests/aligned/)
2. template out/encounter/side_quests/esq.png (RGBA): the median of all 47 where they agree (the
   frame), the art left open (alpha 0); the text box's and the title banner's inside without their
   text, the quest points' shield without its digits, the set icon's disc and the number plate under
   it without icon or number (all the median of the scans without their ink there)
3. build: title, quest points (the scan's own digits), set icon and "n/m", flavour on top, rules
   text below it (narrower beside the VICTORY box, which is the scan's), footer
Run: encounter_side_quests.py OUT DATA [--templates] [card keys or prefixes, comma separated]
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

REDO = "--templates" in sys.argv
sys.argv = [a for a in sys.argv if a != "--templates"]  # build_cards reads sys.argv when imported
import build_cards as bc  # noqa: E402
import titletype  # noqa: E402
from cards import CARDS, ENCOUNTER_MANIFEST, prepared  # noqa: E402

OUT = Path(sys.argv[1])
WORK = OUT / "encounter" / "side_quests"
ALIGNED = WORK / "aligned"
REF = "TSoH-048"  # Find Water

# geometry, card upright (1889 x 1384), x0 y0 x1 y1
BANNER_IN = (285, 100, 1605, 222)       # the title banner's inside
TITLE_BAND = (330, 128, 1570, 210)      # where titles print in it: the title is removed here
BOX_IN = (150, 826, 1752, 1250)         # the text box's inside: the text is removed here
SHIELD = (232, 725, 64)                 # quest points: the shield's dark inside, cx cy r
SHIELD_BOX = (160, 650, 305, 800)
DISC = (1675, 705, 66)                  # the set icon's dark disc, cx cy r
DISC_BOX = (1600, 630, 1750, 780)
PLATE = (1622, 779, 1722, 813)          # the number plate under the disc ("19/30")
VICTORY = (1515, 1175, 1765, 1240)      # the VICTORY 10 box
# frame for certain (the rest of the frame: where the scans agree, joined to this)
CORE = [(260, 95, 1630, 228), (95, 805, 1790, 1262), PLATE]
ART_ONLY = [(330, 229, 1560, 262)]  # under the title banner: its shadow over the art, not frame
CORE_DISCS = [(232, 725, 78), (1675, 705, 80)]  # the shield and the set icon's ring
BOX_PARCH = (158, 832, 1746, 1246)
EDGE_BAND = 80                          # px along BOX_IN's edges where the frame's ornaments are looked for      # the text box's parchment, inside its rim
FOOTER = dict(FOOTER_TOP=1262, FOOTER_BASELINE=1294, FOOTER_SIZE=25, FOOTER_LEFT=245, FOOTER_RIGHT=1700,
              FOOTER_NUMBER_X=None, CARD_EDGE=(60, 40, 1820, 1340))  # as side_quests.py

SCANS = [e for e in ENCOUNTER_MANIFEST if CARDS[e["code"]]["type_code"] == "encounter-side-quest" and not e["errata"]]


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def write(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(p))


def upright(img):
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def stem(e):
    return f"{e['code']} - " + re.sub(r'[<>:"/\\|?*]', "_", CARDS[e["code"]]["name"])


def align():
    sift = cv2.SIFT_create(nfeatures=8000)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def feat(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        return sift.detectAndCompute(cv2.createCLAHE(2.0, (8, 8)).apply(g), None)

    ref = upright(read(next(e["path"] for e in SCANS if e["code"] == REF))[..., :3])
    # the frame only: the art and text differ from card to card
    rk, rd = feat(ref)
    for e in SCANS:
        out = ALIGNED / (stem(e) + ".png")
        if out.exists():
            continue
        im = upright(read(e["path"])[..., :3])
        k, d = feat(im)
        good = [a for a, b in bf.knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
        s = np.float32([k[a.queryIdx].pt for a in good]) * 2
        t = np.float32([rk[a.trainIdx].pt for a in good]) * 2
        A, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=4,
                                            maxIters=20000, confidence=.999)
        write(out, cv2.warpAffine(im, A, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_REPLICATE))
        print(f"aligned {out.stem:40} inliers {int(inl.sum()):5} dx {A[0, 2]:6.1f} dy {A[1, 2]:6.1f}"
              f" scale {np.hypot(A[0, 0], A[1, 0]):.4f}")


def zone(shape, *rects):
    z = np.zeros(shape, bool)
    for x0, y0, x1, y1 in rects:
        z[y0:y1, x0:x1] = True
    return z


def disc(shape, cx, cy, r):
    z = np.zeros(shape, np.uint8)
    cv2.circle(z, (cx, cy), r, 1, -1)
    return z > 0


def ink_mask(img, inside=None):
    """Dark ink on the light parchment (text, title): darker than the ground around it."""
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(g, 41).astype(np.float32)
    ink = g.astype(np.float32) < bg - 10
    return cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0


def light_mask(img, inside, warm=False):
    """Light print on the dark shield, disc and plate (the digits, orange: warm; the set icon; the
    number): lighter than the dark ground, within `inside` (the dark part, not its silver rim)."""
    f = img.astype(np.float32)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = g > np.percentile(g[inside], 40) + 12
    if warm:
        m |= (f[..., 2] - f[..., 0] > 25) & (f[..., 2] > 70)
    m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    return m & inside


def art_mask(stack):
    """255 where the card's own art shows, 0 frame (as art_masks.py; data/frame_marks/esq.png and
    esq_art.png, white, overrule it as there)."""
    import art_masks as am
    grey = np.stack([cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in stack]).astype(np.float32)
    med = np.median(grey, 0)
    ref = slice(1244, 1260)  # the text box frame's bottom bar
    total = sum(am.disagreement(c, med, ref=ref) for c in grey) / len(grey)
    fine = sum(am.disagreement(c, med, am.FINE_WIN, ref=ref) for c in grey) / len(grey)
    score = cv2.GaussianBlur(total, (0, 0), 2)
    mask = (score > am.ART_SCORE).astype(np.uint8) * 255
    fine = cv2.GaussianBlur(fine, (0, 0), 1)  # near the edge, small windows decide (see art_masks.py)
    band = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * am.EDGE_BAND + 1,) * 2)) > 0
    mask[band & (fine > am.FINE_SCORE)] = 255
    mask[zone(mask.shape, *CORE)] = 0
    for cx, cy, r in CORE_DISCS:
        mask[disc(mask.shape, cx, cy, r)] = 0
    mask[FOOTER["FOOTER_TOP"]:] = 0  # the footer band: painted black by bc.footer
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = am.fill_enclosed(mask, 60000)
    mask = 255 - am.fill_enclosed(255 - mask, 2500)  # frame specks in the art
    mask[zone(mask.shape, *ART_ONLY)] = 255
    for name, v in (("esq", 0), ("esq_art", 255)):
        p = bc.DATA / "frame_marks" / f"{name}.png"
        if p.exists():
            mask[cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0] = v
    write(WORK / "esq_art.png", mask)
    return mask


def banner_inside(plain):
    """The title banner's light inside (the median, letters closed over), not its rim."""
    lab = cv2.cvtColor(np.clip(plain, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    light = ((lab[..., 0] > 165) & (chroma < 16) & zone(lab.shape[:2], BANNER_IN)).astype(np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(light)
    light = (lab_ == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cnt, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    light = cv2.drawContours(np.zeros_like(light), cnt, -1, 1, -1)
    return cv2.erode(light, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0


def smooth_mean(values, weight, sigma):
    """Normalised convolution: the mean of values where weight is 1, spread over sigma px."""
    w = cv2.GaussianBlur(weight.astype(np.float32), (0, 0), sigma)
    v = cv2.GaussianBlur(values * weight[..., None], (0, 0), sigma)
    return v / np.maximum(w, 1e-6)[..., None]


MIN_FREE = 6  # scans free of print at a pixel, below which its grain is left out


def parchment(scans, free):
    """Light parchment without its print, from N scans (uint8) and where each is free of print. The
    scans' parchment differs in tint (bluish, yellowish): each scan's smooth tint is taken off, the
    grain is the median of what is left, laid on the median tint (as side_quests.py)."""
    lab = np.stack([cv2.cvtColor(s, cv2.COLOR_BGR2LAB) for s in scans]).astype(np.float32)
    tints = np.stack([smooth_mean(lab[i], free[i], 40) for i in range(len(lab))])
    flat = lab - tints
    flat[~free] = np.nan
    # of what is left the lighter part (faint letter edges the mask missed are darker)
    rank = np.nanpercentile(flat[..., 0], 75, axis=0)
    flat[flat[..., 0] < rank[None] - 3] = np.nan
    texture = np.nanmedian(flat, axis=0)
    texture[(~np.isnan(flat[..., 0])).sum(0) < MIN_FREE] = np.nan  # too few: the smooth tint alone
    texture -= np.nanmedian(texture.reshape(-1, 3), axis=0)  # the lighter pick's bias off: grain around 0
    texture = np.nan_to_num(texture)
    out = np.median(tints, axis=0) + texture
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)


def files():
    return [ALIGNED / (stem(e) + ".png") for e in SCANS]


def make_template():
    fs = files()
    stack = np.stack([read(f)[..., :3] for f in fs])  # uint8, N x H x W x 3
    N, H, W = stack.shape[:3]
    plain = np.empty((H, W, 3), np.float32)
    for y in range(0, H, 64):  # in strips: the whole stack in float would not fit
        plain[y:y + 64] = np.median(stack[:, y:y + 64].astype(np.float32), 0)

    # per zone: the median of the scans without their print there; where (nearly) every scan has
    # it, the frame's own dark (title banner's rim): the plain median
    base = plain.copy()

    def inner(rect, shape_fn):
        x0, y0, x1, y1 = rect
        return shape_fn((H, W))[y0:y1, x0:x1]

    shield_in = inner(SHIELD_BOX, lambda s: disc(s, *SHIELD))
    disc_in = inner(DISC_BOX, lambda s: disc(s, DISC[0], DISC[1], DISC[2] - 4))
    plate_in = inner(PLATE, lambda s: zone(s, (PLATE[0] + 8, PLATE[1] + 5, PLATE[2] - 8, PLATE[3] - 5)))
    box_in = inner(BOX_IN, lambda s: zone(s, BOX_PARCH) & ~zone(s, VICTORY))  # VICTORY: the median's
    parts = [(BANNER_IN, ink_mask, None), (BOX_IN, ink_mask, box_in),
             (SHIELD_BOX, lambda im: light_mask(im, shield_in, True), shield_in),
             (DISC_BOX, lambda im: light_mask(im, disc_in), disc_in),
             (PLATE, lambda im: light_mask(im, plate_in), plate_in)]
    for (x0, y0, x1, y1), mask, where in parts:
        m = np.stack([mask(stack[i, y0:y1, x0:x1]) for i in range(N)])
        if (x0, y0, x1, y1) == BANNER_IN:
            # only the band the title sits in, a soft-edged strip off the rim and its shading: there
            # the median of the scans without their letters, holes filled along the rows (the
            # banner shades from top to bottom, not across); the rest the plain median, as printed
            bx0, by0, bx1, by1 = TITLE_BAND
            s = stack[:, by0:by1, bx0:bx1].astype(np.float32)
            s[m[:, by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]] = np.nan
            # each scan's own tone off (its banner's ends, free of letters on nearly every card): the
            # few scans clean in the middle are not the median's tone there
            ends = np.concatenate([s[:, :, :60], s[:, :, -60:]], axis=2).reshape(len(s), -1, 3)
            tone = np.nanmedian(ends, axis=1)
            s += (np.nanmedian(tone, axis=0) - tone)[:, None, None, :]
            clean = np.nanmedian(s, axis=0)
            hole = (~np.isnan(s[..., 0])).sum(0) < 5
            for sx in (15, 40, 120, 400):
                have = (~hole).astype(np.float32)
                w = cv2.GaussianBlur(have, (0, 0), sigmaX=sx, sigmaY=0.8)
                v = cv2.GaussianBlur(np.nan_to_num(clean) * have[..., None], (0, 0), sigmaX=sx, sigmaY=0.8) \
                    / np.maximum(w, 1e-6)[..., None]
                take = hole & (w > 0.1)
                clean[take] = v[take]
                hole &= ~take
            clean[hole] = plain[by0:by1, bx0:bx1][hole]
            wz = np.zeros((by1 - by0, bx1 - bx0), np.float32)
            wz[6:-6, 12:-12] = 1
            wz = cv2.GaussianBlur(wz, (0, 0), sigmaX=8, sigmaY=3)[..., None]
            base[by0:by1, bx0:bx1] = wz * clean + (1 - wz) * plain[by0:by1, bx0:bx1]
            print(f"  title band: {int(((~np.isnan(s[..., 0])).sum(0) < 5).sum())} px from along the rows")
            continue
        if mask is ink_mask:
            if (x0, y0, x1, y1) == BOX_IN:
                # the frame's ornaments reaching over the parchment's edge (printed on every scan): kept
                h, w = where.shape
                edge = np.zeros((h, w), bool)
                edge[:EDGE_BAND], edge[-EDGE_BAND:], edge[:, :EDGE_BAND], edge[:, -EDGE_BAND:] = True, True, True, True
                pg = cv2.cvtColor(np.clip(plain[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
                orn = (pg < 140) & edge  # dark in the median: on (nearly) every scan, so not text
                n_, lab_ = cv2.connectedComponents(orn.astype(np.uint8))
                touch = np.unique(np.concatenate([lab_[0], lab_[-1], lab_[:, 0], lab_[:, -1]]))
                orn = np.isin(lab_, touch[touch > 0])  # only what hangs on the frame: no words that start many cards
                orn = cv2.dilate(orn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                where = where & ~orn
            clean = parchment(stack[:, y0:y1, x0:x1], ~m & where)
            if (x0, y0, x1, y1) == BOX_IN:
                # the tint median comes out darker than the scans' parchment: lifted to their level
                # (each scan's own light, free of print), per channel
                free = ~m & where
                want = np.median([np.percentile(stack[i, y0:y1, x0:x1][free[i]], 75, axis=0) for i in range(N)], 0)
                have = np.percentile(clean[where], 75, axis=0)
                clean = clean * (want / have)
                print(f"  text box: parchment {np.round(have)} -> scans' {np.round(want)}")
            wz = cv2.GaussianBlur(where.astype(np.float32), (0, 0), 1.5) * where
            base[y0:y1, x0:x1] = wz[..., None] * clean + (1 - wz[..., None]) * plain[y0:y1, x0:x1]
            continue
        s = stack[:, y0:y1, x0:x1].astype(np.float32)
        s[m] = np.nan
        clean = np.nanmedian(s, axis=0)
        few = (~np.isnan(s[..., 0])).sum(0) < 3
        hole = np.isnan(clean[..., 0]) | few
        have = ~hole
        for sigma in (4, 10, 25, 60):  # print on (nearly) every scan: filled from around it, smoothly
            w = cv2.GaussianBlur(have.astype(np.float32), (0, 0), sigma)
            v = cv2.GaussianBlur(np.where(have[..., None], np.nan_to_num(clean), 0), (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
            take = hole & (w > 0.15)
            clean[take] = v[take]
            hole &= ~take
            have |= take
        clean[hole] = plain[y0:y1, x0:x1][hole]
        frame = ~where  # outside the parchment or dark ground: the frame, the plain median
        base[y0:y1, x0:x1] = np.where(frame[..., None], plain[y0:y1, x0:x1], clean)
        print(f"  zone {(x0, y0, x1, y1)}: {int(few.sum())} px with < 3 clean scans")

    # alpha: art where the scans disagree with their median (art_masks.py's local correlation,
    # which ignores a scan's colour cast); the core frame and the footer band always template
    alpha = 1 - art_mask(stack).astype(np.float32) / 255
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    write(WORK / "esq.png", np.dstack([np.clip(base, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)]))
    print("template from", N, "scans")


# ---------- build ----------

SCALE = 0.885  # these scans against the portrait encounter scans (the set disc: r 66 here, 74 there)
TITLE_CX, TITLE_BASE, TITLE_CAP, TITLE_MAX_W = 948, 192, 52, 1250
TEXT_X0, TEXT_X1, TEXT_TOP, TEXT_BOTTOM = 166, 1700, 814, 1240  # first baseline ~891 at size 51
VICTORY_LEFT, VICTORY_TOP = 1500, 1195  # lines reaching below VICTORY_TOP stop left of the box
SIZE_MAX, SIZE_MIN = 51, 26             # the scans: ascender to descender ~46 px, lines 1.07 x size apart
# flavour as large as the rules, its lines as far apart; the rules one paragraph gap below it
NUMBER_AT = (1672, 806)                 # "n/m": centre x, baseline

FLIP = "When this quest is defeated, flip it over."
FIXES = {  # Hall of Beorn's text against the scans: code -> [(field, wrong, right)]
    "TToR-109": [("text", "Quiet the [spirit]s", "Quiet the Spirits"), ("text", FLIP, f"<b>{FLIP}</b>")],
    "TToR-111": [("text", FLIP, f"<b>{FLIP}</b>")],
    "TToR-113": [("text", FLIP, f"<b>{FLIP}</b>")],
    "ASitE-053": [("text", "This stage cannot be the active quest while Thane Ulchor has any hit points remaining. "
                           "When this stage is defeated, the players win the game.",
                   "<b>This stage cannot be the active quest while Thane Ulchor has any hit points remaining. "
                   "When this stage is defeated, the players win the game.</b>"),
                  ("text", "the player lose", "the players lose"), ("text", "Ulchor", "Ulcor"),
                  ("text", "Power of Mordor deck", "Power of ~Mordor deck")],
    "UtAM-092": [("text", "Progress cannot be placed on this quest unless there are at least 3 resources here.",
                  "<b>Progress cannot be placed on this quest unless there are at least 3 resources here.</b>")],
    "UtAM-094": [("text", "a player players a card", "a player plays a card")],
    "TLR-046": [("text", "+1 [attack] and", "+1 [attack], and")],
    "TLR-051": [("text", "underneath it to its", "underneath to its")],
    # keywords that are trait names too (Time, Capture, Shadow, Hill, Champion): ~ keeps them plain
    "TLR-024": [("flavor", "knoced", "knocked"), ("text", "Time 4.", "~Time 4.")],
    "TLR-032": [("text", "Time 4.", "~Time 4."), ("text", "this quest cards,", "this quest card,")],
    "EfMG-053": [("text", "Capture 5.", "~Capture 5."), ("text", "Time 4.", "~Time 4.")],
    "TSoH-053": [("text", "(except for Traits)", "(except for <b><i>Traits</i></b>)"),
                 ("text", "When this is defeated", "When this stage is defeated")],
    "TSoH-023": [("text", "When Seek Shade is defeated", "When this stage is defeated")],
    "TSoH-040": [("text", 'gains: Immune to player card effects. The main quest stage cannot be defeated while the '
                          'Champion is in play."\nThe champion cannot take damage unless there are at least 4 progress '
                          'tokens here. This stage cannot be defeated while the champion is in play.',
                  'gains: "Immune to player card effects. <b>The main quest stage cannot be defeated while the '
                  'Champion is in play.</b>"\nThe Champion cannot take damage unless there are at least 4 progress '
                  'tokens here. <b>This stage cannot be defeated while the Champion is in play.</b>'),
                 ("text", "Champion", "~Champion")],
    "TSoH-045": [("text", "discard cards from hand", "discard cards from your hand")],
    "BtS-075": [("text", "ignore its Forced effect", "ignore its <b>Forced</b> effects")],
    "FitN-066": [("flavor", "mst draw", "must draw"), ("text", "Shadow cards", "~Shadow cards")],
    "FitN-067": [("text", "When Fortify the [defense] is", "When Fortify the Defense is")],
    "FitN-069": [("flavor", "Dagnir's fire spread", "Dagnir's fires spread"), ("text", "Hrogar's Hill", "Hrogar's ~Hill")],
    "FitN-071": [("text", "Hrogar's Hill", "Hrogar's ~Hill")],
    "FitN-073": [("flavor", "you cold strike", "you could strike"), ("flavor", "you wold find", "you would find")],
    "ASitE-024": [("text", "<b>When Revealed:</b> After an Easterling", "<b>Forced:</b> After an Easterling")],
    "TCoU-048": [("text", "After Cat and Mouse is defeated", "When Cat and Mouse is defeated")],
}
# after Hall of Beorn's markup is turned into the cards' (build_encounter.hob_text bolds every "lose the game")
AFTER = {"ASitE-053": [("text", "<b>If you cannot, the players lose the game.</b>", "If you cannot, the players lose the game.")]}


def build(card, scan, be):
    tpl = read(WORK / "esq.png")
    a = tpl[..., 3].astype(np.float32) / 255
    a = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bc.ART_OVERLAP + 1,) * 2))
    a = cv2.GaussianBlur(a, (0, 0), bc.ART_FADE)[..., None]
    img = tpl[..., :3].astype(np.float32) * a + scan.astype(np.float32) * (1 - a)
    if card.get("victory") != 10:  # the template's box says VICTORY 10: the scan's own box (or none)
        x0, y0, x1, y1 = VICTORY
        m = np.zeros(img.shape[:2], np.float32)
        m[y0 + 3:y1 - 3, x0 + 3:x1 - 3] = 1
        m = cv2.GaussianBlur(m, (0, 0), 2)[..., None]
        img = img * (1 - m) + scan.astype(np.float32) * m

    # quest points: the scan's own orange digits; set icon on its disc, from out/encounter/seticons
    be.scan_digits(img, scan, SHIELD[0], SHIELD[1], SHIELD[2] - 4, SHIELD[2] - 4)
    key = re.sub(r"[^A-Za-z0-9]+", "_", be.SET_HOME.get(card["code"]) or card.get("encounter_set") or "").strip("_")
    p = be.ENC / "seticons" / f"{key}.png"
    icon = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
    cx, cy, r = DISC
    if icon is None or (icon > 127).mean() < 0.02:
        print(f"  set icon {card.get('encounter_set')!r}: taken from the scan")
        m = cv2.GaussianBlur(disc(img.shape[:2], cx, cy, r - 2).astype(np.float32), (0, 0), 1.5)[..., None]
        img = img * (1 - m) + scan.astype(np.float32) * m
    else:
        n = round(icon.shape[0] * SCALE)
        ia = cv2.resize(icon, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
        y0, x0 = cy - n // 2, cx - n // 2
        img[y0:y0 + n, x0:x0 + n] = img[y0:y0 + n, x0:x0 + n] * (1 - ia) + be.ICON_WHITE * ia

    mask = np.zeros(img.shape[:2], np.float32)
    title, base = titletype.render(card["name"], TITLE_CAP, bc.FONT_DIR)
    if title.shape[1] > TITLE_MAX_W:
        title = cv2.resize(title, (TITLE_MAX_W, title.shape[0]), interpolation=cv2.INTER_AREA)
    ty, tx = TITLE_BASE - base, int(round(TITLE_CX - title.shape[1] / 2))
    h, w = title.shape
    mask[ty:ty + h, tx:tx + w] = np.maximum(mask[ty:ty + h, tx:tx + w], title)

    wrap = bc.wrap
    boxed = card.get("victory") is not None

    def wrap_beside_victory(toks, size, left_at, right, y0, leading):
        return wrap(toks, size, left_at,
                    lambda y: min(right, VICTORY_LEFT) if boxed and y + size > VICTORY_TOP else right, y0, leading)

    bc.wrap = wrap_beside_victory
    flead, bc.FLAVOR_LEAD = bc.FLAVOR_LEAD, bc.LEAD
    try:
        for size in range(SIZE_MAX, SIZE_MIN - 1, -1):
            # flavour first (quest cards print it on top, as large as the rules), then the rules text
            bc.TEXT_BOX["esq"] = (TEXT_X0, TEXT_X1, TEXT_TOP, TEXT_BOTTOM)
            fl, y = bc.layout_text(dict(card, traits=None, text="", victory=None), "esq", round(size / bc.FLAVOR_SCALE)) \
                if (card.get("flavor") or "").strip() else ([], TEXT_TOP + size * (0.5 / bc.FLAVOR_SCALE - 0.35))
            bc.TEXT_BOX["esq"] = (TEXT_X0, TEXT_X1, int(round(y + size * 0.35)), TEXT_BOTTOM)
            tx_, end = bc.layout_text(dict(card, traits=None, flavor="", victory=None), "esq", size)
            if end <= TEXT_BOTTOM:
                break
    finally:
        bc.wrap, bc.FLAVOR_LEAD = wrap, flead
    pm = Image.fromarray((mask * 255).astype(np.uint8))
    for lines, sz in fl + tx_:
        bc.draw_tokens(pm, lines, sz)
    ink = np.array(pm, np.float32)[..., None] / 255
    img = img * (1 - ink) + np.array(bc.INK[::-1], np.float32) * ink

    if card["code"] in be.SET_NUMBER:  # "n/m" on the plate under the disc
        n, total = be.SET_NUMBER[card["code"]]
        m = Image.new("L", (img.shape[1], img.shape[0]), 0)
        ImageDraw.Draw(m).text(NUMBER_AT, f"{n}/{total}", font=bc.font("r", round(be.NUMBER_SIZE * SCALE)),
                               fill=255, anchor="ms")
        m = np.array(m, np.float32)[..., None] / 255
        img = img * (1 - m) + np.array(be.NUMBER_WHITE, np.float32) * m

    saved = {k: getattr(bc, k) for k in FOOTER}
    for k, v in FOOTER.items():
        setattr(bc, k, v)
    try:
        img = bc.rebleed(img)
        bc.footer(img, card)
    finally:
        for k, v in saved.items():
            setattr(bc, k, v)
    return cv2.rotate(img.clip(0, 255).astype(np.uint8), cv2.ROTATE_90_CLOCKWISE), size


def main():
    align()
    if REDO or not (WORK / "esq.png").exists():
        make_template()
        import final_masks; final_masks.apply()  # the hand-finished masks are the alpha, as they are
    import build_encounter as be  # (sets bc up for encounter cards: set icons, width scale)
    only = [k for k in (sys.argv[3].split(",") if len(sys.argv) > 3 else []) if k]
    for e in SCANS:
        if only and not any(e["code"].startswith(k) for k in only):
            continue
        card = prepared(e["code"], FIXES.get(e["code"], []))
        card["text"] = be.hob_text(card.get("text"), card["name"])
        card["flavor"] = be.hob_text(card.get("flavor"), traits=False)
        card["pack_code"] = be.rdb_pack(card)
        for field, bad, good in AFTER.get(e["code"], []):
            assert bad in card[field], f"{e['code']}: fix no longer matches: {bad}"
            card[field] = card[field].replace(bad, good)
        scan = read(ALIGNED / (stem(e) + ".png"))[..., :3]
        img, size = build(card, scan, be)
        rel = Path(e["path"]).relative_to(bc.ROOT).with_suffix("")
        for sub, opts in bc.FORMATS.items():
            out = bc.card_path(rel, sub)
            out.parent.mkdir(parents=True, exist_ok=True)
            bc.save(out, img, **opts)
        print(f"{stem(e):45} text {size}px", flush=True)


if __name__ == "__main__":
    main()
