"""Quest cards (the quest stages, data/quest_manifest.json; the standalone scenarios left out):

1. turn every scan upright (side A is stored turned anticlockwise, side B clockwise) and align it to
   its side's reference (out/quest/aligned/A, .../B); scans of other sizes first scaled to the
   reference's height
2. median_A.png / median_B.png: the per-pixel median of each side's aligned scans (to measure the
   layout's geometry on)
3. templates out/quest/quest_A.png, quest_B.png (RGBA), as encounter_side_quests.py: the median where
   the scans agree (the frame), the art left open; the title and subtitle banners, the text box, the
   stage disc, the set disc, side A's icon tray and side B's quest points shield without their print
4. build (--build): title and subtitle (the scenario), flavour on top and rules text below it (as
   encounter_side_quests.py), the scenario's set icon on its disc (out/encounter/seticons), the
   scan's own stage lettering ("1A"), quest points and side A's tray of set icons (for now), footer;
   into the card folder (build_cards' CARDS_OUT), turned back as the scan is stored
   --side=A|B: one side only; --flat=DIR: all into one folder (for review), named "<code> <stage> - <scan>"
Run: quest.py OUT DATA [--median] [--templates] [--build [--side=B] [--flat=DIR]] [codes or prefixes]
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FLAGS = {a for a in sys.argv if a.startswith("--")}
sys.argv = [a for a in sys.argv if not a.startswith("--")]

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
ONLY = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ()
WORK = OUT / "quest"
ALIGNED = WORK / "aligned"
MANIFEST = [e for e in json.loads((DATA / "quest_manifest.json").read_text(encoding="utf-8"))
            if not ONLY or e["code"].startswith(ONLY)]
REF = {"A": "TWoE-013", "B": "TWoE-013"}  # Across the Wastes: the whole frame on the scan, plain print
TURN = {"A": cv2.ROTATE_90_CLOCKWISE, "B": cv2.ROTATE_90_COUNTERCLOCKWISE}
# the reference scan is itself turned 0.22 degrees clockwise (its frame's long edges: title banner top
# +0.29, text box top +0.17, box left side +0.21, measured on the templates): every alignment is
# turned back by that much about the card's centre, so the frame is level
LEVEL = 0.22


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def write(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(p))


def stem(e):
    return f"{e['code']} {e['stage']}" + (" errata" if e["errata"] else "")


def aligned_path(e):
    return ALIGNED / e["side"] / (stem(e) + ".png")


def upright(e):
    return cv2.rotate(read(e["path"])[..., :3], TURN[e["side"]])


def align():
    sift = cv2.SIFT_create(nfeatures=10000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    rows = []

    def feat(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        return sift.detectAndCompute(cv2.createCLAHE(2.0, (8, 8)).apply(g), None)

    full = json.loads((DATA / "quest_manifest.json").read_text(encoding="utf-8"))
    for side, code in REF.items():
        ref = upright(next(e for e in full if e["code"] == code and e["side"] == side and not e["errata"]))
        H, W = ref.shape[:2]
        rk, rd = feat(ref)
        for e in MANIFEST:
            if e["side"] != side:
                continue
            out = aligned_path(e)
            if out.exists():
                continue
            im = upright(e)
            pre = H / im.shape[0]  # to the reference's height first: SIFT at one scale
            if abs(pre - 1) > .01:
                im = cv2.resize(im, None, fx=pre, fy=pre, interpolation=cv2.INTER_CUBIC if pre > 1 else cv2.INTER_AREA)
            k, d = feat(im)
            good = [a for a, b in bf.knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
            s = np.float32([k[a.queryIdx].pt for a in good]) * 2
            t = np.float32([rk[a.trainIdx].pt for a in good]) * 2
            A, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=4,
                                                maxIters=20000, confidence=.999)
            # the scans are printed alike: a fit far from no change (or half a turn: stored the other
            # way) is a wrong one (Khazad-dum 065 2B: 22 matches, 78 px down); then the scan as it is
            turned = abs(abs(np.degrees(np.arctan2(A[1, 0], A[0, 0]))) - 180) < 5
            shift = np.hypot(A[0, 2] - (W - 1 if turned else 0), A[1, 2] - (H - 1 if turned else 0))
            if A is None or shift > 25 or abs(np.hypot(A[0, 0], A[1, 0]) - 1) > .01:
                print(f"  {stem(e)}: fit off ({shift:.0f} px), the scan as it is", flush=True)
                A = np.float32([[-1, 0, W - 1], [0, -1, H - 1]]) if turned else np.float32([[1, 0, 0], [0, 1, 0]])
                inl = np.zeros(1)
            A = (np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), LEVEL, 1), [0, 0, 1]]) @ np.vstack([A, [0, 0, 1]]))[:2]
            write(out, cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
            sc = np.hypot(A[0, 0], A[1, 0])
            rot = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
            rows.append((side, stem(e), int(inl.sum()), A[0, 2], A[1, 2], sc * pre, rot))
            print(f"aligned {side} {stem(e):28} inliers {int(inl.sum()):5} dx {A[0, 2]:7.1f} dy {A[1, 2]:7.1f}"
                  f" scale {sc * pre:.4f} rot {rot:+.2f}", flush=True)
    if rows:
        with open(WORK / "alignment.csv", "a", encoding="utf-8") as f:
            for r in rows:
                f.write(",".join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in r) + "\n")


def median(stack):
    N, H, W = stack.shape[:3]
    plain = np.empty((H, W, 3), np.float32)
    for y in range(0, H, 64):
        plain[y:y + 64] = np.median(stack[:, y:y + 64].astype(np.float32), 0)
    return plain


def medians():
    for side in "AB":
        es = [e for e in MANIFEST if e["side"] == side and not e["errata"]]
        stack = np.stack([read(aligned_path(e))[..., :3] for e in es])
        write(WORK / f"median_{side}.png", np.clip(median(stack), 0, 255).astype(np.uint8))
        print(f"median {side} from {len(es)} scans")


# ---------- templates ----------

# geometry, card upright (1927 x 1412), x0 y0 x1 y1; both sides alike except the tray (A) and shield (B)
TITLE_IN = (448, 123, 1800, 209)        # the title banner's light inside (rounded ends), on the median
SUB_IN = (630, 244, 1615, 286)          # the subtitle banner's (the scenario's name)
BOX_IN = (100, 805, 1830, 1262)         # the text box: text and flavour removed
BOX_PARCH = (112, 823, 1812, 1250)      # its parchment, inside the rim
STAGE = (235, 206, 84)                  # the stage disc's dark inside ("1A"), cx cy r (its ring: r 121)
DISC = (1703, 711, 64)                  # the scenario's set icon on its dark disc (its ring: r 86)
# side A: the other sets' icons on a dark tray left of the disc, as long as there are icons (none to
# five): the card's own, from its scan (alpha 0 in the template), the disc's ring excepted
TRAY_ZONE = (1120, 690, 1660, 803)
SHIELD = (234, 728, 62)                 # side B: quest points
CORE = {"A": [(405, 80, 1845, 236), (600, 236, 1635, 304), (90, 803, 1840, 1265)],
        "B": [(405, 80, 1845, 236), (600, 236, 1635, 304), (90, 803, 1840, 1265)]}
CORE_DISCS = {"A": [(235, 206, 124), (1703, 711, 90)], "B": [(235, 206, 124), (1703, 711, 90), (234, 728, 76)]}
FOOTER_TOP = 1275                       # the black footer band (bc.footer paints it)
EDGE_BAND = 80


def esq():
    import encounter_side_quests  # (its helpers: ink_mask, light_mask, parchment)
    return encounter_side_quests


def zone(shape, *rects):
    z = np.zeros(shape, bool)
    for x0, y0, x1, y1 in rects:
        z[y0:y1, x0:x1] = True
    return z


def disc(shape, cx, cy, r):
    z = np.zeros(shape, np.uint8)
    cv2.circle(z, (cx, cy), r, 1, -1)
    return z > 0


def box_of(cx, cy, r, pad=8):
    return cx - r - pad, cy - r - pad, cx + r + pad, cy + r + pad


def light_inside(plain, rect):
    """A banner's light inside (the median, its letters closed over), not its rim."""
    x0, y0, x1, y1 = rect
    lab = cv2.cvtColor(np.clip(plain[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    light = ((lab[..., 0] > 160) & (chroma < 18)).astype(np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(light)
    light = (lab_ == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cnt, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    light = cv2.drawContours(np.zeros_like(light), cnt, -1, 1, -1)
    return cv2.erode(light, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0


BANNER_INK = 165  # grey: darker than this on a banner's light inside is lettering (as campaign.py)


def banner_ink(img):
    """The large dark letters on a light banner: dark outright (the ground-relative test misses
    letters this size), or esq.ink_mask's."""
    g = cv2.GaussianBlur(cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    m = ((g < BANNER_INK) | esq().ink_mask(img)).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def rounded(rect, pad=0):
    """A banner's inside: its rectangle with round ends (radius half its height)."""
    x0, y0, x1, y1 = rect
    h, w = y1 - y0 + 2 * pad, x1 - x0 + 2 * pad
    m = np.zeros((h, w), np.uint8)
    r = h // 2
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 1, -1)
    cv2.circle(m, (r, r), r, 1, -1)
    cv2.circle(m, (w - 1 - r, r), r, 1, -1)
    return m > 0


def clean_banner(stack, base, rect):
    """A banner's light inside without its lettering: per pixel the median of the scans free of it;
    where fewer than a third are (the middle, lettered on nearly every card), row by row the straight line
    between the clean pixels either side (the inside is plain, shaded top to bottom)."""
    pad = 3
    x0, y0, x1, y1 = rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad
    inside = rounded(rect, pad)
    s = stack[:, y0:y1, x0:x1].astype(np.float32)
    m = np.stack([banner_ink(im) for im in stack[:, y0:y1, x0:x1]]) | ~inside[None]
    s[m] = np.nan
    clean = np.nanmedian(s, axis=0)
    known = ((~np.isnan(s[..., 0])).sum(0) >= max(3, len(stack) // 3)) & inside  # fewer: blotchy
    out = base[y0:y1, x0:x1].copy()
    xs = np.arange(x1 - x0)
    for y in range(y1 - y0):
        row = inside[y]
        k = known[y] & row
        if k.sum() < 2:
            continue
        for c in range(3):
            v = np.interp(xs, xs[k], clean[y, k, c])
            out[y, row, c] = np.where(k[row], clean[y, row, c], v[row])
    filled = inside & ~known
    sm = cv2.GaussianBlur(out, (0, 0), 2)
    out[filled] = sm[filled]
    base[y0:y1, x0:x1] = out
    print(f"  banner {rect}: {int(filled.sum())} px filled across")


def dark_inside(plain, rect, where):
    """The dark ground of a disc / tray / shield (the median), within where."""
    x0, y0, x1, y1 = rect
    g = cv2.cvtColor(np.clip(plain[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return where & (cv2.GaussianBlur(g, (0, 0), 3) < 90)


def clean_median(stack, plain, base, rect, where, mask_fn):
    """A zone without its print: per pixel the median of the scans free of it; where fewer than 3
    are, filled from around."""
    x0, y0, x1, y1 = rect
    m = np.stack([mask_fn(s[y0:y1, x0:x1]) for s in stack])
    s = stack[:, y0:y1, x0:x1].astype(np.float32)
    s[m] = np.nan
    clean = np.nanmedian(s, axis=0)
    few = (~np.isnan(s[..., 0])).sum(0) < 3
    hole = np.isnan(clean[..., 0]) | few
    have = ~hole
    for sigma in (4, 10, 25, 60):
        w = cv2.GaussianBlur(have.astype(np.float32), (0, 0), sigma)
        v = cv2.GaussianBlur(np.where(have[..., None], np.nan_to_num(clean), 0), (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
        take = hole & (w > 0.15)
        clean[take] = v[take]
        hole &= ~take
        have |= take
    clean[hole] = plain[y0:y1, x0:x1][hole]
    base[y0:y1, x0:x1] = np.where(where[..., None], clean, plain[y0:y1, x0:x1])
    print(f"  zone {rect}: {int(few[where].sum())} px with < 3 clean scans")


def clean_parchment(stack, plain, base, rect, where, mask_fn):
    """Light parchment (text box) without its print: esq.parchment of the scans free of it there."""
    x0, y0, x1, y1 = rect
    m = np.stack([mask_fn(s[y0:y1, x0:x1]) for s in stack])
    clean = esq().parchment(stack[:, y0:y1, x0:x1], ~m & where)
    wz = cv2.GaussianBlur(where.astype(np.float32), (0, 0), 1.5) * where
    base[y0:y1, x0:x1] = wz[..., None] * clean + (1 - wz[..., None]) * plain[y0:y1, x0:x1]
    print(f"  zone {rect}: {int((m & where).sum(0).max())} scans with print at most")


def edge_ornaments(plain_zone, where):
    """The frame's ornaments reaching over the box's edge (dark in the median, hanging on the edge)."""
    h, w = where.shape
    edge = np.zeros((h, w), bool)
    edge[:EDGE_BAND], edge[-EDGE_BAND:], edge[:, :EDGE_BAND], edge[:, -EDGE_BAND:] = True, True, True, True
    g = cv2.cvtColor(np.clip(plain_zone, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    orn = (g < 140) & edge
    n, lab = cv2.connectedComponents(orn.astype(np.uint8))
    touch = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    orn = np.isin(lab, touch[touch > 0])
    return cv2.dilate(orn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def art_mask(stack, side):
    """255 where the card's own art shows (the scans disagree with their median), 0 frame
    (as encounter_side_quests.art_mask; data/frame_marks/quest_<side>.png and quest_<side>_art.png,
    white, overrule it)."""
    import art_masks as am
    grey = np.stack([cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in stack]).astype(np.float32)
    med = np.median(grey, 0)
    ref = slice(1250, 1262)  # the text box frame's bottom bar
    total = sum(am.disagreement(c, med, ref=ref) for c in grey) / len(grey)
    fine = sum(am.disagreement(c, med, am.FINE_WIN, ref=ref) for c in grey) / len(grey)
    mask = (cv2.GaussianBlur(total, (0, 0), 2) > am.ART_SCORE).astype(np.uint8) * 255
    fine = cv2.GaussianBlur(fine, (0, 0), 1)
    band = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * am.EDGE_BAND + 1,) * 2)) > 0
    mask[band & (fine > am.FINE_SCORE)] = 255
    mask[zone(mask.shape, *CORE[side])] = 0
    for cx, cy, r in CORE_DISCS[side]:
        mask[disc(mask.shape, cx, cy, r)] = 0
    mask[FOOTER_TOP:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = am.fill_enclosed(mask, 60000)
    mask = 255 - am.fill_enclosed(255 - mask, 2500)
    if side == "A":
        mask[zone(mask.shape, TRAY_ZONE) & ~disc(mask.shape, DISC[0], DISC[1], 90)] = 255
    for name, v in ((f"quest_{side}", 0), (f"quest_{side}_art", 255)):
        p = DATA / "frame_marks" / f"{name}.png"
        if p.exists():
            mask[cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0] = v
    write(WORK / f"quest_{side}_art.png", mask)
    return mask


MAX_SCANS = 120  # scans per side in a template (memory); spread over the sets


def make_template(side):
    es = [e for e in MANIFEST if e["side"] == side and not e["errata"]]
    es = es[::max(1, len(es) // MAX_SCANS)][:MAX_SCANS]
    stack = np.stack([read(aligned_path(e))[..., :3] for e in es])
    plain = median(stack)
    base = plain.copy()
    H, W = plain.shape[:2]
    E = esq()
    for rect in (TITLE_IN, SUB_IN):
        clean_banner(stack, base, rect)
    x0, y0, x1, y1 = BOX_IN
    where = zone((H, W), BOX_PARCH)[y0:y1, x0:x1]
    where &= ~edge_ornaments(plain[y0:y1, x0:x1], where)
    clean_parchment(stack, plain, base, BOX_IN, where, E.ink_mask)
    dark = [(STAGE, False), (DISC, False)] + ([(SHIELD, True)] if side == "B" else [])
    for (cx, cy, r), warm in dark:
        rect = box_of(cx, cy, r)
        d_in = disc((H, W), cx, cy, r - 3)[rect[1]:rect[3], rect[0]:rect[2]]
        clean_median(stack, plain, base, rect, d_in, lambda im, d_in=d_in, warm=warm: E.light_mask(im, d_in, warm))
    alpha = 1 - art_mask(stack, side).astype(np.float32) / 255
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    write(WORK / f"quest_{side}.png", np.dstack([np.clip(base, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)]))
    print(f"template {side} from {len(es)} scans")


# ---------- build ----------

SET_SCALE = 0.86                        # the set icons (out/encounter/seticons, disc r 74) onto this r 64 disc
TITLE_CX, TITLE_BASE, TITLE_CAP, TITLE_MAX_W = 1125, 192, 52, 1250
SUB_CX, SUB_BASE, SUB_CAP, SUB_MAX_W = 1115, 280, 26, 900
TEXT_X0, TEXT_X1, TEXT_TOP, TEXT_BOTTOM = 166, 1765, 814, 1240
SIZE_MAX, SIZE_MIN = 51, 26
FOOTER = dict(FOOTER_TOP=FOOTER_TOP, FOOTER_BASELINE=1306, FOOTER_SIZE=25, FOOTER_LEFT=245, FOOTER_RIGHT=1760,
              FOOTER_NUMBER_X=None, CARD_EDGE=(62, 55, 1858, 1341))  # 1796 x 1286: 88 x 63 mm
FIXES = {  # the text against the scans: (code, side) -> [(field, wrong, right)]
    ("KD-071", "B"): [("text", "Heading DOwn", "Heading Down")],
    ("THOtD-069", "B"): [("text", "ready and unconscious", "ready an unconscious")],
    ("TMk-026", "A"): [("flavor", "the might Mumakil", "the mighty M\u00fbmakil")],
    ("TCoC-150", "B"): [("text", "Captain Sahír is indestructible", "Captain Sahír gains indestructible"),
                        ("text", "the Corsair's treacherous", "the Corsairs' treacherous")],
}
# side A of a stage shared by several cards (one scan, the manifest's shared_a): it prints "???" as its
# number and is saved for each of those cards as well, a copy each (user: Core Set 3A "A Chosen Path",
# then "do the same for all of them": Khazad-dum, Foundations of Stone, Nin-in-Eilph, Mount Gundabad)
SHARED_A_NUMBER = "???"
# after the markup (build_encounter.hob_text bolds every "... from the game" sentence)
AFTER = {("KD-075", "B"): [("text", "<b>If the card is a treachery card, the discarding player is eliminated from the game.</b>",
                            "If the card is a treachery card, the discarding player is eliminated from the game.")]}
# rule paragraphs the cards print bold (scans: Goblin Patrol, Rescue Tiny, Traveling North, Escape from
# Mount Gram's stages ...): about defeating, bypassing or advancing past the stage, or winning. Not
# "cannot advance" (The Hobbit 077 prints "Players cannot advance from this stage unless ..." plain)
BOLD_RULE = re.compile(r"cannot be defeated|bypass|(?:win|won) the game|advance to the next stage|immediately advance",
                       re.I)


def bold_rules(text):
    """Bold a paragraph that is a rule of the stage (BOLD_RULE), not one that starts with a label
    ("Forced:"); a parenthesis in it bold italic (Goblin Patrol: "(Players can also advance ...)")."""
    out = []
    for para in text.split("\n"):
        if BOLD_RULE.search(para) and not para.lstrip().startswith("<b>") and "<b>" not in para:
            parts = re.split(r"(\([^)]*\)\.?)", para)
            para = "".join(f"<b><i>{x}</i></b>" if x.startswith("(") else f"<b>{x}</b>" if x.strip() else x
                           for x in parts)
        out.append(para)
    return "\n".join(out)


def card_names():
    """Encounter and quest card names of two words or more, longest first: in the text their words are
    names, not traits ("The Lonely Mountain", not the Mountain trait)."""
    names = {c["name"] for f in ("encounter_cards.json", "quest_cards.json")
             for c in json.loads((DATA / f).read_text(encoding="utf-8"))}
    return sorted((n for n in names if len(n.split()) > 1), key=len, reverse=True)


NOT_NAME = {"The", "A", "An", "Each", "Every", "Any", "If", "When", "While", "Then", "Add", "Search", "Put", "Set",
            "Make", "Shuffle", "Reveal", "Discard", "Remove", "Attach", "Place", "Return", "Choose"}


def name_traits(text, trait_rx):
    """A trait word that is part of a place's or card's name stays plain (~): right after another
    capitalised word ("Morgul Vale", not at a sentence's start), right before one, or before "of" and a
    name ("Bridge of Khazad-dum")."""
    out, last = [], 0
    for m in trait_rx.finditer(text):
        before = re.search(r"([A-Z][\w'\u00C0-\u017F-]*) $", text[:m.start()])
        named = (before and before[1] not in NOT_NAME and not re.search(r"(^|[.!?:>\n]\s*)$", text[:before.start()])) \
            or re.match(r" of (the )?[A-Z]| [A-Z][a-z]", text[m.end():])
        if named:
            out.append(text[last:m.start()] + "~" + m.group(0).replace(" ", " ~"))
            last = m.end()
    return "".join(out) + text[last:]


def keep_names(text, names):
    for n in names:
        if n in text:
            text = re.sub(r"(?<![\w~])" + re.escape(n) + r"(?!\w)",
                          lambda m: " ".join("~" + w if w[:1].isupper() and not w.startswith("~") else w
                                             for w in m.group(0).split(" ")), text)
    return text
TURN_BACK = {"A": cv2.ROTATE_90_COUNTERCLOCKWISE, "B": cv2.ROTATE_90_CLOCKWISE}
TURN_OTHER = {"A": cv2.ROTATE_90_CLOCKWISE, "B": cv2.ROTATE_90_COUNTERCLOCKWISE}


def stored_other_way():
    """Scans stored turned the other way (the C stages' side A: Flight of the Stormcaller, Race Across
    Harad): their alignment turned them by 180 degrees. The card goes out as its scan is stored."""
    other = set()
    for line in (WORK / "alignment.csv").read_text(encoding="utf-8").splitlines():
        f = line.split(",")
        other.discard((f[0], f[1]))
        if abs(float(f[6])) > 90:
            other.add((f[0], f[1]))
    return other


def scan_light(img, scan, where):
    """The scan's light print (stage lettering, tray icons) within where, onto the card."""
    g = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ground = np.percentile(g[where], 40)
    m = np.clip((g - ground - 10) / 40, 0, 1) * where
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)[..., None]
    img[:] = img * (1 - m) + scan.astype(np.float32) * m


RAISE_FROM, RAISE_CUT = 600, 900  # the rows moved up on a taller box: its top bar, shield and disc


def box_raise(scan, tpl):
    """How much higher the scan's text box starts than the template's (px): a few cards print a taller
    box (Khazad-dum 065, 075, 076 2B: 83 px), the shield and set disc above it raised with it."""
    band = cv2.cvtColor(tpl[780:830, 300:1400, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.cvtColor(scan[480:880, 300:1400], cv2.COLOR_BGR2GRAY).astype(np.float32)
    r = cv2.matchTemplate(g, band, cv2.TM_CCOEFF_NORMED)[:, 0]
    d = 780 - (480 + int(np.argmax(r)))
    return d if d > 20 and r.max() > .6 else 0


def raised(tpl, d):
    """The template with its box top, shield and disc d px higher; the parchment below repeated."""
    t = tpl.copy()
    t[RAISE_FROM - d:RAISE_CUT - d] = tpl[RAISE_FROM:RAISE_CUT]
    t[RAISE_CUT - d:RAISE_CUT] = tpl[RAISE_CUT:RAISE_CUT + d]
    return t


BANNER_ZONE = (370, 0, 1927, 335)  # the title and subtitle banners, one printed piece; the stage disc left of it
BANNER_FEATHER = 12


def banner_fit(scan, tpl):
    """On some prints (about 1 in 5) the banner piece sits turned against the rest of the frame (up to
    8 px at its right end; user: "a double edge"). The template's banner -> the scan's, as a 2x3
    matrix (rotation and shift), measured on the banners' metal edges; None if no reliable fit."""
    x0, y0, x1, y1 = BANNER_ZONE
    t = cv2.cvtColor(tpl[y0:y1, x0:x1, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    s = cv2.cvtColor(scan[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = (tpl[y0:y1, x0:x1, 3] > 230).astype(np.uint8)
    for rect in (TITLE_IN, SUB_IN):  # the light insides: their lettering differs per card
        rx0, ry0, rx1, ry1 = rect
        m[max(ry0 - y0 + 6, 0):ry1 - y0 - 6, max(rx0 - x0 + 10, 0):rx1 - x0 - 10] = 0
    m[disc((y1 - y0, x1 - x0), STAGE[0] - x0, STAGE[1] - y0, 130)] = 0
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(t, s, W, cv2.MOTION_EUCLIDEAN,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), m, 5)
    except cv2.error:
        return None
    W[:, 2] += [x0, y0] - W[:, :2] @ [x0, y0]  # the zone's coordinates -> the card's
    ends = np.array([[TITLE_IN[0], 165, 1], [TITLE_IN[2], 165, 1]], np.float32)
    moved = np.abs(ends @ W.T - ends[:, :2]).max()
    if cc < .5 or moved > 15:
        return None
    return W if moved > .75 else None


def scan_to_banner(scan, W):
    """The scan with its banner piece moved back by W onto the template's (fixed) banner; feathered into
    the rest at the zone's edge. The template never moves: every card's frame sits in one place (user)."""
    H, Wd = scan.shape[:2]
    moved = cv2.warpAffine(scan, W, (Wd, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    k = zone((H, Wd), BANNER_ZONE).astype(np.float32)
    k[disc((H, Wd), STAGE[0], STAGE[1], 124)] = 0
    k = cv2.GaussianBlur(k, (0, 0), BANNER_FEATHER / 2)
    k[: BANNER_ZONE[3] - BANNER_FEATHER, BANNER_ZONE[0] + 60:] = 1  # wholly inside: no blur at the card's top
    k[disc((H, Wd), STAGE[0], STAGE[1], 124)] = 0
    k = k[..., None]
    return (moved.astype(np.float32) * k + scan.astype(np.float32) * (1 - k)).round().clip(0, 255).astype(np.uint8)


def build(card, side, scan, be, bc):
    import titletype
    global SHIELD, DISC, TEXT_TOP
    tpl = read(WORK / f"quest_{side}.png")
    W = banner_fit(scan, tpl)
    if W is not None:  # the scan's banner area onto the template's, so its own banner edge hides under it
        scan = scan_to_banner(scan, W)
        print(f"  scan's banner turned back {np.degrees(np.arctan2(W[1, 0], W[0, 0])):+.2f} deg,"
              f" moved {W[0, 2]:+.1f} {W[1, 2]:+.1f}", flush=True)
    d = box_raise(scan, tpl)
    saved_geo = SHIELD, DISC, TEXT_TOP
    if d:
        print(f"  text box {d} px taller", flush=True)
        tpl = raised(tpl, d)
        SHIELD, DISC, TEXT_TOP = (SHIELD[0], SHIELD[1] - d, SHIELD[2]), (DISC[0], DISC[1] - d, DISC[2]), TEXT_TOP - d
    try:
        return compose(card, side, scan, be, bc, tpl, titletype)
    finally:
        SHIELD, DISC, TEXT_TOP = saved_geo


def compose(card, side, scan, be, bc, tpl, titletype):
    a = tpl[..., 3].astype(np.float32) / 255
    a = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bc.ART_OVERLAP + 1,) * 2))
    a = cv2.GaussianBlur(a, (0, 0), bc.ART_FADE)[..., None]
    img = tpl[..., :3].astype(np.float32) * a + scan.astype(np.float32) * (1 - a)
    H, W = img.shape[:2]

    scan_light(img, scan, disc((H, W), STAGE[0], STAGE[1], STAGE[2] - 3))
    if side == "B" and card.get("quest_points") is not None and card["quest_points"] < 254:  # 254/255: X / "-"
        be.scan_digits(img, scan, SHIELD[0], SHIELD[1], SHIELD[2] - 4, SHIELD[2] - 4)
    elif side == "B":  # no number ("-": The City of Corsairs 4B, a dim grey): the shield's inside as scanned
        m = cv2.GaussianBlur(disc((H, W), SHIELD[0], SHIELD[1], SHIELD[2] - 4).astype(np.float32), (0, 0), 1.5)[..., None]
        img[:] = img * (1 - m) + scan.astype(np.float32) * m
    key = re.sub(r"[^A-Za-z0-9]+", "_", card.get("encounter_set") or "").strip("_")
    p = be.ENC / "seticons" / f"{key}.png"
    icon = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
    cx, cy, r = DISC
    if icon is None or (icon > 127).mean() < 0.02:
        print(f"  set icon {card.get('encounter_set')!r}: taken from the scan")
        scan_light(img, scan, disc((H, W), cx, cy, r - 3))
    else:
        n = round(icon.shape[0] * SET_SCALE)
        ia = cv2.resize(icon, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
        y0, x0 = cy - n // 2, cx - n // 2
        img[y0:y0 + n, x0:x0 + n] = img[y0:y0 + n, x0:x0 + n] * (1 - ia) + be.ICON_WHITE * ia

    mask = np.zeros((H, W), np.float32)
    for text, cx_, base_, cap, max_w in ((card["name"], TITLE_CX, TITLE_BASE, TITLE_CAP, TITLE_MAX_W),
                                         ((card.get("subtitle") or "").upper(), SUB_CX, SUB_BASE, SUB_CAP, SUB_MAX_W)):
        if not text:
            continue
        t, base = titletype.render(text, cap, bc.FONT_DIR)
        if t.shape[1] > max_w:
            t = cv2.resize(t, (max_w, t.shape[0]), interpolation=cv2.INTER_AREA)
        ty, tx = base_ - base, int(round(cx_ - t.shape[1] / 2))
        h, w = t.shape
        mask[ty:ty + h, tx:tx + w] = np.maximum(mask[ty:ty + h, tx:tx + w], t)

    flead, bc.FLAVOR_LEAD = bc.FLAVOR_LEAD, bc.LEAD
    try:
        for size in range(SIZE_MAX, SIZE_MIN - 1, -1):
            bc.TEXT_BOX["quest"] = (TEXT_X0, TEXT_X1, TEXT_TOP, TEXT_BOTTOM)
            fl, y = bc.layout_text(dict(card, traits=None, text="", victory=None), "quest", round(size / bc.FLAVOR_SCALE)) \
                if (card.get("flavor") or "").strip() else ([], TEXT_TOP + size * (0.5 / bc.FLAVOR_SCALE - 0.35))
            bc.TEXT_BOX["quest"] = (TEXT_X0, TEXT_X1, int(round(y + size * 0.35)), TEXT_BOTTOM)
            tx_, end = bc.layout_text(dict(card, traits=None, flavor=""), "quest", size)
            if end <= TEXT_BOTTOM:
                break
    finally:
        bc.FLAVOR_LEAD = flead
    pm = Image.fromarray((mask * 255).astype(np.uint8))
    for lines, sz in fl + tx_:
        bc.draw_tokens(pm, lines, sz)
    ink = np.array(pm, np.float32)[..., None] / 255
    img = img * (1 - ink) + np.array(bc.INK[::-1], np.float32) * ink

    saved = {k: getattr(bc, k) for k in FOOTER}
    for k, v in FOOTER.items():
        setattr(bc, k, v)
    try:
        img = bc.rebleed(img)
        bc.footer(img, card)
    finally:
        for k, v in saved.items():
            setattr(bc, k, v)
    return img.clip(0, 255).astype(np.uint8), size


def build_all():
    saved = sys.argv
    sys.argv = [saved[0], str(OUT), str(DATA)]  # build_cards reads OUT and DATA from them
    try:
        import build_cards as bc
        import build_encounter as be
    finally:
        sys.argv = saved
    texts = json.loads((DATA / "quest_text.json").read_text(encoding="utf-8"))
    hob = {q["code"]: q for q in json.loads((DATA / "quest_cards.json").read_text(encoding="utf-8"))}
    other = stored_other_way()
    names = card_names()
    copies = {}  # a shared side A's scan -> the other cards that share it
    for x in json.loads((DATA / "quest_manifest.json").read_text(encoding="utf-8")):
        if x["shared_a"]:
            copies.setdefault(x["shared_a"], []).append(x["code"])
    side_only = next((f.split("=", 1)[1] for f in FLAGS if f.startswith("--side=")), None)
    flat = next((Path(f.split("=", 1)[1]) for f in FLAGS if f.startswith("--flat=")), None)
    for e in MANIFEST:
        if side_only and e["side"] != side_only:
            continue
        t = texts[e["code"]]
        sd = dict(t[e["side"]])
        q = hob.get(e["code"]) or next(hob[x["code"]] for x in json.loads((DATA / "quest_manifest.json").read_text(
            encoding="utf-8")) if x["path"] == e["shared_a"])
        card = dict(code=e["code"], name=sd["title"], subtitle=t["scenario"] or q.get("encounter_set"),
                    text=sd["text"], flavor=sd["flavor"], quest_points=sd["quest_points"],
                    encounter_set=q.get("encounter_set"), illustrator=q.get("illustrator"),
                    pack_name=q["pack_name"], victory=q.get("victory") if e["side"] == "B" else None,
                    position=SHARED_A_NUMBER if e["side"] == "A" and copies.get(e["path"])
                    else int(re.sub(r"\D", "", e["code"].split("-")[1])))
        for field, bad, good in FIXES.get((e["code"], e["side"]), []):
            assert bad in card[field], f"{e['code']} {e['side']}: fix no longer matches: {bad}"
            card[field] = card[field].replace(bad, good)
        # "Search the encounter deck": the verb, not the Search trait (~ keeps a word plain); card names
        card["text"] = re.sub(r"(?<![~\w])Search (the|for)\b", r"~Search \1", card["text"])
        card["text"] = bold_rules(name_traits(keep_names(card["text"], names), be.TRAIT_RX))
        card["text"] = be.hob_text(card["text"], card["name"])
        card["flavor"] = be.hob_text(card["flavor"], traits=False)
        for field, bad, good in AFTER.get((e["code"], e["side"]), []):
            assert bad in card[field], f"{e['code']} {e['side']}: fix no longer matches: {bad}"
            card[field] = card[field].replace(bad, good)
        card["pack_code"] = be.rdb_pack(card)
        scan = read(aligned_path(e))[..., :3]
        img, size = build(card, e["side"], scan, be, bc)
        img = cv2.rotate(img, (TURN_OTHER if (e["side"], stem(e)) in other else TURN_BACK)[e["side"]])
        rel = Path(e["path"]).relative_to(bc.ROOT).with_suffix("")
        saves = [(stem(e), rel)]
        if e["side"] == "A":
            for other_code in copies.get(e["path"], []):  # "121 - 3A - ..." -> "122 - 3A - ..."
                num, onum = e["code"].split("-")[1], other_code.split("-")[1]
                saves.append((stem(e).replace(e["code"], other_code), rel.with_name(rel.name.replace(num, onum, 1))))
        for st, r in saves:
            for sub, opts in bc.FORMATS.items():
                out = flat / f"{st} - {r.name}.{sub}" if flat else bc.card_path(r, sub)
                out.parent.mkdir(parents=True, exist_ok=True)
                bc.save(out, img, **opts)
        print(f"{stem(e):34} text {size}px", flush=True)


def main():
    align()
    if "--median" in FLAGS:
        medians()
    if "--templates" in FLAGS:
        for side in "AB":
            make_template(side)
        import final_masks; final_masks.apply(["quest A", "quest B"])  # the hand-finished masks, once there are
    if "--build" in FLAGS:
        build_all()


if __name__ == "__main__":
    main()
