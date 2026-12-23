"""Templates for the Lord of the Rings saga's objectives in the burden frame (7 cards: Gandalf's
Delay, Overcome by Grief, Grievous Wound, A Heavy Burden, Overcome by Fear, and The One Ring twice).

They have the objective's title and scenario bars on top (about 50 px higher than the objectives'
own), the burdens' BURDEN banner, chains, text box and set disc below, and OBJECTIVE at the foot.
Two templates, in the objective layout's coordinates:
- objective-burden: the bars from these scans, their lettering taken out; the rest from the burden
  template (out/treasures/burden.png), its TREACHERY plate swapped for these scans' OBJECTIVE.
- objective-ring: the same, but the top is the scan's own (The One Ring's gold title bar, no
  scenario bar).
Their scans are aligned on the burden frame (out/treasures/aligned/saga_objective), then moved into
the objective layout's coordinates (out/encounter/aligned/<layout>/).

Run: python saga_objectives.py <out> <data>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import treasures_other as to  # (its build only runs as a script)
import build_encounter as be
from cards import CARDS, ENCOUNTER_MANIFEST, file_stem, layout_of

bc, ct = be.bc, to.ct
ENC = be.ENC
SAGA = ("objective-burden", "objective-ring")
BLEND = 250                      # the bars' alignment blends into the rest's over this many rows
TOP = 430                        # above this: the title bars (the objective's), below: the burden frame
TITLE_BAR_IN = (238, 120, 1362, 230)   # x0 y0 x1 y1: inside of the title bar, lettering removed
SCEN_BAR_IN = (240, 262, 1360, 320)    # inside of the scenario bar
BARS, BARS_R = (160, 74, 1440, 332), 16  # the bars' outline (x0 y0 x1 y1, corner radius)
LETTERS = (300, 1300)                  # x: where the bars' lettering may be
COLUMN_END = 1090                      # the burden's title column ends above here (its foot ornaments: below)
DISC = (1315, 1082, 106)               # the set disc with its ring: x, y, r
BOX = (155, 1195, 1415, 2000)          # the text box with its copper frame: x0 y0 x1 y1
BOX_IN = (178, 1212, 1392, 1990)       # its parchment (the plate and chains in it stay as printed)
DISC_IN = (1315, 1082, 68)             # the set disc's dark inside: x, y, r
BANNER_X0, BANNER_X1 = 400, 1180       # the BURDEN banner (the burden template's mask): x from, to
FOOT = 2000                            # the footer band: the burden template's
KEEP = [(178, 1212, 600, 1345), (980, 1212, 1392, 1345), (320, 1835, 1250, 1990)]  # chains, plate
RING_BOX = (160, 1228, 1405, 2000)     # The One Ring's box with its gold edge: x0 y0 x1 y1
RING_TEXT = (195, 1255, 1372, 1885)    # its text (above the OBJECTIVE plate)
LOW_FROM = "TFotW-016"                 # the scan the lower half is taken from (Overcome by Fear: the least text)


def entries():
    return [e for e in ENCOUNTER_MANIFEST if layout_of(CARDS[e["code"]]) in SAGA and not e["errata"]]


def to_objective():
    """Burden-frame (treachery layout) coordinates -> the objective layout's."""
    return (np.linalg.inv(bc.master_matrix("objective")) @ bc.master_matrix("treachery"))[:2].astype(np.float32)


def warp(img, M, flags=cv2.INTER_LANCZOS4):
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def align():
    es = entries()
    ref = ct.read(next(p for p in to.burden_scans()[0] if "Poisoned" in p))[..., :3]
    out = bc.OUT / "treasures" / "aligned" / "saga_objective"
    out.mkdir(parents=True, exist_ok=True)
    files = to.align_to(ref, [e["path"] for e in es], out)
    M = to_objective()
    scans = {}
    for e, f in zip(es, files):
        im = warp(ct.read(f)[..., :3], M)
        layout = layout_of(CARDS[e["code"]])
        d = ENC / "aligned" / layout
        d.mkdir(parents=True, exist_ok=True)
        ct.write(d / (file_stem(e) + ".png"), im)
        scans[e["code"]] = (layout, im)
    return scans


def align_top(ref, im):
    """The top of one scan onto the reference's (its bars: the burden alignment holds the foot)."""
    sift = cv2.SIFT_create(nfeatures=4000)
    g = lambda x: cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(x[:TOP], cv2.COLOR_BGR2GRAY))
    rk, rd = sift.detectAndCompute(g(ref), None)
    k, d = sift.detectAndCompute(g(im), None)
    good = [a for a, b in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
    s = np.float32([k[a.queryIdx].pt for a in good])
    t = np.float32([rk[a.trainIdx].pt for a in good])
    A, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=20000)
    return warp(im, A.astype(np.float32))


def ink(img):
    """Dark lettering on the light bar: darker than its row's tone."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    along = cv2.blur(g, (201, 1))
    m = g < along - 18
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0


def clean_bar(stack, zone):
    """A bar's inside without lettering: per pixel the median of the scans without ink there, each
    scan's tone matched first; holes filled along the rows (the bar shades from top to bottom)."""
    x0, y0, x1, y1 = zone
    s = stack[:, y0:y1, x0:x1].astype(np.float32)
    m = np.stack([ink(x.astype(np.uint8)) for x in stack[:, y0:y1, x0:x1]])
    ends = np.concatenate([s[:, :, :50], s[:, :, -50:]], axis=2).reshape(len(s), -1, 3)
    tone = np.median(ends, axis=1)
    s += (tone[0] - tone)[:, None, None, :]
    s[m] = np.nan
    clean = np.nanmedian(s, axis=0)
    hole = (~np.isnan(s[..., 0])).sum(0) < 2
    for sx in (15, 40, 120, 400):
        have = (~hole).astype(np.float32)
        w = cv2.GaussianBlur(have, (0, 0), sigmaX=sx, sigmaY=0.8)
        v = cv2.GaussianBlur(np.nan_to_num(clean) * have[..., None], (0, 0), sigmaX=sx, sigmaY=0.8) \
            / np.maximum(w, 1e-6)[..., None]
        take = hole & (w > 0.1)
        clean[take] = v[take]
        hole &= ~take
    clean[hole] = np.nanmedian(s, axis=0)[hole] if False else np.median(stack[:, y0:y1, x0:x1], 0)[hole]
    return clean


def text_ink(img):
    """Text on the parchment: clearly darker than the parchment around it."""
    g = img.astype(np.float32).mean(2)
    m = g < cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 41).astype(np.float32) - 35
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def align_part(ref, im, y0, y1):
    """One scan onto the reference by the features between rows y0 and y1."""
    sift = cv2.SIFT_create(nfeatures=6000)
    g = lambda x: cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(x[y0:y1], cv2.COLOR_BGR2GRAY))
    rk, rd = sift.detectAndCompute(g(ref), None)
    k, d = sift.detectAndCompute(g(im), None)
    good = [a for a, b in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
    s = np.float32([k[a.queryIdx].pt for a in good]) + [0, y0]
    t = np.float32([rk[a.trainIdx].pt for a in good]) + [0, y0]
    A, _ = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=20000)
    return warp(im, A.astype(np.float32))


def box_parchment(ref, others, zone):
    """The reference scan's text box without its text: where it has ink, the other scans' parchment
    (free of ink there, tone matched); print on (nearly) all of them (chains, the plate) stays; what
    is left LaMa fills."""
    import lama
    x0, y0, x1, y1 = zone
    r = ref[y0:y1, x0:x1].astype(np.float32)
    o = np.stack([x[y0:y1, x0:x1] for x in others]).astype(np.float32)
    mr = text_ink(r)
    mo = np.stack([text_ink(x) for x in o])
    same = np.stack([np.abs(x - r).mean(2) < 30 for x in o])  # (chains, the plate: alike on all)
    lasting = mr & ((mo & same).sum(0) >= len(o) - 1)
    free = ~mr
    tone_r = np.median(r[free], axis=0)
    for i in range(len(o)):
        o[i] += tone_r - np.median(o[i][~mo[i]], axis=0)
    o[mo] = np.nan
    fill = np.nanmedian(o, axis=0)
    need = mr & ~lasting
    for a0, b0, a1, b1 in KEEP:  # the chains and the plate: as printed (the text never reaches them)
        need[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = False
    have = need & ~np.isnan(fill[..., 0])
    out = r.copy()
    w = cv2.GaussianBlur(need.astype(np.float32), (0, 0), 1.5)[..., None]
    out = np.where(have[..., None], w * np.nan_to_num(fill) + (1 - w) * r, r)
    left = (need & ~have).astype(np.uint8)
    if left.any():
        left = cv2.dilate(left, np.ones((5, 5), np.uint8))
        out = lama.fill(np.clip(out, 0, 255).astype(np.uint8), left * 255).astype(np.float32) * (left[..., None] > 0) \
            + out * (left[..., None] == 0)
    print(f"  text box: {int(need.sum())} px of text, {int(have.sum())} from the other scans, "
          f"{int(left.sum())} by LaMa; {int(lasting.sum())} px printed on all")
    return out


def ring_template(scans, b_alpha):
    """The One Ring: a gold-edged box of its own (no chains, banner or disc), from its scan, the text
    painted out (both copies print the same text); above the box the scan's own."""
    import lama
    ref = next(im for lay, im in scans.values() if lay == "objective-ring")
    x0, y0, x1, y1 = RING_TEXT
    patch = np.ascontiguousarray(ref[y0:y1, x0:x1])
    m = text_ink(patch.astype(np.float32)).astype(np.uint8)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    clean = lama.fill(patch, m * 255).astype(np.float32)
    base = ref.astype(np.float32)
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)[..., None]
    base[y0:y1, x0:x1] = w * clean + (1 - w) * base[y0:y1, x0:x1]
    alpha = np.zeros(base.shape[:2], np.float32)
    x0, y0, x1, y1 = RING_BOX
    alpha[y0:y1, x0:x1] = 1
    alpha[FOOT:] = b_alpha[FOOT:]
    base[FOOT:] = cv2.imread(str(bc.OUT / "treasures" / "burden.png"))[FOOT:]  # (footer: the build writes it)
    print(f"  The One Ring: {int(m.sum())} px of text painted out")
    return base, cv2.GaussianBlur(alpha, (0, 0), 1.0)


def make_templates(scans):
    M = to_objective()
    burden = warp(cv2.imread(str(bc.OUT / "treasures" / "burden.png"), cv2.IMREAD_UNCHANGED), M)
    b_alpha = burden[..., 3].astype(np.float32) / 255
    # (the five with a scenario bar: The One Ring's scans hold too few features for a sharp alignment)
    five = {k: im for k, (lay, im) in scans.items() if lay == "objective-burden"}
    ref = five[LOW_FROM]
    base = ref.astype(np.float32)

    # the text box: their own frame (copper rails, jewelled corners, the arched OBJECTIVE plate), from
    # one scan, its text taken out
    others = [align_part(ref, im, COLUMN_END, FOOT) for k, im in five.items() if k != LOW_FROM]
    x0, y0, x1, y1 = BOX_IN
    base[y0:y1, x0:x1] = box_parchment(ref, others, BOX_IN)
    # the set disc: the scan's, its icon painted out (the build draws the card's own)
    cx, cy, r = DISC_IN
    icon = np.zeros(base.shape[:2], np.uint8)
    cv2.circle(icon, (cx, cy), r, 1, -1)
    icon &= (base.mean(2) > 80).astype(np.uint8)
    icon = cv2.dilate(icon, np.ones((7, 7), np.uint8))
    base = cv2.inpaint(np.clip(base, 0, 255).astype(np.uint8), icon * 255, 9, cv2.INPAINT_TELEA).astype(np.float32)

    # alpha: the box, the BURDEN banner, chains and disc (the burden template's hand mask there), the
    # footer; the rest is the card's art
    alpha = np.zeros(base.shape[:2], np.float32)
    x0, y0, x1, y1 = BOX
    alpha[y0:y1, x0:x1] = 1
    band = b_alpha.copy()
    band[:COLUMN_END], band[:, :BANNER_X0], band[:, BANNER_X1:] = 0, 0, 0
    alpha = np.maximum(alpha, band * (np.arange(alpha.shape[0]) < BOX[1] + 20)[:, None])
    cv2.circle(alpha, DISC[:2], DISC[2], 1, -1, lineType=cv2.LINE_AA)
    alpha[FOOT:] = b_alpha[FOOT:]
    base[FOOT:] = burden[FOOT:, :, :3]  # (a clean footer: the build writes its own)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    ring = ring_template(scans, b_alpha)

    # the bars: Gandalf's Delay's (one scan: a sharp frame), the lettering taken out with the
    # other four scans' bars where theirs have none, tone matched
    keys = [k for k, (lay, _) in scans.items() if lay == "objective-burden" and k != "TBR-078"]
    ref = scans["TBR-078"][1]
    top = np.stack([ref] + [align_top(ref, scans[k][1]) for k in keys])[:, :TOP]
    colour = ref[:TOP].astype(np.float32)
    for zone in (TITLE_BAR_IN, SCEN_BAR_IN):
        x0, y0, x1, y1 = zone
        c = clean_bar(top, zone)
        m = ink(ref[y0:y1, x0:x1])
        m[:, :LETTERS[0] - x0] = m[:, LETTERS[1] - x0:] = False  # (not the bar's shaded ends)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]
        colour[y0:y1, x0:x1] = m * c + (1 - m) * colour[y0:y1, x0:x1]
    frame = np.zeros(ref.shape[:2], np.uint8)
    x0, y0, x1, y1 = BARS
    cv2.rectangle(frame, (x0 + BARS_R, y0), (x1 - BARS_R, y1), 1, -1)
    cv2.rectangle(frame, (x0, y0 + BARS_R), (x1, y1 - BARS_R), 1, -1)
    for cx, cy in ((x0 + BARS_R, y0 + BARS_R), (x1 - BARS_R, y0 + BARS_R), (x0 + BARS_R, y1 - BARS_R), (x1 - BARS_R, y1 - BARS_R)):
        cv2.circle(frame, (cx, cy), BARS_R, 1, -1, lineType=cv2.LINE_AA)
    a_top = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 1.2)[:TOP]
    base[:TOP] = colour
    alpha[:TOP] = a_top

    for name, (b, a) in (("objective-burden", (base, alpha)), ("objective-ring", ring)):
        p = ENC / "templates" / f"{name}_encounter.png"
        ct.write(p, np.dstack([np.clip(b, 0, 255).astype(np.uint8), (np.clip(a, 0, 1) * 255).astype(np.uint8)]))
        print("template", p.name)
    import final_masks; final_masks.apply()  # the hand-finished masks are the alpha, as they are


def onto_template(scans):
    """Each scan once more, onto its finished template: by the features where the template is used
    (the scans were aligned on the burden frame, a few px apart from the scans the template is cut
    from; the card's art would show the frame twice). The title bars by their own features, the rest
    by all: the two mappings blend over TOP..TOP + BLEND (coordinates, not pixels: no ghosting)."""
    sift = cv2.SIFT_create(nfeatures=12000)
    g = lambda x: cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))
    tpl = {}
    for e in entries():
        layout, im = scans[e["code"]]
        if layout not in tpl:
            t = ct.read(ENC / "templates" / f"{layout}_encounter.png")
            where = cv2.erode((t[..., 3] > 230).astype(np.uint8), np.ones((15, 15), np.uint8))
            where[FOOT:] = 0
            tpl[layout] = sift.detectAndCompute(g(t[..., :3]), where)
        rk, rd = tpl[layout]
        k, d = sift.detectAndCompute(g(im), None)
        good = [a for a, b in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d, rd, k=2) if a.distance < .75 * b.distance]
        src = np.float32([k[a.queryIdx].pt for a in good])
        dst = np.float32([rk[a.trainIdx].pt for a in good])
        A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=20000)
        top = dst[:, 1] < TOP
        A_top = None
        if top.sum() >= 30:
            A_top, inl_t = cv2.estimateAffine2D(src[top], dst[top], method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=20000)
        H, W = im.shape[:2]
        inv = lambda M: cv2.invertAffineTransform(M.astype(np.float64))
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        def back(M):
            Mi = inv(M)
            return Mi[0, 0] * xs + Mi[0, 1] * ys + Mi[0, 2], Mi[1, 0] * xs + Mi[1, 1] * ys + Mi[1, 2]
        mx, my = back(A)
        if A_top is not None:
            tx, ty = back(A_top)
            t_ = np.clip((ys - TOP) / BLEND, 0, 1)
            w = 1 - t_ * t_ * (3 - 2 * t_)
            mx, my = w * tx + (1 - w) * mx, w * ty + (1 - w) * my
        out = cv2.remap(im, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        ct.write(ENC / "aligned" / layout / (file_stem(e) + ".png"), out)
        print(f"  {e['code']:10} onto the template: {int(inl.sum())} of {len(good)} matches"
              + (f", the bars {int(inl_t.sum())} of {int(top.sum())}" if A_top is not None else ""))


if __name__ == "__main__":
    scans = align()
    make_templates(scans)
    onto_template(scans)
