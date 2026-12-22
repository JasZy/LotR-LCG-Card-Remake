"""layout_align.py - line the frames of the layouts up with each other.

Every layout was aligned to its own reference scan (align.py), and those differ a little in scale:
the templates come out 0.3-0.7 % apart (hero and ally text box frames up to 9 px, the encounter set
circle up to 9 px). The official cards line them up. Here each layout's template is measured against
a master layout on the frame parts they share, and a scale plus shift is found that puts them on the
master's; build_cards.py applies it to the finished card (frame, art, text and digits together).

  player:    master hero; ally, attachment, event, treasure on the text box's outer frame lines
             (left, right, bottom strips)
  encounter: master enemy; treachery, location on the same strips plus the set circle;
             objective-ally, objective-ally-boon, objective-location on objective
             (objective-hero: its own gold frame shares nothing with them, left as it is)

Writes out/layout_align.json: layout -> {"s": scale, "dx": .., "dy": ..} mapping the layout's
coordinates onto the master's: x' = s * x + dx, y' = s * y + dy.
Run: layout_align.py OUT
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(sys.argv[1])

# strips (x0, y0, x1, y1) holding frame lines the layouts share; "x" strips measure across, "y" down
PLAYER_STRIPS = {"left": ((60, 1450, 330, 1900), "x"), "right": ((1240, 1450, 1510, 1900), "x"),
                 "bottom": ((420, 1900, 1150, 2030), "y")}
ENC_STRIPS = {"left": ((60, 1450, 330, 1880), "x"), "right": ((1240, 1450, 1510, 1880), "x"),
              "bottom": ((420, 1880, 1150, 2030), "y"), "circle": ((1200, 985, 1420, 1205), "xy")}
GROUPS = [  # (master template, [(layout, template)], strips)
    (OUT / "templates/hero_leadership.png",
     [("ally", OUT / "templates/ally_leadership.png"), ("attachment", OUT / "templates/attachment_leadership.png"),
      ("event", OUT / "templates/event_leadership.png"), ("treasure", OUT / "templates/treasure_boon.png")],
     PLAYER_STRIPS),
    (OUT / "encounter/templates/enemy_encounter.png",
     [("treachery", OUT / "encounter/templates/treachery_encounter.png"),
      ("location", OUT / "encounter/templates/location_encounter.png")],
     ENC_STRIPS),
    (OUT / "encounter/templates/objective_encounter.png",
     [("objective-ally", OUT / "encounter/templates/objective-ally_encounter.png"),
      ("objective-ally-boon", OUT / "encounter/templates/objective-ally-boon_encounter.png"),
      ("objective-location", OUT / "encounter/templates/objective-location_encounter.png")],
     {k: v for k, v in ENC_STRIPS.items() if k != "circle"} | {"circle": ((1175, 995, 1395, 1215), "xy")}),
]


def edges(path):
    """Edge strength of the template's frame (transparent art counts as flat)."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    a = im[..., 3:] / 255
    g = cv2.cvtColor((im[..., :3] * a + 128 * (1 - a)).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return e * a[..., 0]  # the art window has no frame


def shift(master, other, box):
    """Sub-pixel shift of `other`'s strip onto the master's (other + d = master)."""
    x0, y0, x1, y1 = box
    m, o = master[y0:y1, x0:x1], other[y0:y1, x0:x1]
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(m, o, warp, cv2.MOTION_TRANSLATION,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), None, 5)
    except cv2.error:
        return None, 0.0
    return (-float(warp[0, 2]), -float(warp[1, 2])), float(cc)


def main():
    out = {}
    for master_path, members, strips in GROUPS:
        master = edges(master_path)
        for layout, path in members:
            if not path.exists():
                print(f"{layout}: no template {path.name}")
                continue
            other = edges(path)
            d = {}
            for name, (box, axis) in strips.items():
                v, cc = shift(master, other, box)
                print(f"  {layout:20} {name:7} shift {None if v is None else tuple(round(x, 2) for x in v)}  match {cc:.2f}")
                if v is not None and cc > 0.3:
                    d[name] = v
            # x: left and right strips give scale and shift; y: the bottom strip and the circle (if any)
            if "left" in d and "right" in d:
                xl = (strips["left"][0][0] + strips["left"][0][2]) / 2
                xr = (strips["right"][0][0] + strips["right"][0][2]) / 2
                s = ((xr + d["right"][0]) - (xl + d["left"][0])) / (xr - xl)
                dx = xl + d["left"][0] - s * xl
            else:
                s, dx = 1.0, 0.0
            ys = [(strips[k][0][1] + strips[k][0][3]) / 2 for k in ("bottom", "circle") if k in d]
            dys = [d[k][1] for k in ("bottom", "circle") if k in d]
            # same scale down as across: the shift that puts the measured rows where they belong
            dy = float(np.mean([y + v - s * y for y, v in zip(ys, dys)])) if ys else 0.0
            out[layout] = {"s": round(s, 5), "dx": round(dx, 2), "dy": round(dy, 2)}
            print(f"{layout:20} scale {s:.4f}  dx {dx:+.1f}  dy {dy:+.1f}")
    # every layout: across and down fitted separately on the text box's own frame lines (the
    # reference scans differ in width and height by different amounts: attachment is 0.7 % narrower,
    # which one scale for both directions cannot fix; the strip match also locks onto the vines)
    for (master, members, _), ranges in zip(GROUPS, LINE_RANGES):
        for layout, path in members:
            fit = line_fit(master, path, *ranges) if path.exists() else None
            if fit:
                out[layout] = {"s": fit["sx"], **fit}
                print(f"{layout:20} frame lines: across {fit['sx']:.4f} {fit['dx']:+.1f}  down {fit['sy']:.4f} {fit['dy']:+.1f}")
    # enemy group: the right border's evenly spaced lines can be matched one line off (treachery);
    # across, refit on what is unambiguous: the left border, the bottom strip's middle, the set circle
    master, members, strips = GROUPS[1]
    for layout, path in members:
        if layout in out:
            out[layout] = refine_across(master, path, out[layout], strips)
    # player layouts: a slight turn (the attachment's reference scan, and so the treasure's, lies
    # turned clockwise by about 0.2 degrees): measured on the box's sides high and low and its bottom
    # left and right, folded into a full matrix "M"
    master, members, _ = GROUPS[0]
    for layout, path in members:
        if layout in out:
            out[layout] = add_turn(master, path, out[layout])
    (OUT / "layout_align.json").write_text(json.dumps(out, indent=1))


TURN_BOXES = {"x": [((60, 1300, 300, 1500), 1400), ((60, 1750, 300, 1950), 1850),
                    ((1250, 1300, 1490, 1500), 1400), ((1250, 1750, 1490, 1950), 1850)],
              "y": [((300, 1880, 700, 2030), 500), ((850, 1880, 1250, 2030), 1050)]}
MIN_TURN = 0.05  # degrees: less is left alone


def add_turn(master_path, path, t):
    """The left-over turn after scale and shift: the sides' shift across changes with height, the
    bottom's shift down with width. Fitted as one small angle about the box's middle."""
    m, o = edges(master_path), warped_edges(path, t)
    rows, vals = [], []
    for axis, items in TURN_BOXES.items():
        for box, pos in items:
            v, cc = shift(m, o, box)
            if v is None or cc < 0.4:
                continue
            k = 0 if axis == "x" else 1
            rows.append((pos, 1.0 if axis == "x" else 0.0, 0.0 if axis == "x" else 1.0, axis))
            vals.append(v[k])
    xs = [(p, v) for (p, _, _, a), v in zip(rows, vals) if a == "x"]
    ys = [(p, v) for (p, _, _, a), v in zip(rows, vals) if a == "y"]
    # across: v = ex + th * (y - yc);  down: v = ey - th * (x - xc)  (th > 0: turns it anticlockwise)
    A, B = [], []
    for p, v in xs:
        A.append([1, 0, p - 1640]); B.append(v)
    for p, v in ys:
        A.append([0, 1, -(p - 784)]); B.append(v)
    if len(B) < 4 or not xs or not ys:
        return t
    (ex, ey, th), *_ = np.linalg.lstsq(np.array(A, float), np.array(B, float), rcond=None)
    deg = float(np.degrees(th))
    if abs(deg) < MIN_TURN:
        return t
    S = np.array([[t.get("sx", t["s"]), 0, t["dx"]], [0, t.get("sy", t["s"]), t["dy"]], [0, 0, 1]])
    R = np.array([[1, th, ex - th * 1640], [-th, 1, ey + th * 784], [0, 0, 1]])  # small turn about (784, 1640), and the left-over shift
    M = (R @ S)[:2]
    print(f"  {Path(path).stem}: lies turned {deg:+.3f} deg clockwise, corrected (left-over shift {ex:+.1f}, {ey:+.1f})")
    return dict(t, turn_cw=round(deg, 4), M=[[round(float(v), 6) for v in r] for r in M])


def warped_edges(path, t):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    M = np.float32(t.get("M") or [[t.get("sx", t["s"]), 0, t["dx"]], [0, t.get("sy", t["s"]), t["dy"]]])
    im = cv2.warpAffine(im, M, im.shape[1::-1], flags=cv2.INTER_CUBIC)
    a = im[..., 3:] / 255
    g = cv2.cvtColor((im[..., :3] * a + 128 * (1 - a)).clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) * a[..., 0]


def refine_across(master_path, path, t, strips):
    """The left-over shift across at the left strip, the bottom strip and the circle, fitted as a line in x
    and folded into sx, dx."""
    m, o = edges(master_path), warped_edges(path, t)
    got = {}
    for name in ("left", "bottom", "circle"):
        box = strips[name][0]
        v, cc = shift(m, o, box)
        if v is not None and cc > 0.4:
            got[name] = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, v)
    t = dict(t)
    if len(got) == 3:  # across: left, bottom middle, circle
        b, a = np.polyfit([g[0] for g in got.values()], [g[2][0] for g in got.values()], 1)
        sx = t.get("sx", t["s"]) * (1 + b)
        t.update(s=round(float(sx), 5), sx=round(float(sx), 5), dx=round(float(t["dx"] * (1 + b) + a), 2))
    if "bottom" in got and "circle" in got:  # down: the bottom strip and the circle above it
        (_, yb, vb), (_, yc, vc) = got["bottom"], got["circle"]
        b = (vb[1] - vc[1]) / (yb - yc)
        a = vc[1] - b * yc
        sy = t.get("sy", t["s"]) * (1 + b)
        t.update(sy=round(float(sy), 5), dy=round(float(t["dy"] * (1 + b) + a), 2))
    print(f"  {Path(path).stem}: residuals {({k: tuple(round(x, 1) for x in g[2]) for k, g in got.items()})} -> "
          f"across {t['sx']:.5f} {t['dx']:+.2f}  down {t['sy']:.5f} {t['dy']:+.2f}")
    return t


def profile(path, axis, band):
    """Edge strength of the template's straight frame lines along one axis, averaged over band."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    a = im[..., 3:] / 255
    g = cv2.cvtColor((im[..., :3] * a + 128 * (1 - a)).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1)
    if axis == "x":
        return np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))[band[0]:band[1]].mean(0)
    return np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))[:, band[0]:band[1]].mean(1)


def offset(pm, po, lo, hi, reach=20):
    """d (sub-pixel) where the other's line pattern between lo and hi matches the master's: o(x - d) = m(x)."""
    m = pm[lo:hi] - pm[lo:hi].mean()
    sc = []
    for d in range(-reach, reach + 1):
        o = po[lo - d:hi - d]
        sc.append(float((m * (o - o.mean())).sum()))
    k = int(np.argmax(sc))
    if 0 < k < len(sc) - 1:  # parabola through the peak
        a, b, c = sc[k - 1], sc[k], sc[k + 1]
        return k - reach + 0.5 * (a - c) / (a - 2 * b + c)
    return float(k - reach)


# per group: the text box's left/right line ranges (x), its top/bottom ones (y)
LINE_RANGES = [([(60, 330), (1240, 1510)], [(1180, 1340), (1880, 2040)]),   # hero: ally, attachment, event, treasure
               ([(40, 330), (1240, 1530)], [(1180, 1300), (1850, 2060)]),   # enemy: treachery, location
               ([(120, 260), (1300, 1450)], [(1200, 1300), (1850, 2060)])]  # objective: its three


def line_fit(master, other, xr, yr):
    """x' = sx x + dx, y' = sy y + dy from the text box's frame lines: the left and right line patterns
    across, the top and bottom ones down (each slid onto the master's)."""
    fit = {}
    for axis, ranges, band in (("x", xr, (1500, 1850)), ("y", yr, (500, 1000))):
        pm, po = profile(master, axis, band), profile(other, axis, band)
        (l0, l1), (r0, r1) = ranges
        cl, cr = (l0 + l1) / 2, (r0 + r1) / 2
        dl, dr = offset(pm, po, l0, l1), offset(pm, po, r0, r1)
        s = (cr - cl) / ((cr - dr) - (cl - dl))  # other's (c - d) lands on the master's c
        fit["s" + axis], fit["d" + axis] = round(s, 5), round(cl - s * (cl - dl), 2)
        if axis == "y" and abs(s - fit["sx"]) > 0.004:
            # the top lines differ in design (treachery): no reliable scale down; the one across,
            # placed by the bottom lines
            s = fit["sx"]
            fit["sy"], fit["dy"] = s, round(cr - s * (cr - dr), 2)
    return fit

if __name__ == "__main__":
    main()
