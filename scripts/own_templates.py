"""Cards that are their own template: a frame we have only one scan of (user, 2026-12-23).

Ungoliant's Swarm (RevCore-136, extra_cards.json): the Revised Core burden enemy, a red frame no other
enemy has. Its aligned scan (enemy coordinates) with the title, the text and the numbers painted out
by LaMa becomes out/encounter/templates/enemy_burden-enemy.png; the card routes to it through
extra_cards.json ("x_sphere": "burden-enemy"). The art is the scan's own, so the alpha is solid.
Run (EXTRA_CARDS=1): own_templates.py OUT DATA
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(sys.argv[1])
ENC = OUT / "encounter"
sys.argv = sys.argv[:3]  # build_encounter reads sys.argv when imported
import build_encounter as be  # noqa: E402
import lama  # noqa: E402

OWN = {"RevCore-136": ("enemy", "burden-enemy", "RevCore-136 - Ungoliant's Swarm"),
       "RevCore-138": ("objective", "burden-objective", "RevCore-138 - Scarred")}


# the text to paint out, per card (x0, x1, top, bottom): inside the box, under the title bar and the
# chains, above the type banner's chains (user marks 2026-12-23: frame edges and chains were erased)
TEXT_ZONE = {"RevCore-136": [(470, 1100, 1368, 1412), (300, 1260, 1412, 1450), (196, 1330, 1450, 1876)],
             # the traits between the chains; the chains' ends hang to y 1445 (left) and 1428 (right, user)
             "RevCore-138": [(250, 1320, 1358, 1838)]}


def number_boxes():
    """Boxes around the enemy's printed numbers: engagement, hit points, threat, attack, defense."""
    g = be.EGEO
    out = []
    for k in ("eng", "ehp", "estat.willpower", "estat.attack", "estat.defense"):
        cx, base = g[k]["centre"], g[k]["baseline"]
        if k in ("eng", "ehp"):  # inside their discs
            out.append((int(cx - 75), int(base - 110), int(cx + 75), int(base + 14)))
        else:  # the digit only: its stat icon sits right beside it
            out.append((int(cx - 42), int(base - 80), int(cx + 30), int(base + 12)))
    return out


def own_template(code):
    layout, sphere, stem = OWN[code]
    scan = cv2.imread(str(ENC / "aligned" / layout / f"{stem}.png"))
    H, W = scan.shape[:2]
    L = be.LAYOUT[layout]
    lum = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)
    hole = np.zeros((H, W), np.uint8)
    # the title and the text: dark ink inside the title bar and the text box (not their edges)
    x0, y0, x1, y1 = L["title_area"]
    zone = np.zeros((H, W), bool)
    if layout == "treachery":
        zone[y0 + 20:y1 - 20, x0 + 30:x1 - 30] = True
    else:
        zone[y0 + 12:y1 - 8, x0 + 40:x1 - 40] = True
    # the text: inside the box, clear of its edges, the title bar above and the chains that hang into it
    for x0, x1, top, bottom in TEXT_ZONE.get(code) or [L["text_box"]]:  # (x0, x1, top, bottom)
        zone[top:bottom, x0:x1] = True
    if layout == "objective":  # the scenario's name inside its bar (not the bar's edges): set again by the build
        zone[324:356, 260:1310] = True
    hole[(lum < 140) & zone] = 1  # (120 left the faint italic shadow text, user)
    # the numbers: the whole printed digit (red, orange or black) and its outline
    boxes = number_boxes() if layout == "enemy" else []
    disc_rows = {(b[1], b[3]) for b in boxes[:2]}  # engagement and hit points
    for x0, y0, x1, y1 in boxes:
        b = scan[y0:y1, x0:x1].astype(np.int16)
        ink = ((b[..., 2] - b[..., 1]) > 60) & (b[..., 2] > 150)  # red and orange digits
        if (y0, y1) not in disc_rows:  # black stat digits (the discs' dark ring is frame, user)
            ink |= lum[y0:y1, x0:x1] < 90
        hole[y0:y1, x0:x1] |= ink.astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((9, 9), np.uint8))
    out = lama.fill(np.ascontiguousarray(scan), hole * 255)
    dst = ENC / "templates" / f"{layout}_{sphere}.png"
    cv2.imwrite(str(dst), np.dstack([out, np.full((H, W), 255, np.uint8)]))
    cv2.imwrite(str(OUT / f"_own_{code}_hole.png"), hole * 255)
    print(f"{code}: template {dst.name} from its own scan ({int(hole.sum())} px painted out)")


# player cards (out/aligned, out/templates), for a player frame no scanned card shares: code ->
# (layout, sphere, aligned scan stem)
OWN_PLAYER = {}  # (Valor and Appointed by Fate went back on the shared boon template: user, 2026-12-23,
# a card goes on a template of scanned cards wherever one exists; these renders are not even scans)
PLAYER_ZONES = {"treasure": {"title": (460, 177, 1220, 242), "text": (182, 1252, 1345, 1880),
                             "cost": (190, 200, 290, 310)}}  # (x0, y0, x1, y1)


def own_player_template(code):
    layout, sphere, stem = OWN_PLAYER[code]
    scan = cv2.imread(str(OUT / "aligned" / layout / f"{stem}.png"))
    H, W = scan.shape[:2]
    lum = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)
    z = PLAYER_ZONES[layout]
    hole = np.zeros((H, W), np.uint8)
    for k in ("title", "text"):  # dark ink
        x0, y0, x1, y1 = z[k]
        hole[y0:y1, x0:x1] |= (lum[y0:y1, x0:x1] < 140).astype(np.uint8)
    x0, y0, x1, y1 = z["cost"]  # the white cost digit in its dark box
    hole[y0:y1, x0:x1] |= (lum[y0:y1, x0:x1] > 120).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((9, 9), np.uint8))
    out = lama.fill(np.ascontiguousarray(scan), hole * 255)
    dst = OUT / "templates" / f"{layout}_{sphere}.png"
    cv2.imwrite(str(dst), np.dstack([out, np.full((H, W), 255, np.uint8)]))
    print(f"{code}: template {dst.name} from its own scan ({int(hole.sum())} px painted out)")


if __name__ == "__main__":
    for c in OWN:
        own_template(c)
    for c in OWN_PLAYER:
        own_player_template(c)
