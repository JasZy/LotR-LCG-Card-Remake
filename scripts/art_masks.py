"""Per layout: mask of where art shows through (255) versus frame overlay (0).

Each card is compared with the median of its sphere group by local correlation (21 px
windows), which ignores the colour cast and brightness of a scan. Frame pixels correlate
with the median; art does not, because the median of different pictures is a mush.
Flat patches (no texture to correlate) count as frame when their brightness matches.
A pixel is art when most cards of its groups disagree with their median there.
Writes out/masks/<layout>_art.png, out/masks/<layout>_score.png and art_boxes.json.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import DATA, alias, card_of, sphere_of

OUT = Path(sys.argv[1])
if sys.argv[2:] == ["encounter"]:  # the encounter cards: out/encounter/aligned -> out/encounter/masks
    OUT = OUT / "encounter"
TEXT_TOP = {"hero": 1195, "ally": 1195, "event": 1215, "attachment": 1203, "enemy": 1250,
            "treachery": 1240, "location": 1240,
            "objective": 1260, "objective-ally": 1260,
            "objective-ally-boon": 1260, "objective-hero": 1260, "objective-location": 1260}  # attachment: the art runs down to the box's top line
TEXT_X = (80, 1425)   # the text box frame; art still shows left and right of it
TEXT_X_OF = {  # where TEXT_X is not the frame's edge
    "enemy": (0, 1568),  # the frame's red splatter runs on beside the text box
    # the gold edge right of the text box ends at x 1443 (hero), 1439 (ally): up to there it is
    # frame, or the boundary runs through it and each card shows its own scan's piece of the edge
    "hero": (80, 1446), "ally": (80, 1442), "attachment": (80, 1438),
    # treasure (boon): past its gold edge the silver frame runs on to x 1482, the same on every card
    "treasure": (80, 1488),
}
FOOTER_TOP = 2000     # black footer strip
WIN = (21, 21)
MAX_PER_SPHERE = 20  # cards per sphere compared (memory)
ART_SCORE = 0.3   # mean disagreement above which a pixel is art
FINE_WIN, FINE_SCORE, EDGE_BAND = (7, 7), 0.4, 40  # near the edge (px): small windows decide
# the ally's sphere medallion sits on the art: every scan's medallion is a pixel or two off,
# which puts its ring just over ART_SCORE, and it showed each card's own medallion (jumping
# between cards). In this zone (cx, cy, r) only clear disagreement is art.
FRAME_ZONES = {"ally": [(1296, 1100, 140)]}
ZONE_SCORE = 0.55
SLOTS = {  # number slots (cx, cy, rx, ry), as templates.py has them: never art
    "hero": [(345, 233, 58, 50), (340, 1106, 72, 86)],
    "ally": [(343, 221, 74, 82), (340, 1106, 72, 86)],
    "event": [(240, 228, 62, 94)],
    "attachment": [(245, 252, 70, 86)],
    # enemy: engagement cost, hit points, encounter set icon and its "n/m" box
    "enemy": [(345, 250, 88, 55), (340, 1106, 72, 86), (1313, 1095, 76, 76), (1313, 1198, 56, 16)],
    "treachery": [(1310, 1096, 76, 76), (1313, 1198, 56, 16)],
    # location: quest points (the threat sits on its light banner, frame anyway)
    "location": [(252, 1128, 58, 52), (1311, 1097, 76, 76), (1313, 1198, 56, 16)],
    "objective": [(1286, 1107, 76, 76), (1288, 1226, 58, 19)],
    "objective-ally": [(342, 1100, 62, 62), (1289, 1107, 76, 76), (1290, 1225, 58, 19)],
    "objective-ally-boon": [(342, 1100, 62, 62)],
    "objective-hero": [(342, 1100, 62, 62), (1289, 1107, 76, 76), (1290, 1225, 58, 19)],
    # objective-location: the objective's frame, plus quest points (left disc) and the Victory box
    "objective-location": [(257, 1157, 52, 52), (1286, 1107, 76, 76), (1288, 1226, 58, 19), (1286, 1949, 128, 29)],
}
SLOTS["treasure-hobbit"] = []
alias(TEXT_TOP, SLOTS)


def read_grey(p):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def local_stats(a, win=WIN):
    m = cv2.boxFilter(a, -1, win)
    v = cv2.boxFilter(a * a, -1, win) - m * m
    return m, np.maximum(v, 0)


def disagreement(card, med, win=WIN, ref=slice(1880, 2000)):
    """1 where the card differs from the median, 0 where it matches (soft, 0..1)."""
    # normalise the scan's overall brightness and contrast to the median's (ref: rows of the frame)
    card = (card - card[ref].mean()) / (card[ref].std() + 1e-3) * med[ref].std() + med[ref].mean()
    mc, vc = local_stats(card, win)
    mm, vm = local_stats(med, win)
    cov = cv2.boxFilter(card * med, -1, win) - mc * mm
    ncc = cov / np.sqrt(vc * vm + 1e-3)
    textured = np.clip((np.minimum(vc, vm) - 15) / 30, 0, 1)  # 0 = flat, 1 = textured
    tex_diff = np.clip((0.75 - ncc) / 0.35, 0, 1)
    flat_diff = np.clip((np.abs(mc - mm) - 12) / 20, 0, 1)
    # one flat and one textured patch never match
    one_flat = np.clip((np.maximum(vc, vm) - 4 * np.minimum(vc, vm) - 40) / 80, 0, 1)
    flat_diff = np.maximum(flat_diff, one_flat)
    # the frame's flat areas are light parchment; flat dark patches that match are shadows in art
    dark = np.clip((70 - np.maximum(mc, mm)) / 20, 0, 1)
    flat_diff = np.maximum(flat_diff, dark)
    return textured * tex_diff + (1 - textured) * flat_diff


def fill_enclosed(mask, max_area):
    """Art islands fully enclosed by frame (stat numbers, cost digits) become frame."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        touches_edge = x == 0 or y == 0 or x + w >= mask.shape[1]
        if a < max_area and not touches_edge:
            mask[lab == i] = 0
    return mask



def main():
    boxes = {}
    for layout_dir in sorted((OUT / "aligned").iterdir()):
        layout = layout_dir.name
        if layout not in TEXT_TOP:
            continue  # not measured yet
        files = [f for f in sorted(layout_dir.glob("*.png")) if "(errata)" not in f.name]
        groups = {}
        for f in files:
            groups.setdefault(sphere_of(card_of(f)), []).append(f)
        total, fine, count = 0, 0, 0
        for sphere, fs in groups.items():
            if len(fs) < 2:
                continue
            fs = random.Random(1).sample(fs, min(len(fs), MAX_PER_SPHERE))
            stack = np.stack([read_grey(f) for f in fs])
            med = np.median(stack, axis=0)
            for card in stack:
                total = total + disagreement(card, med)
                fine = fine + disagreement(card, med, FINE_WIN)
                count += 1
        score = total / count
        score = cv2.GaussianBlur(score, (0, 0), 2)
        mask = (score > ART_SCORE).astype(np.uint8) * 255
        # the 21 px windows put the edge up to ~15 px outside the frame, so the frame's drop shadow
        # (with each card's own art showing through it) stayed frame: near the edge, decide again
        # with small windows
        fine = cv2.GaussianBlur(fine / count, (0, 0), 1)
        band = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_BAND + 1,) * 2)) > 0
        mask[band & (fine > FINE_SCORE)] = 255
        for cx, cy, r in FRAME_ZONES.get(layout, []):
            zone = np.zeros(mask.shape, np.uint8)
            cv2.circle(zone, (cx, cy), r, 1, -1)
            zone = zone > 0
            mask[zone] = np.where(score[zone] > ZONE_SCORE, 255, 0)
        for cx, cy, rx, ry in SLOTS.get(layout, []):  # number slots stay frame
            cv2.ellipse(mask, (cx, cy), (rx + 12, ry + 12), 0, 0, 360, 0, -1)
        tx0, tx1 = TEXT_X_OF.get(layout, TEXT_X)
        mask[TEXT_TOP[layout]:, tx0:tx1] = 0
        mask[FOOTER_TOP:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = fill_enclosed(mask, 60000)
        # small frame specks inside the art are noise
        inv = fill_enclosed(255 - mask, 2500)
        mask = 255 - inv
        # areas marked by hand as frame (data/frame_marks/<layout>.png, white): the detection's
        # boundary runs through ornaments there (gems, scroll ends, the boon's silver border)
        marks = DATA / "frame_marks" / f"{layout}.png"
        if marks.exists():
            mask[cv2.imread(str(marks), cv2.IMREAD_GRAYSCALE) > 0] = 0
        # and areas marked by hand as art (data/frame_marks/<layout>_art.png, white)
        marks = DATA / "frame_marks" / f"{layout}_art.png"
        if marks.exists():
            mask[cv2.imread(str(marks), cv2.IMREAD_GRAYSCALE) > 0] = 255
        x, y, w, h = cv2.boundingRect(mask)
        boxes[layout] = [x, y, w, h]
        (OUT / "masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / "masks" / f"{layout}_art.png"), mask)
        cv2.imwrite(str(OUT / "masks" / f"{layout}_score.png"), (score * 255).clip(0, 255).astype(np.uint8))
        print(layout, count, "cards compared, art box", (x, y, w, h))

    (OUT / "masks" / "art_boxes.json").write_text(json.dumps(boxes, indent=1))


if __name__ == "__main__":
    main()
