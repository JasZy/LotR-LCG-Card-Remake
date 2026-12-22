"""compare_samples.py - the scan and the rebuilt card side by side, sorted per type and sphere.

Usage: python compare_samples.py <out> <data> <built cards folder> <destination>

For every card in the built folder (in the scan collection's folders, as build_cards.py and
build_encounter.py write them): <destination>/<type>/<sphere>/<code> - <name>.jpg, three panels at
the same height: the original scan, the rebuilt card, and the rebuilt card again with transparent
red where the template is used, transparent green where the scan's art shows, and white over the
areas where text is set (title, text box, scenario name). Encounter cards have no sphere folder.
"""
import os
import sys
from glob import escape as glob_escape
from pathlib import Path

import cv2
import numpy as np

OUT_DIR, DATA_DIR, SRC, DEST = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
sys.argv = sys.argv[:3]  # the build scripts read <out> <data> [codes]
import build_cards as bc  # noqa: E402
PLAYER_TEMPLATE = bc.template_path   # build_encounter points bc.template_path at the encounter templates
import build_encounter  # noqa: E402,F401  (sets the encounter layouts' areas in bc)
from cards import CARDS, ENCOUNTER_MANIFEST, MANIFEST, is_encounter, layout_of, sphere_of  # noqa: E402

# PANES=2: scan and new card only; KEEP_FOLDERS=1: in the collection's folders instead of per type
PANES = int(os.environ.get("PANES") or 3)
KEEP_FOLDERS = os.environ.get("KEEP_FOLDERS") == "1"
TINT, WHITE = 0.3, 0.45
RED, GREEN = np.array([40, 40, 230], np.float32), np.array([40, 200, 40], np.float32)  # BGR
SUBTITLE = [300, 310, 1262, 358]  # objectives: the scenario's name
_alpha = {}


def overlay(new, layout, sphere, encounter):
    """The rebuilt card tinted: red = template, green = scan's art, white = text areas."""
    key = (layout, sphere)
    if key not in _alpha:
        t = cv2.imread(str((bc.template_path if encounter else PLAYER_TEMPLATE)(layout, sphere)), cv2.IMREAD_UNCHANGED)
        _alpha[key] = None if t is None else t[..., 3]
    a = _alpha[key]
    if a is None:
        return new
    W, H = a.shape[1], a.shape[0]
    a = cv2.resize(a, (new.shape[1], new.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    img = new.astype(np.float32)
    img = img * (1 - TINT) + (RED * a + GREEN * (1 - a)) * TINT
    sx, sy = new.shape[1] / W, new.shape[0] / H
    boxes = []
    if layout in bc.TITLE_AREA and layout not in bc.SCAN_TITLE:
        boxes.append(bc.TITLE_AREA[layout])
    if layout in bc.TEXT_BOX:
        x0, x1, y0, y1 = bc.TEXT_BOX[layout]
        boxes.append([x0, y0, x1, y1])
    if layout.startswith("objective") and layout != "objective-location":
        boxes.append(SUBTITLE)
    for x0, y0, x1, y1 in boxes:
        p0, p1 = (round(x0 * sx), round(y0 * sy)), (round(x1 * sx), round(y1 * sy))
        img[p0[1]:p1[1], p0[0]:p1[0]] = img[p0[1]:p1[1], p0[0]:p1[0]] * (1 - WHITE) + 255 * WHITE
        cv2.rectangle(img, p0, p1, (255, 255, 255), 3)
    return img.clip(0, 255).astype(np.uint8)


ROOT = Path(os.path.commonpath([m["path"] for m in MANIFEST]))


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def main():
    n = 0
    for e in MANIFEST + ENCOUNTER_MANIFEST:
        if e["errata"] and not KEEP_FOLDERS:
            continue
        f0 = SRC / Path(e["path"]).relative_to(ROOT).with_suffix(".jpg")
        copies = [g for g in f0.parent.glob(f"{glob_escape(f0.stem)} (*).jpg") if g.stem[len(f0.stem) + 2:-1].isdigit()]
        for f in [f0] + sorted(copies, key=lambda g: int(g.stem[len(f0.stem) + 2:-1])):  # encounter copies: "(1)", "(2)"
            if not f.exists():
                continue
            c = CARDS[e["code"]]
            layout = layout_of(c) or c.get("type_code") or "unknown"
            if KEEP_FOLDERS:  # the collection's own folders and names
                target = DEST / f.relative_to(SRC)
            else:
                folder = DEST / layout if is_encounter(c) else DEST / layout / (sphere_of(c) or "none")
                target = folder / f"{e['code']} - {f.name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            new, old = read(f), read(e["path"])
            h = new.shape[0]
            old = cv2.resize(old, (round(old.shape[1] * h / old.shape[0]), h), interpolation=cv2.INTER_AREA)
            gap = np.full((h, 24, 3), 255, np.uint8)
            panes = [old, gap, new] if PANES == 2 else [old, gap, new, gap, overlay(new, layout, sphere_of(c), is_encounter(c))]
            img = np.hstack(panes)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            buf.tofile(str(target))
            n += 1
    print(n, "comparisons")


if __name__ == "__main__":
    main()
