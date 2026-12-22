"""One example card per layout with the build's areas drawn over it, to see what comes from where.

- art (blue tint, blue outline): where the template is transparent and the card's own scan shows
- everything else is the template (frame), except what the build draws on it:
  title area (cyan), text box (magenta), number slots and the encounter set icon (yellow),
  footer band (orange: illustrator, copyright, set icon, card number)
Writes out/layout_new/<layout>.jpg and out/layout_new/all.jpg, and out/layout_new/marked/<layout>.jpg:
the same with the hand marks of data/frame_marks (areas that are always frame) outlined in red, to
check them and mark more (red outlines drawn on these are read back into data/frame_marks as frame, green ones as art).
Run: layout_overview.py OUT DATA CARDS_FOLDER [ENCOUNTER_CARDS_FOLDER]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

OUT, DATA, CARDS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ENC_CARDS = Path(sys.argv[4]) if len(sys.argv) > 4 else CARDS
DEST = OUT / "layout_new"   # not layout_overview: hand-marked copies are kept there
DEST.mkdir(exist_ok=True)

sys.argv = sys.argv[:3]  # build_cards reads OUT DATA [ONLY]
import build_cards as bc  # noqa: E402  (its title and text boxes)
import build_encounter as be  # noqa: E402

# layout: (example card file under the cards folder, template, slots file, encounter?)
EXAMPLES = {
    "hero": ("01 - Core Set/Player/001 - Aragorn.jpg", "hero_leadership", False),
    "ally": ("01 - Core Set/Player/014 - Faramir.jpg", "ally_leadership", False),
    "event": ("01 - Core Set/Player/023 - Sneak Attack.jpg", "event_leadership", False),
    "attachment": ("01 - Core Set/Player/040 - Citadel Plate.jpg", "attachment_tactics", False),
    "treasure": (None, "treasure_boon", False),
    "enemy": ("01 - Core Set/Encounter/Dol Guldur Orcs/090 - Chieftan Ufthak.jpg", "enemy_encounter", True),
    "treachery": ("01 - Core Set/Encounter/Dol Guldur Orcs/092 - Driven by Shadow.jpg", "treachery_encounter", True),
    "location": ("01 - Core Set/Encounter/Dol Guldur Orcs/094 - Necromancer_s Pass.jpg", "location_encounter", True),
    "objective": ("01 - Core Set/Encounter/Escape from Dol Guldur/108 - Gandalf_s Map.jpg", "objective_encounter", True),
    "objective-ally": ("02 - Shadows of Mirkwood/02 - Conflict at the Carrock/Encounter/037 - Grimbeorn the Old.jpg",
                       "objective-ally_encounter", True),
    "objective-ally-boon": ("20 - The Lord of the Rings Saga/01 - The Black Riders/Encounter/A Knife in the Dark/077 - Gildor Inglorion.jpg",
                            "objective-ally-boon_encounter", True),
}
COL = {"art": (255, 140, 40), "title": (255, 255, 0), "text": (255, 0, 255), "slot": (0, 230, 255),
       "footer": (0, 140, 255)}  # BGR


def read(p, flags=cv2.IMREAD_COLOR):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), flags)
    if img.shape[0] == 2140 and img.shape[1] != 1568:  # a finished card, narrowed on saving: back to template width
        img = cv2.resize(img, (1568, 2140), interpolation=cv2.INTER_CUBIC)
    return img


def first(folder, pattern):
    return next(iter(sorted(folder.glob(pattern))), None)


def overview(layout, card_file, tpl_name, encounter):
    tdir = OUT / "encounter" / "templates" if encounter else OUT / "templates"
    tpl = read(tdir / f"{tpl_name}.png", cv2.IMREAD_UNCHANGED)
    slots = json.loads((tdir / "slots.json").read_text())[layout]
    img = read(card_file).astype(np.float32)
    art = (tpl[..., 3] < 128).astype(np.uint8)
    img[art > 0] = img[art > 0] * 0.55 + np.array(COL["art"], np.float32) * 0.45
    img = img.clip(0, 255).astype(np.uint8)
    cs, _ = cv2.findContours(art, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, COL["art"], 5)

    def label(text, x, y, col):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2, cv2.LINE_AA)

    x0, y0, x1, y1 = (be.LAYOUT[layout]["title_area"] if encounter else bc.TITLE_AREA[layout])
    cv2.rectangle(img, (x0, y0), (x1, y1), COL["title"], 4)
    label("title", x0 + 6, y0 - 10 if layout not in ("event", "treachery") else y0 + 35, COL["title"])
    x0, x1, top, bottom = (be.LAYOUT[layout]["text_box"] if encounter else bc.TEXT_BOX[layout])
    cv2.rectangle(img, (x0, top), (x1, bottom), COL["text"], 4)
    label("text box", x0 + 6, bottom - 12, COL["text"])
    for name, (cx, cy, rx, ry) in slots["number_ovals_cx_cy_rx_ry"].items():
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, COL["slot"], 4)
        label(name.replace("_", " "), cx + rx + 8, cy + 10, COL["slot"])
    cv2.rectangle(img, (bc.CARD_EDGE[0], bc.FOOTER_TOP), (bc.CARD_EDGE[2], bc.CARD_EDGE[3]), COL["footer"], 4)
    label("footer", bc.CARD_EDGE[0] + 520, bc.FOOTER_TOP - 10, COL["footer"])
    cv2.rectangle(img, bc.CARD_EDGE[:2], bc.CARD_EDGE[2:], (255, 255, 255), 2)
    label(f"{layout}: blue = art from the scan, rest = template", 90, 60, (255, 255, 255))
    return img


done = []
for layout, (rel, tpl_name, encounter) in EXAMPLES.items():
    folder = ENC_CARDS if encounter else CARDS
    f = folder / rel if rel else first(folder, "19 - The Hobbit Saga/**/Player/*.jpg")
    if layout == "treasure":  # any boon of the saga boxes
        names = {e["path"].split("Enhanced Proxies")[1].lstrip("\\/").rsplit(".", 1)[0].replace("\\", "/")
                 for e in json.loads((DATA / "manifest.json").read_text(encoding="utf-8")) if e["type"] == "treasure"}
        f = next((p for n in sorted(names) for p in [CARDS / f"{n}.jpg"] if p.exists()), None)
    if f is None or not f.exists():
        print(f"{layout}: no example card found ({rel})")
        continue
    img = overview(layout, f, tpl_name, encounter)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(DEST / f"{layout}.jpg"))
    marked = img.copy()
    for suffix, colour in (("", (0, 0, 255)), ("_art", (0, 255, 0))):   # red = frame, green = art
        mp = DATA / "frame_marks" / f"{layout}{suffix}.png"
        if mp.exists():
            cs, _ = cv2.findContours((cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8),
                                     cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(marked, cs, -1, colour, 4)
    (DEST / "marked").mkdir(exist_ok=True)
    cv2.imencode(".jpg", marked, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(DEST / "marked" / f"{layout}.jpg"))
    done.append(cv2.resize(img, (784, 1070), interpolation=cv2.INTER_AREA))
    print(f"{layout}: {f.name}")
if done:
    cv2.imencode(".jpg", np.hstack(done), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(DEST / "all.jpg"))
