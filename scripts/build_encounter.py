"""Build the encounter cards: build_cards.py's card, with the encounter parts.

Everything build_cards.py does (art from the scan, template, title, text, footer, bleed), with:
- template, digits and icons from out/encounter (templates.py, encounter_digits.py, encounter_icons.py
  with "encounter")
- numbers put together from single digits (engagement cost and hit points run to two digits);
  a value without digits (X, -) is taken from the scan
- the encounter set icon in its disc and the card's number in the set ("4/14": the first copy)
- Hall of Beorn's text: trait words bold italic unless marked with ~ (its convention), the shadow
  effect in italics under the divider, "Victory N." set right at the end
- footer: Hall of Beorn's pack mapped to RingsDB's for the set icon and the copyright year
Cards go where their scan is in the collection, under CARDS_OUT (as build_cards.py).
Run: build_encounter.py OUT DATA [card keys or prefixes, comma separated: Core-090,Core-]
"""
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import build_cards as bc
import victory_plate
from cards import CARDS, ENCOUNTER_LAYOUTS, ENCOUNTER_MANIFEST, cards, file_stem, layout_of, prepared, sphere_of

ENC = bc.OUT / "encounter"
ONLY = bc.ONLY
EDIG = ENC / "digits"
EGEO = json.loads((EDIG / "digits.json").read_text())
ESLOTS = json.loads((ENC / "templates" / "slots.json").read_text())
DIVIDER = cv2.imread(str(ENC / "icons" / "divider.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255

# per layout: title strip, its lettering, widest title, text box (x0, x1, top, bottom)
LAYOUT = {
    "enemy": {"title_area": [300, 1243, 1280, 1330], "title": {"cap_px": 51.0, "baseline": 64.0, "centre": 489.5},
              "title_max_w": 900, "text_box": (205, 1340, 1366, 1878), "disc": (1313, 1095), "set_number": (1313, 1209)},  # (top: traits 12 px higher, as the scans)
    # treachery: the title sideways in the left column, reading upward (strip upright: rows = across)
    "treachery": {"title_area": [150, 330, 290, 1090], "title": {"cap_px": 51.0, "baseline": 107.0, "centre": 382.0},
                  "title_max_w": 660, "text_box": (205, 1330, 1290, 1880), "disc": (1310, 1096),
                  "set_number": (1313, 1209)},  # text from the top, as the scans (user: not mid-box)
    "location": {"title_area": [330, 150, 1230, 250], "title": {"cap_px": 48.0, "baseline": 69.0, "centre": 448.0},
                 "title_max_w": 800, "text_box": (205, 1330, 1290, 1880), "disc": (1311, 1097),
                 "set_number": (1313, 1209)},  # text from the top, as the scans (user: not mid-box)
    # objectives: title bar at the top; the scenario's name in the bar under it stays the scan's
    # (text top 1287: at 1310 the first line sat ~23 px below the scans', user 2026-12-23)
    "objective": {"title_area": [200, 165, 1360, 270], "title": {"cap_px": 54.0, "baseline": 79.0, "centre": 581.0},
                  "title_max_w": 1000, "text_box": (225, 1335, 1287, 1880), "disc": (1286, 1107),
                  "set_number": (1290, 1237)},  # (1242: 3 px under the plate's middle, user 2026-12-23)
    "objective-ally": {"title_area": [200, 165, 1360, 270], "title": {"cap_px": 54.0, "baseline": 79.0, "centre": 581.0},
                       "title_max_w": 1000, "text_box": (225, 1335, 1287, 1880), "disc": (1289, 1107),
                       "set_number": (1290, 1236)},
}
LAYOUT["objective-hero"] = dict(LAYOUT["objective-ally"], set_number=(1283, 1241))  # its own gold frame: the plate sits further left
LAYOUT["objective-location"] = dict(LAYOUT["objective"], set_number=(1290, 1237))
LAYOUT["objective-ally-boon"] = {k: v for k, v in LAYOUT["objective-ally"].items() if k not in ("disc", "set_number")}
# the saga's objectives in the burden frame (saga_objectives.py): their title bars ~50 px higher than
# the objectives', the BURDEN banner, chains and set disc the burdens', no set number
LAYOUT["objective-burden"] = {"title_area": [200, 110, 1400, 235], "title": {"cap_px": 59.0, "baseline": 88.0, "centre": 600.0},
                              "title_max_w": 1060, "text_box": (232, 1360, 1343, 1840), "disc": (1315, 1082)}
# The One Ring: its title bar the scan's own; a gold-edged box of its own, no set disc
LAYOUT["objective-ring"] = dict({k: v for k, v in LAYOUT["objective-burden"].items() if k != "disc"},
                                text_box=(240, 1335, 1365, 1880))
SAGA = ("objective-burden", "objective-ring")
SAGA_TRAIT_TOP = {"objective-burden": 1266, "objective-ring": 1285}  # their trait line (line top), under the chains
SAGA_SCENARIO_SHIFT = (17, -56)  # their scenario bar against the objectives': x, y
SAGA_SCENARIO = {"TBR-078": "The Black Riders", "RD-087": "The Road Darkens", "RD-088": "The Road Darkens",
                 "TLoS-052": "The Land of Shadow", "TFotW-016": "The Passing of the Grey Company"}  # as printed
# objective-allies, their boons and objective-heroes: willpower, attack, defense and hit points in the
# enemies' averaged digits (estat, ehp: the same printed numbers, user 2026-12-23), placed where the
# scans have them (centre x, baseline; measured on their scans); the template's old digits there
# scrambled and lightened away (build_cards.stat_holes_clean)
OBJ_STATS = [("willpower", 292, 489), ("attack", 291, 668), ("defense", 292, 826)]
OBJ_HP = {"objective-ally": (337, 1167), "objective-ally-boon": (337, 1166), "objective-hero": (337, 1171)}
SCAN_PATCHES = {}
SCAN_OVALS = {}
# printed symbols only some cards carry, taken from the card's own scan (its dark ink only):
# the ship's wheel at the bottom left of two ship-enemies (user)
SCAN_INK = {"FotS-022": [(176, 1846, 286, 1958)], "ASoCH-127": [(176, 1846, 286, 1958)]}
SCAN_INK_TEXT_BOTTOM = 1836  # their text ends above the wheel (on the scans too)
# objective-allies' hit points: the scan's red digits only, cut from this oval (cx, cy, rx, ry); pasting
# the whole disc cut "10" at its edge and brought the scan's disc onto the cleaned template
SCAN_DIGITS = {"objective-ally": (338, 1104, 104, 84)}
SCAN_DIGITS["objective-ally-boon"] = SCAN_DIGITS["objective-hero"] = SCAN_DIGITS["objective-ally"]
for _l in OBJ_HP:  # (now the averaged digits: scan_digits stays for the side quests' and quests' shields)
    SCAN_DIGITS.pop(_l, None)
# where the cut digits are put (their box's centre against the oval's): the scans' median, so they do
# not move about with each scan's alignment (user 2026-12-23)
SCAN_DIGIT_CENTRE = {"objective-ally": (-1.5, 7.0), "objective-ally-boon": (-1.5, 7.5), "objective-hero": (-1.75, 11.25)}
# the scan digits' dark outline (px, darkness), drop shadow (dx, dy) and its darkness: the cut leaves them behind
SCAN_DIGIT_OUTLINE = {"objective-ally-boon": (7, 0.95, (5, 6), 0.6), "objective-ally": (7, 0.95, (5, 6), 0.6), "objective-hero": (7, 0.95, (5, 6), 0.6)}  # objective-ally: ship-objectives too
# objective-location: quest points and the Victory box are the scan's own (8 cards)
SCAN_OVALS["objective-location"] = [(257, 1157, 54, 54)]
SCAN_PATCHES["objective-location"] = [(1154, 1916, 1418, 1982)]
VICTORY_BOX = {"objective-location"}  # victory points in their own box (the scan's): not in the text
bc.VERTICAL_TITLE.add("treachery")
bc.WIDTH_SCALE = 1 / 1.022  # encounter scans: 2.2% too wide (see build_cards.py)
bc.SCAN_TITLE = {"objective-ring"}  # (objective-hero: its title bar is template again, the title typeset)
# the layouts a full run builds (ENC_LAYOUTS=enemy,treachery,... to choose): the others are being measured
BUILD = set((os.environ.get("ENC_LAYOUTS") or "enemy").split(","))
DISC_R = 72                   # the dark disc the set icon sits on (the ring's inside: ~74)
DISC_COLOUR = (28, 28, 30)    # BGR, the scans' disc
ICON_WHITE = 238
NUMBER_SIZE = 32              # px, Times: the "4/14" under the disc
NUMBER_DROP = 3               # px further down: it sat a little high in its plate (user, 2026-12-23)
NUMBER_WHITE = (236, 236, 236)

# burdens: the text from the top (the scans' first line at ink top ~1363, with or without traits), not mid-box
BURDEN_TEXT_BOX = (220, 1300, 1349, 1885)
BURDEN_TRAIT_TOP = 1279  # the burdens' trait line (line top): right under the banner (bc.TRAIT_TOP)
# traits at one size on every encounter type, whatever the rules text shrinks to (scans: ~61.5 px, 2026-12-23)
bc.TRAIT_SIZE.update({k: 61.5 for k in ("enemy", "treachery", "location", "objective", "objective-ally", *SAGA,
                                        "objective-hero", "objective-ally-boon", "objective-location")})
bc.TRAIT_AFTER.update({"enemy": 0.12})

FIXES = {  # Hall of Beorn's text against the scans: code -> [(field, wrong, right)]
    "Core-089": [("shadow", "gets 1 [attack]. (3 [attack]", "gets +1 [attack]. (+3 [attack]")],
    "Core-090": [("name", "Chieftan", "Chieftain"), ("text", "get 2 [attack]", "gets +2 [attack]")],
    "Core-092": [("text", "gets 1 [threat]", "gets +1 [threat]")],
    "Core-096": [("text", "gets 1 [attack]", "gets +1 [attack]")],
    "Core-097": [("shadow", "gets 1 [attack]. (If", "gets +1 [attack]. (If")],
    "Core-085": [("shadow", "gets 1 [attack]. (2 [attack]", "gets +1 [attack]. (+2 [attack]")],
    # Hall of Beorn turns the word Spirit into the sphere icon
    "TTT-050": [("text", "[spirit] of the Wild", "Spirit of the Wild")],
    "TTT-051": [("text", "a [spirit] enemy", "a Spirit enemy")],
    "ASoCH-126": [("text", "Forrced: at", "<b>Forced:</b> At")],
    "ASitE-073": [("text", "non-Gollum", "non-<b><i>Gollum</i></b>")],  # the trait (the card's name is kept plain)
}
EXTRA = {"TGH-027": {"victory": 5}}  # what Hall of Beorn lacks, read from the scans (uncharted: no victory field)

# trait words: every trait of every card; Hall of Beorn marks a trait word that is not meant as the
# trait with ~ (~Forest ~Spider), so every other occurrence is set bold italic as the cards print it
TRAITS = sorted({t.strip() for c in CARDS.values() for t in (c.get("traits") or "").split(".") if t.strip()},
                key=len, reverse=True)
# ("The One Ring" is the card's name, not the Ring trait)
TRAIT_RX = re.compile(r"(?<![~\w])(?<!One )(" + "|".join(re.escape(t) for t in TRAITS) + r")(?![\w])")


def norm(s):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())


RDB_PACK = {norm(p["name"]): p["code"] for p in json.loads((bc.DATA / "packs.json").read_text(encoding="utf-8"))}


def rdb_pack(card):
    """RingsDB's code for Hall of Beorn's pack (set icon, copyright year); its own if RingsDB lacks it."""
    name = re.sub(r"^The Hobbit: ", "", card["pack_name"])
    return RDB_PACK.get(norm(card["pack_name"])) or RDB_PACK.get(norm(name)) or card["pack_code"]


GAME_END = re.compile(r"(?:(?<=^)|(?<=\n)|(?<=[.!?] ))((?:If|When) [^.<\n]*?(?:(?:lose|win)s? the game|from the game)\.?)(?=\s|$|<)")


QUOTED = re.compile(r"(^|[\s:(])'([^'\n]{8,}?)'(?=[\s.,;)]|$)")
TRIGGER = re.compile(r"(^|\n)(Lost|Scour|Burgle|Wizardry|When Sacked|Forward|Riddle):(?!</b>)")


VDIR = ENC / "victory"  # victory_plate.py: the plate, its digits, where it goes per layout
VPLATE = json.loads((VDIR / "victory.json").read_text()) if (VDIR / "victory.json").exists() else {}


def plate_ok(card, layout):
    """Victory points on the plate (user 2026-12-23: on every card that has them), where there is a
    plate for the layout and every digit of the number (no 7 on any scanned plate: text line then)."""
    v = str(card.get("victory") or "")
    return (layout in VPLATE and v.isdigit() and len(v) <= 2
            and all((VDIR / f"digit_{d}.png").exists() for d in v))


def side_a(s):
    """Two-sided cards (the uncharted locations): Hall of Beorn has both sides in one text, the scan
    is side A (side B, the uncharted back, has no scan of its own)."""
    if not s or "<b>Side B</b>" not in s:
        return s
    return re.sub(r"^\s*<b>Side A</b>\s*", "", s.split("<b>Side B</b>")[0]).strip()


def hob_text(s, name=None, traits=True):
    """Hall of Beorn's markup to RingsDB's: traits bold italic (not inside <b>...</b>, not in the
    card's own name, not in flavour), ~ dropped."""
    if not s:
        return s
    if traits:
        # the game's end is printed bold: "If X leaves play, the players lose the game.",
        # "If X leaves play, remove it from the game." (Hall of Beorn has it plain)
        s = GAME_END.sub(r"<b>\1</b>", s)
        keep = re.escape(name) if name else None
        parts = re.split(r"(<b>.*?</b>" + (f"|{keep}" if keep else "") + ")", s)
        s = "".join(p if p.startswith("<b>") or (name and p == name) else TRAIT_RX.sub(r"<b><i>\1</i></b>", p)
                    for p in parts)
    s = s.replace("~", "").replace("PerPlayer", " per player")
    if traits:  # rules text only, not flavour
        s = TRIGGER.sub(r"\1<b>\2:</b>", s)  # trigger words Hall of Beorn leaves plain ("Lost:"): bold, as printed
        s = QUOTED.sub("\\1\u201c\\2\u201d", s)  # 'quoted text' (a granted ability): double quotes, as printed
    # "[attack]ing enemy": the cards print the word
    s = re.sub(r"(^|</b>\s*|[.!?]\s+)\[attack\]ing", r"\1Attacking", s)
    s = s.replace("[attack]ing", "attacking")
    s = re.sub(r"(:</b>\s*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)  # "Shadow: attacking" -> "Attacking"
    return re.sub(r"\r\n?", "\n", s)


# the card's number in its encounter set: copies numbered one after another in pack order; campaign
# cards and burdens (their own burden set) carry no number in it. Where the scans print otherwise,
# data/set_numbers.json (set_numbers.py, from the numbers read off the scans) has the last word
RULE_SET_NUMBER = {}
_sets = defaultdict(list)
for _c in CARDS.values():
    if (_c.get("encounter_set") and "hob_code" in _c and _c["type_code"] != "campaign"
            and _c.get("subtype_code") != "burden"):
        _sets[(_c["pack_code"], _c["encounter_set"])].append(_c)
for _cs in _sets.values():
    _cs.sort(key=lambda c: (c["position"], c["code"]))
    _n, _total = 1, sum(c.get("quantity") or 1 for c in _cs)
    for _c in _cs:
        RULE_SET_NUMBER[_c["code"]] = (_n, _total)
        _n += _c.get("quantity") or 1
SET_NUMBER = dict(RULE_SET_NUMBER)
SET_HOME = {}
if (bc.DATA / "set_numbers.json").exists():
    for _k, _v in json.loads((bc.DATA / "set_numbers.json").read_text(encoding="utf-8")).items():
        if _v:
            SET_NUMBER[_k] = tuple(_v[:2])
            if len(_v) > 2:  # printed in another set (The Corsair Fleet in the Pelennor Fields)
                SET_HOME[_k] = _v[2]
        else:  # printed without a number in the set
            SET_NUMBER.pop(_k, None)


# ---------- numbers ----------

OUTLINE = {"ehp": (8, 0.95), "eng": (6, 0.9)}  # px, darkness


def glyph(kind, d, _cache={}):
    if (kind, d) not in _cache:
        p = EDIG / f"{kind}_{d}.png"
        if not p.exists():
            _cache[(kind, d)] = None
        else:
            m = bc.read(p).astype(np.float32)
            sh = EDIG / f"{kind}_{d}_shade.png"
            shade = cv2.imread(str(sh), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255 if sh.exists() else None
            a = bc.clean_digit(m[..., 3] / 255, kind in bc.CRISP_DIGITS)  # without the averaging's smudge
            if shade is not None:  # the digit's own shadow only (see build_cards.SHADE_REACH)
                r = bc.SHADE_REACH
                near = cv2.dilate((a > 0.25).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
                shade = shade * cv2.GaussianBlur(near.astype(np.float32), (0, 0), r / 3)
            if kind in OUTLINE:  # the scans' red and orange digits sit in a dark outline: the cut leaves it behind
                r, depth = OUTLINE[kind]
                ring = cv2.dilate((a > 0.4).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
                ring = depth * cv2.GaussianBlur(ring.astype(np.float32), (0, 0), r / 2.5)
                shade = ring if shade is None else np.maximum(shade, ring)
            ys, xs = np.nonzero(a > 0.5)
            _cache[(kind, d)] = (m[..., :3], a, shade, (xs.min(), ys.min(), xs.max(), ys.max()))
    return _cache[(kind, d)]


# cards that are their own template (own_templates.py): the text box of their frame, where it differs
# from the layout's (Scarred: the Revised Core burden objective's box sits lower and further in)
OWN_TEXT_BOX = {"burden-objective": (262, 1300, 1340, 1880)}  # (x0, x1, top, bottom)

SPECIAL = {254: "X", 255: "-", 253: "per player"}  # Hall of Beorn's codes: no averaged digit, the scan's print


def put_number(img, scan, kind, value, centre, baseline, gap, slot_kind):
    """Digits side by side, the whole centred across `centre`, bottoms on `baseline`."""
    v = SPECIAL.get(value, str(value) if value is not None else "")
    gs = [glyph(kind, d) for d in v] if v.isdigit() else [None]
    if not v or None in gs:
        bc.from_scan(img, scan, slot_kind, (centre, baseline))
        print(f"  {kind} {value!r}: taken from the scan")
        return
    widths = [g[3][2] - g[3][0] for g in gs]
    total = sum(widths) + (gap or 0) * (len(gs) - 1)
    x = centre - total / 2
    for g, w in zip(gs, widths):
        col, a, shade, (x0, y0, x1, y1) = g
        bc.place(img, col, a, shade, (x + w / 2, baseline))
        x += w + (gap or 0)


def scan_digits(img, scan, cx, cy, rx, ry, outline=None, centre=None):
    """The scan's warm (red) digits within the oval, onto the card: brighter than the dark disc
    around them (an opening of the light) and red well above blue; their darker lower half kept."""
    x0, y0, x1, y1 = cx - rx, cy - ry, cx + rx, cy + ry
    s_ = scan[y0:y1, x0:x1].astype(np.float32)
    lum = cv2.cvtColor(s_.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    ground = cv2.morphologyEx(lum, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    a = np.clip((lum - ground - 10) / 30, 0, 1) * np.clip((s_[..., 2] - s_[..., 0] - 30) / 30, 0, 1)
    a *= np.clip((s_[..., 2] - s_[..., 1] - 50) / 30, 0, 1)  # red, not the disc's gold ornament (warm too)
    oval = np.zeros(lum.shape, np.uint8)
    cv2.ellipse(oval, (rx, ry), (rx, ry), 0, 0, 360, 1, -1)
    a *= oval
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.3).astype(np.uint8))
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 150])
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    a = cv2.GaussianBlur(np.where(keep, np.maximum(a, (a > 0.3) * 1.0), 0).astype(np.float32), (0, 0), 0.8)[..., None]
    if centre is not None and keep.any():  # the digits moved to one place: the scans sit a few px apart
        ys, xs = np.nonzero(keep)
        dx = rx + centre[0] - (xs.min() + xs.max()) / 2
        dy = ry + centre[1] - (ys.min() + ys.max()) / 2
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        a = cv2.warpAffine(a[..., 0], M, a.shape[1::-1], flags=cv2.INTER_LINEAR)[..., None]
        s_ = cv2.warpAffine(s_, M, s_.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if outline:  # the dark outline round the digits (and their counters) and a short drop shadow, as on the scans
        r, depth, (dx, dy), shade_depth = outline
        d = (a[..., 0] > 0.4).astype(np.uint8)
        ff = np.pad(d, 1)
        cv2.floodFill(ff, None, (0, 0), 1)
        holes = (ff[1:-1, 1:-1] == 0).astype(np.uint8)  # the counters of 0, 4, 6, 8, 9
        ring = cv2.dilate(d | holes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
        ring = depth * cv2.GaussianBlur(ring.astype(np.float32), (0, 0), r / 2.5)
        shade = shade_depth * cv2.GaussianBlur(np.roll(np.roll(ring / max(depth, 1e-6), dy, 0), dx, 1), (0, 0), 4)
        dark = np.maximum(ring, shade)[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - dark)
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + s_ * a


def numbers(img, card, layout, scan):
    if layout not in LAYOUT:
        return bc_numbers(img, card, layout, scan)
    if plate_ok(card, layout):  # the VICTORY plate beside the type banner (victory_plate.py)
        victory_plate.draw(img, layout, card["victory"], VDIR)
    if layout == "location":
        g = EGEO["lthr"]
        put_number(img, scan, "lthr", card.get("threat_strength"), g["centre"], g["baseline"], None, "stat")
        g = EGEO["qp"]
        put_number(img, scan, "qp", card.get("quest_points"), g["centre"], g["baseline"], g.get("gap") or EGEO["eng"]["gap"], "cost_ally")
    for x0, y0, x1, y1 in SCAN_INK.get(card["code"], []):  # a symbol only some cards print: the scan's ink
        lum = cv2.cvtColor(scan[y0:y1, x0:x1].clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        a = cv2.GaussianBlur(np.clip((150 - lum) / 60, 0, 1), (0, 0), 0.7)[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + scan[y0:y1, x0:x1].astype(np.float32) * a
    for x0, y0, x1, y1 in SCAN_PATCHES.get(layout, []):
        a = np.zeros(img.shape[:2], np.float32)
        a[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = 1
        a = cv2.GaussianBlur(a, (0, 0), 3)[..., None]
        img[:] = img * (1 - a) + scan.astype(np.float32) * a
    if layout in OBJ_HP:
        for field, cx, base in OBJ_STATS:
            put_number(img, scan, "estat", card.get(field), cx, base, None, "stat")
        cx, base = OBJ_HP[layout]
        put_number(img, scan, "ehp", card.get("health"), cx, base, EGEO["ehp"]["gap"], "hp")
    if layout in SCAN_DIGITS:
        scan_digits(img, scan, *SCAN_DIGITS[layout], outline=SCAN_DIGIT_OUTLINE.get(layout),
                    centre=SCAN_DIGIT_CENTRE.get(layout))
    for cx, cy, rx, ry in SCAN_OVALS.get(layout, []):
        a = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(a, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
        a = cv2.GaussianBlur(a, (0, 0), 3)[..., None]
        img[:] = img * (1 - a) + scan.astype(np.float32) * a
    if layout.startswith("objective") and layout != "objective-ring":
        scenario_name(img, card, layout)
    if layout != "enemy":
        return set_icon_and_number(img, card, layout, scan)
    g = EGEO["eng"]
    put_number(img, scan, "eng", card.get("engagement_cost"), g["centre"], g["baseline"], g["gap"], "cost_ally")
    g = EGEO["ehp"]
    put_number(img, scan, "ehp", card.get("health"), g["centre"], g["baseline"], g["gap"], "hp")
    for field, row in (("threat_strength", "willpower"), ("attack", "attack"), ("defense", "defense")):
        g = EGEO[f"estat.{row}"]
        put_number(img, scan, "estat", card.get(field), g["centre"], g["baseline"], None, "stat")
    set_icon_and_number(img, card, layout, scan)


SCENARIO = {}


def scenario_name(img, card, layout=None):
    """The scenario's name in the bar under an objective's title (data/scenario_names.json, read from
    the scans by scenario_names.py)."""
    import scenario_names as sn
    if not SCENARIO:
        p = bc.DATA / "scenario_names.json"
        SCENARIO.update(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"_": None})
    name = card.get("x_scenario") or SAGA_SCENARIO.get(card["code"]) or SCENARIO.get(card["code"])
    if name is None:
        name = card.get("encounter_set") or ""
        print(f"  scenario name {name!r}: no reading from the scan, the encounter set")
    a = sn.place(name, img.shape[:2])
    if layout in SAGA:
        dx, dy = SAGA_SCENARIO_SHIFT
        a = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (a.shape[1], a.shape[0]))
    a = a[..., None]
    img[:] = img * (1 - a) + np.array(bc.INK[::-1], np.float32) * a


BURDEN_SET = {e["code"]: Path(e["path"]).parent.name for e in ENCOUNTER_MANIFEST}


def set_icon_and_number(img, card, layout, scan):
    if "disc" not in LAYOUT[layout]:  # boons: a BOON banner, no set icon or number
        return
    cx, cy = LAYOUT[layout]["disc"]
    disc = np.zeros(img.shape[:2], np.float32)
    cv2.circle(disc, (cx, cy), DISC_R, 1, -1, lineType=cv2.LINE_AA)
    disc = cv2.GaussianBlur(disc, (0, 0), 1.5)[..., None]
    set_name = SET_HOME.get(card["code"]) or card.get("encounter_set") or ""
    if card.get("subtype_code") == "burden":  # the burden sets: Hall of Beorn names the scenario, the
        set_name = BURDEN_SET.get(card["code"], set_name)  # scan's folder the set whose icon it shows
    key = re.sub(r"[^A-Za-z0-9]+", "_", set_name).strip("_")
    p = ENC / "seticons" / f"{key}.png"
    a = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)[..., None] / 255 if p.exists() else None
    if a is None or (a > 0.5).mean() < 0.02:  # none, or the average came out blank: the scan's own disc
        print(f"  set icon {card.get('encounter_set')!r}: taken from the scan")
        img[:] = img * (1 - disc) + scan.astype(np.float32) * disc
    else:
        img[:] = img * (1 - disc) + np.array(DISC_COLOUR, np.float32) * disc
        h, w = a.shape[:2]
        y0, x0 = cy - h // 2, cx - w // 2
        img[y0:y0 + h, x0:x0 + w] = img[y0:y0 + h, x0:x0 + w] * (1 - a) + ICON_WHITE * a
    # the "n/m" goes on in main(), once per copy


# easy mode: the copies it takes out have a golden ring round the set icon (easy_mode.py); the
# early printings had none, the ring goes on every such copy all the same
EASY = json.loads((bc.DATA / "easy_mode.json").read_text(encoding="utf-8")) if (bc.DATA / "easy_mode.json").exists() else {}


def gold_ring(img, layout, _cache={}):
    """A copy of the card (uint8) with the golden ring round its set icon."""
    if "r" not in _cache:
        _cache["r"] = cv2.imread(str(ENC / "gold_ring.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    ring = _cache["r"]
    cx, cy = bc.master_xy(layout, *LAYOUT[layout]["disc"])
    h, w = ring.shape[:2]
    L = bc.final_matrix(layout)[:2, :2]  # the ring narrowed with the disc it goes round
    c = np.array([cx, cy]) - L @ [w / 2, h / 2]
    M = np.float32(np.hstack([L, c[:, None]]))
    full = cv2.warpAffine(ring, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR)
    a = full[..., 3:] / 255
    return (img * (1 - a) + full[..., :3] * a).clip(0, 255).astype(np.uint8)


def set_number(img, layout, n, total):
    """A copy of the card (uint8) with its number in the set, "n/total", on the plate under the disc."""
    x, base = bc.master_xy(layout, *LAYOUT[layout]["set_number"])  # drawn on the finished card
    base += NUMBER_DROP
    m = Image.new("L", (img.shape[1], img.shape[0]), 0)
    ImageDraw.Draw(m).text((x, base), f"{n}/{total}", font=bc.font("r", NUMBER_SIZE), fill=255, anchor="ms")
    a = np.array(m, np.float32)[..., None] / 255
    return (img * (1 - a) + np.array(NUMBER_WHITE, np.float32) * a).clip(0, 255).astype(np.uint8)


# ---------- text ----------

def layout_text(card, layout, size):
    if layout not in LAYOUT:
        return bc_layout_text(card, layout, size)
    burden = layout in bc.TRAIT_TOP  # (set while a burden is built)
    plain = dict(card, victory=None, traits=None if burden else card.get("traits"))
    blocks, y = bc_layout_text(plain, layout, size)
    if burden and (card.get("traits") or "").strip():  # its trait line pinned under the banner, apart from the text
        blocks = bc_layout_text({"traits": card["traits"]}, layout, size)[0][:1] + blocks
    x0, x1, top, bottom = bc.TEXT_BOX[layout]  # (build() sets it on the finished card)
    if card.get("shadow"):
        y += size * 0.3
        blocks.append((("divider", (x0 + x1) / 2, y), size))
        y += DIVIDER.shape[0] + size * 0.3
        lead = size * bc.LEAD
        for para in [p for p in card["shadow"].split("\n") if p.strip()]:
            t = bc.typographic(para)
            lines, y = bc.wrap(bc.token_space_fix(t, bc.tokens(t, "i")), size, lambda _y: x0, x1, y, lead)
            blocks.append((lines, size))
    if card.get("victory") and layout not in VICTORY_BOX and not plate_ok(card, layout):
        y += size * 0.2
        v = f"Victory {card['victory']}."
        lines, _ = bc.wrap(bc.token_space_fix(v, bc.tokens(v, "b")), size, lambda _y: x0, x1, y, size * bc.LEAD)
        right = []
        for ly, items in lines:
            width = items[-1][0] + items[-1][2] - items[0][0]
            right.append((ly, [(x + x1 - width - items[0][0], t, w) for x, t, w in items]))
        blocks.append((right, size))
        y += size * bc.LEAD
    if LAYOUT[layout].get("centred") and y < bottom and not burden:  # treachery, location: the text sits mid-box
        d = (bottom - y) / 2
        blocks = [((("divider", ls[1], ls[2] + d) if isinstance(ls, tuple) else [(ly + d, it) for ly, it in ls]), sz)
                  for ls, sz in blocks]
    if card["code"] in SCAN_INK:  # the text keeps clear of the scan's symbol at the bottom left: counted as
        y += max(0, bottom - SCAN_INK_TEXT_BOTTOM)  # overflowing past that line, so the size fit goes smaller
    return blocks, y


def draw_tokens(mask, lines, size):
    if isinstance(lines, tuple) and lines[0] == "divider":
        _, cx, top = lines
        h, w = DIVIDER.shape
        x0, y0 = int(round(cx - w / 2)), int(round(top))
        m = np.array(mask, np.float32)
        m[y0:y0 + h, x0:x0 + w] = np.maximum(m[y0:y0 + h, x0:x0 + w], DIVIDER * 255)
        mask.paste(Image.fromarray(m.astype(np.uint8)))
        return
    bc_draw_tokens(mask, lines, size)


def set_icon(pack, _cache={}):
    """The pack's icon for the footer; standalone scenario packs have no player cards, so no icon
    averaged from them (seticons.py): the footer goes without one."""
    if not (bc.OUT / "seticons" / f"{pack}.png").exists():
        if pack not in _cache:
            print(f"  no pack icon for {pack}: footer without it")
            _cache[pack] = np.zeros((10, 10), np.float32)
        return _cache[pack]
    return bc_set_icon(pack)


def obj_stat_clean(layout, _cache={}):
    """(slots, levels) for build_cards.stat_holes_clean: the stat rows, and how light the scans'
    parchment is behind each (as build_cards.stat_levels)."""
    if layout not in _cache:
        lum = lambda c: c.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])
        files = sorted((ENC / "aligned" / layout).glob("*.png"))
        levels = {}
        for stat, cx, base in OBJ_STATS:
            vals = [np.percentile(lum(bc.read(p)[base - 100:base + 5, cx - 30:cx + 30, :3]), 75) for p in files]
            levels[stat] = float(np.median(vals))
        _cache[layout] = (OBJ_STATS, levels)
    return _cache[layout]


for _l in OBJ_HP:
    bc.STAT_CLEAN[_l] = lambda _l=_l: obj_stat_clean(_l)

# build_cards.py's functions, with the encounter parts put in front
bc_set_icon = bc.set_icon
bc.set_icon = set_icon
bc_numbers, bc_layout_text, bc_draw_tokens = bc.numbers, bc.layout_text, bc.draw_tokens
bc.numbers, bc.layout_text, bc.draw_tokens = numbers, layout_text, draw_tokens
# burdens: the template treasures_other.py made from the 12 saga burdens and 2 burden treasures
bc.template_path = lambda layout, sphere: (bc.OUT / "treasures" / "burden.png" if sphere == "burden"
                                           else ENC / "templates" / f"{layout}_{sphere}.png")
for _l, _v in LAYOUT.items():
    bc.TITLE_AREA[_l], bc.TITLE_MAX_W[_l], bc.TEXT_BOX[_l] = _v["title_area"], _v["title_max_w"], _v["text_box"]
    bc.TITLE_M["layouts"][_l] = _v["title"]


def main():
    built = 0
    for path, e, c, layout, sphere in cards(tuple(ENCOUNTER_LAYOUTS) + SAGA):
        if layout not in BUILD or e["errata"]:
            continue
        if ONLY and not e["code"].startswith(ONLY):
            continue
        aligned = ENC / "aligned" / layout / (file_stem(e) + ".png")
        if not aligned.exists():
            continue
        card = prepared(e["code"], FIXES.get(e["code"], []), EXTRA.get(e["code"]))
        card["text"] = side_a(card.get("text"))
        for f in ("text", "shadow"):
            card[f] = hob_text(card.get(f), card["name"])
        card["flavor"] = hob_text(card.get("flavor"), traits=False)
        card["pack_code"] = rdb_pack(card)
        if sphere in OWN_TEXT_BOX:  # a card that is its own template (own_templates.py): its frame's box
            saved = bc.TEXT_BOX[layout]
            bc.TEXT_BOX[layout] = OWN_TEXT_BOX[sphere]
            try:
                img, size = bc.build(card, aligned)
            finally:
                bc.TEXT_BOX[layout] = saved
        elif sphere == "burden" or layout in SAGA:  # below the chains that hang over the box (x0, x1, top, bottom)
            saved = bc.TEXT_BOX[layout]
            if sphere == "burden":
                bc.TEXT_BOX[layout] = BURDEN_TEXT_BOX
            bc.TRAIT_TOP[layout] = SAGA_TRAIT_TOP.get(layout) if layout in SAGA else BURDEN_TRAIT_TOP
            try:
                img, size = bc.build(card, aligned)
            finally:
                bc.TEXT_BOX[layout] = saved
                bc.TRAIT_TOP.pop(layout, None)
        else:
            img, size = bc.build(card, aligned)
        rel = Path(e["path"]).relative_to(bc.ROOT).with_suffix("")
        # one file per copy in the encounter set, numbered on: 4/14, 5/14, 6/14 ("<name> (1)" .. "(3)")
        copies = [(rel, None)]
        if card["code"] in SET_NUMBER and "disc" in LAYOUT[layout] and sphere != "burden" and layout not in SAGA:
            n, total = SET_NUMBER[card["code"]]
            q = card.get("quantity") or 1
            copies = [(rel if q == 1 else rel.with_name(f"{rel.name} ({k + 1})"), (n + k, total)) for k in range(q)]
        golden = EASY.get(card["code"], 0) if "disc" in LAYOUT[layout] and sphere != "burden" and layout not in SAGA else 0
        for k_, (r_, num) in enumerate(copies):
            out_img = set_number(img, layout, *num) if num else img
            if k_ >= len(copies) - golden:  # the last copies are the golden ones
                out_img = gold_ring(np.asarray(out_img, np.uint8), layout)
            if k_ == 0:  # the first copy against the scan; its number too (a wrong set total shows here)
                x, base = bc.master_xy(layout, *LAYOUT[layout].get("set_number", (0, 0)))
                x, base = int(round(x)), int(round(base))
                bc.deviation(out_img, aligned, layout, sphere, aligned.stem,
                             (x - 40, base - 28, x + 40, base + 6) if num else None)
            for sub, opts in bc.FORMATS.items():
                out = bc.card_path(r_, sub)
                out.parent.mkdir(parents=True, exist_ok=True)
                bc.save(out, out_img, **opts)
        built += 1
        print(f"{aligned.stem:45} text {size}px", flush=True)
    print(built, "cards built")
    bc.write_deviation(ENC / "deviation_encounter.csv")


if __name__ == "__main__":
    main()
