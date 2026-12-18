"""Card lookup for every script: which RingsDB card a file is, its layout and sphere.

Scans are indexed by manifest.py (data/manifest.json). Files made from them (aligned scans,
cards) are named "<code> - <name>[ (errata)].<ext>", where code is RingsDB's five-digit card
code (01001 = Core Set #1, Aragorn; saga boxes have six digits), so card_of(path) finds the card again.
"""
import json
import os
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LAYOUTS = ("hero", "ally", "event", "attachment", "treasure")  # the card types with their own template
# treasure: the saga boons, attachments in a silver frame with a "BOON" banner. Their own
# template, but every position (title, cost, text box) is the attachment's: they are aligned to
# the attachment reference and borrow its slots
SAME_AS = {"treasure": "attachment"}
REFERENCE = {"hero": "01001", "ally": "01014", "event": "01023", "attachment": "01040", "treasure": "01040"}
NOT_BOON = {"143021", "144015", "144014"}  # treasures in other frames: burdens (treachery), a boon event

CARDS = {c["code"]: c for c in json.loads((DATA / "all_cards.json").read_text(encoding="utf-8"))}
# data/overrides.json: your own values, per card code and RingsDB field, put over RingsDB's when a
# card is built ({"01001": {"text": "...", "cost": "3"}}); keys starting with "_" are notes.
# The environment's OVERRIDES (files, separated by ";") lays further files on top, field by field,
# e.g. OVERRIDES=../data/ancient_mathoms.json for the Ancient Mathoms cards
OVERRIDES = {}
for _f in [DATA / "overrides.json"] + [Path(p) for p in os.environ.get("OVERRIDES", "").split(";") if p]:
    if _f.exists() or _f != DATA / "overrides.json":
        for _code, _fields in json.loads(_f.read_text(encoding="utf-8")).items():
            if not _code.startswith("_"):
                OVERRIDES.setdefault(_code, {}).update({k: v for k, v in _fields.items() if not k.startswith("_")})
for _code in OVERRIDES:
    assert _code in CARDS, f"overrides.json: no card {_code}"
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))


def layout_of(card):
    if card["type_code"] == "treasure":
        return "treasure-other" if card["code"] in NOT_BOON else "treasure"
    return card["type_code"]


def sphere_of(card):
    return "boon" if card["type_code"] == "treasure" else card["sphere_code"]


def geometry(layout):
    """The layout whose positions this layout uses."""
    return SAME_AS.get(layout, layout)


def alias(*tables):
    """Give the layouts in SAME_AS the entries of the layout they copy, in per-layout tables."""
    for t in tables:
        for new, old in SAME_AS.items():
            if old in t and new not in t:
                t[new] = t[old]


def prepared(code, fixes=(), extra=None):
    """The card as it is built: RingsDB's data, the typo fixes (field, wrong, right), the script's own
    additions (extra: field -> value, where RingsDB lacks something), then data/overrides.json.
    A fix or addition for a field that overrides.json sets is skipped."""
    card = dict(CARDS[code])
    mine = OVERRIDES.get(code, {})
    for field, bad, good in fixes:
        if field in mine:
            continue
        assert bad in (card.get(field) or ""), f"{code}: fix no longer matches: {bad}"
        card[field] = card[field].replace(bad, good)
    for field, value in (extra or {}).items():
        if field not in mine:
            card[field] = value
    card.update(mine)
    return card


def code_of(path):
    return Path(path).name.split(" - ")[0]


def card_of(path):
    return CARDS[code_of(path)]


def file_stem(entry):
    """Name for files made from a scan: code, card name, errata mark."""
    name = re.sub(r'[<>:"/\\|?*]', "_", entry["name"])
    return f"{entry['code']} - {name}" + (" (errata)" if entry["errata"] else "")


def cards(layouts=LAYOUTS):
    """Yield (scan path, manifest entry, card, layout, sphere) for every scan of these layouts."""
    for e in MANIFEST:
        c = CARDS[e["code"]]
        if layout_of(c) in layouts:
            yield Path(e["path"]), e, c, layout_of(c), sphere_of(c)
