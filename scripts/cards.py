"""Card lookup for every script: which RingsDB card a file is, its layout and sphere.

Scans are indexed by manifest.py (data/manifest.json). Files made from them (aligned scans,
cards) are named "<code> - <name>[ (errata)].<ext>", where code is RingsDB's five-digit card
code (01001 = Core Set #1, Aragorn; saga boxes have six digits), so card_of(path) finds the card again.
Encounter cards come from Hall of Beorn (encounter_manifest.py: data/encounter_cards.json and
data/encounter_manifest.json), keyed "<pack>-<position>" (Core-092), which never collides with a
RingsDB code. Their layouts are in ENCOUNTER_LAYOUTS; their work files go to out/encounter.
"""
import json
import os
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LAYOUTS = ("hero", "ally", "event", "attachment", "treasure", "treasure-hobbit")  # the card types with their own template
# treasure: the saga boons, attachments in a silver frame with a "BOON" banner. Their own
# template, but every position (title, cost, text box) is the attachment's: they are aligned to
# the attachment reference and borrow its slots
# treasure-hobbit: the Hobbit boxes' treasures (Sting, The Arkenstone, ...), a gold attachment frame
# with a "TREASURE" banner and the encounter set's icon where the sphere icon is. Their scans sit in
# the Encounter folders; aligned to Sting, positions borrowed from the attachment
SAME_AS = {"treasure": "attachment", "treasure-hobbit": "attachment"}
HOBBIT_PACKS = {"OHaUH", "OtD"}
REFERENCE = {"hero": "01001", "ally": "01014", "event": "01023", "attachment": "01040", "treasure": "01040",
             "treasure-hobbit": "131020"}
NOT_BOON = {"143021", "144015", "144014", "01132"}  # treasures in other frames: burdens (treachery), a boon event
# encounter cards: Hall of Beorn type -> layout (the frame). Ships use the enemy and objective-ally
# frames; objective-heroes the objective-ally frame. Encounter allies, attachments, events and side
# quests: not yet
ENCOUNTER_LAYOUT = {"enemy": "enemy", "ship-enemy": "enemy", "location": "location",
                    "objective-location": "objective-location", "treachery": "treachery",
                    "objective": "objective", "objective-ally": "objective-ally",
                    "objective-hero": "objective-hero", "ship-objective": "objective-ally"}
# rare types in another type's frame with only their banner's word different: the frame's layout,
# and as "sphere" their own type, so they stay out of that frame's template (banner_templates.py)
VARIANTS = {"ship-objective": "objective-ally", "ship-enemy": "enemy"}
ENCOUNTER_LAYOUTS = ("enemy", "location", "objective-location", "treachery", "objective", "objective-ally",
                     "objective-ally-boon", "objective-hero")
REFERENCE.update({"enemy": "Core-090", "location": "Core-094", "objective-location": "AtE-068",
                  "treachery": "Core-092", "objective": "Core-108", "objective-ally": "CatC-037",
                  "objective-ally-boon": "CatC-037", "objective-hero": "CatC-037"})
# objective-heroes (The Sands of Harad): a gold frame of their own, the objective-ally's positions
# saga boons among the objective-allies: a BOON banner where the set icon disc is, otherwise the
# objective-ally frame (same positions)

CARDS = {c["code"]: c for c in json.loads((DATA / "all_cards.json").read_text(encoding="utf-8"))}
if (DATA / "encounter_cards.json").exists():
    _enc = {c["code"]: c for c in json.loads((DATA / "encounter_cards.json").read_text(encoding="utf-8"))}
    assert not _enc.keys() & CARDS.keys(), "encounter keys collide with RingsDB codes"
    CARDS.update(_enc)
# data/extra_cards.json: scans no manifest lists (card data typed from the scan where Hall of Beorn has
# none), with the layouts the user gave. Only with EXTRA_CARDS=1, so templates and averages leave them out
EXTRA_CARDS = (json.loads((DATA / "extra_cards.json").read_text(encoding="utf-8"))
               if os.environ.get("EXTRA_CARDS") and (DATA / "extra_cards.json").exists() else {})
CARDS.update({c["code"]: c for c in EXTRA_CARDS.get("cards", [])})
for _code, _fields in EXTRA_CARDS.get("fields", {}).items():
    if not _code.startswith("_"):
        CARDS[_code] = dict(CARDS[_code], **_fields)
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
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf-8")) + EXTRA_CARDS.get("player", [])
ENCOUNTER_MANIFEST = (json.loads((DATA / "encounter_manifest.json").read_text(encoding="utf-8"))
                      if (DATA / "encounter_manifest.json").exists() else [])
# the standalone scenarios are left out: their scans were not cleaned up like the rest, so they are
# neither built nor part of any template, digit or icon average
STANDALONE_FOLDERS = ("21 - Standalone Scenarios", "23 - The Hunt for the Dreadnaught")
ENCOUNTER_MANIFEST = [e for e in ENCOUNTER_MANIFEST if not any(f"\\{d}\\" in e["path"] or f"/{d}/" in e["path"]
                                                                for d in STANDALONE_FOLDERS)]
ENCOUNTER_MANIFEST += EXTRA_CARDS.get("encounter", [])


def is_encounter(card):
    return "hob_code" in card


def layout_of(card):
    if card.get("x_layout"):  # extra_cards.json: a card that is its own template (own_templates.py)
        return card["x_layout"]
    if is_encounter(card):
        layout = ENCOUNTER_LAYOUT.get(card["type_code"])
        if card["type_code"] == "objective" and card.get("subtype_code") == "burden":
            return "objective-burden"  # the saga's objectives in the burden frame (saga_objectives.py)
        if card["type_code"] == "objective" and card["name"] == "The One Ring":
            return "objective-ring"    # the same frame, its gold title bar the scan's own
        return layout + "-boon" if layout == "objective-ally" and card.get("subtype_code") == "boon" else layout
    if card["type_code"] == "treasure":
        if card.get("pack_code") in HOBBIT_PACKS:
            return "treasure-hobbit"
        return "treasure-other" if card["code"] in NOT_BOON else "treasure"
    return card["type_code"]


def sphere_of(card):
    if card.get("x_sphere"):  # extra_cards.json: a card that is its own template (own_templates.py)
        return card["x_sphere"]
    if is_encounter(card):  # the types in VARIANTS: their own banner, their own template (banner_templates.py)
        if card["type_code"] == "treachery" and card.get("subtype_code") == "burden":
            return "burden"  # the sagas' burdens: a red frame of their own (out/treasures/burden.png)
        return card["type_code"] if card["type_code"] in VARIANTS else "encounter"
    if card["type_code"] == "treasure":
        return "treasure" if card.get("pack_code") in HOBBIT_PACKS else "boon"
    return card["sphere_code"]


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
    if not card.get("flavor") and code in HOB_FLAVOR:  # RingsDB lacks it, Hall of Beorn has it
        card["flavor"] = HOB_FLAVOR[code]
    for field in ("text", "shadow"):  # (Sunny), (Cloudy, Rainy, or Stormy): the cards print icons
        if card.get(field):
            card[field] = WEATHER.sub(lambda m: re.sub(r"Sunny|Cloudy|Rainy|Stormy",
                                                       lambda w: f"[{w.group(0).lower()}]", m.group(0)), card[field])
    if card.get("text") and not is_encounter(card):
        # trait words RingsDB left plain (it marks most): bold italic as printed, not inside a name
        parts = re.split(r"(<b>.*?</b>|<i>.*?</i>)", card["text"], flags=re.S)
        card["text"] = "".join(p if p.startswith("<") else mark_traits(p, card["name"]) for p in parts)

        # a trigger after a full stop starts a new paragraph on the printed cards; RingsDB sometimes
        # runs it on ("Attach to Radagast. <b>Action</b>: ...")
        card["text"] = TRIGGER_BREAK.sub(r"\1\n\2", card["text"])
    return card


# flavour text missing from RingsDB, from Hall of Beorn (28 player cards; source line as <cite>)
HOB_FLAVOR = json.loads((DATA / "hob_player_flavor.json").read_text(encoding="utf-8"))
# and the encounter cards' (missing from Hall of Beorn's export, read from its card pages by
# hob_flavor.py; "\n-Source" as the export writes it); their codes ("SaF-152") never clash
if (DATA / "hob_encounter_flavor.json").exists():
    HOB_FLAVOR.update(json.loads((DATA / "hob_encounter_flavor.json").read_text(encoding="utf-8")))
# trait words set bold italic where RingsDB left them plain; not after or before another capitalised
# word (Hungry Creature, Goblin Sniper) nor "<word> of" (Master of the Hunt)
PLAYER_TRAIT = re.compile(r"(?<![\w~])(Orc|Dwarf|Eagle|Dragon|Hobbit|Condition|Creature|Silvan|Ship|Item|"
                          r"Song|Weapon|Dale|Istari|Gondor|Rohan|Master)(?![\w'’-])")


def mark_traits(s, name=""):
    own = [(m.start(), m.end()) for m in re.finditer(re.escape(name), s)] if name else []

    def one(m):
        before, after = s[:m.start()], s[m.end():]
        if any(a <= m.start() < b for a, b in own) or re.search(r"[A-Z][\w'’-]* (?:of (?:the )?)?$", before) or re.match(r" (?:[A-Z]|of )", after):
            return m.group(0)
        return f"<b><i>{m.group(0)}</i></b>"
    return PLAYER_TRAIT.sub(one, s)
# the Grey Havens' sailing weather, written out by Hall of Beorn; out/icons/<word>.png (weather_icons.py)
WEATHER = re.compile(r"\((?:(?:Sunny|Cloudy|Rainy|Stormy)(?:, | or |, or )?)+\)")
TRIGGER_BREAK = re.compile(r'([.!?)\]"”]) +(<b>[A-Z][A-Za-z\' -]{1,30}(?::</b>|</b>:))')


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
    for e in MANIFEST + ENCOUNTER_MANIFEST:
        c = CARDS[e["code"]]
        if layout_of(c) in layouts:
            yield Path(e["path"]), e, c, layout_of(c), sphere_of(c)
