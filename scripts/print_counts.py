"""print_counts.py - a copies.txt in every pack folder of the built cards: which image goes in
which numbered slot, fronts and backs, as MPC (makeplayingcards.com) numbers its boxes ("2-4 - <card>").

Usage: python print_counts.py <data> <built cards root> [--dry]
  --dry: print the lists instead of writing copies.txt

A pack folder is one with a Player, Encounter or Quest folder in it. Counts:
- player cards: RingsDB's quantity (data/all_cards.json), found through data/manifest.json
- encounter cards: every file once (the copies "(1)", "(2)" ... differ: each has its own set number)
- double-sided cards, their fronts last among the fronts and their backs in the same order after the
  player and encounter backs: quest stages (data/quest_manifest.json; a stage sharing another card's
  side A gets that side's copy saved under its own number, quest.py), campaign cards
  (data/campaign_manifest.json), contracts (Side A / Side B) and a player card whose side B is an
  encounter card kept beside it (Sméagol / Gollum). Errata scans: the plain one is used.
"""
import json
import re
import sys
from pathlib import Path, PurePath

DRY = "--dry" in sys.argv
sys.argv = [a for a in sys.argv if a != "--dry"]
DATA, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
SCANS = "Enhanced Proxies"
KINDS = ("Player", "Encounter", "Quest")


def rel(path):
    """A manifest path from the collection's root, lower case, '/' separated, no extension."""
    parts = PurePath(path.replace("\\", "/")).with_suffix("").parts
    return "/".join(parts[parts.index(SCANS) + 1:]).lower()


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


quantity = {c["code"]: c.get("quantity") or 1 for c in load("all_cards.json")}
player_code = {rel(e["path"]): e["code"] for e in load("manifest.json")}

# double-sided cards: (front, back) as manifest paths (rel)
PAIRS = []
quest = [e for e in load("quest_manifest.json") if not e["errata"]]
by_code = {}
for e in quest:
    by_code.setdefault(e["code"], {})[e["side"]] = e
shared_owner = {}  # a shared side A's own code, when another card uses its A
for e in quest:
    if e["side"] == "B":
        if e.get("shared_a"):
            a = rel(e["shared_a"])
            num_a, num_b = a.rsplit("/", 1)[1].split(" ")[0], rel(e["path"]).rsplit("/", 1)[1].split(" ")[0]
            folder, name = a.rsplit("/", 1)
            own = by_code.get(e["code"], {}).get("A")
            PAIRS.append((rel(own["path"]) if own else folder + "/" + name.replace(num_a, num_b, 1), rel(e["path"])))
        elif "A" in by_code[e["code"]]:
            PAIRS.append((rel(by_code[e["code"]]["A"]["path"]), rel(e["path"])))
camp = {}
for e in load("campaign_manifest.json"):
    if not e["errata"]:
        camp.setdefault(e["code"], {})[e["side"]] = rel(e["path"])
PAIRS += [(s["A"], s["B"]) for s in camp.values() if "A" in s and "B" in s]
# the encounter side of a two-sided player card, kept with the player cards (Sméagol 072 / Gollum 073):
# the back of the player card numbered one before it in that folder
_player = {(rel(e["path"]).rsplit("/", 1)[0], e["position"]): rel(e["path"]) for e in load("manifest.json")}
for e in load("encounter_manifest.json"):
    folder = rel(e["path"]).rsplit("/", 1)[0]
    if folder.endswith("/player") and (folder, e["position"] - 1) in _player:
        PAIRS.append((_player[(folder, e["position"] - 1)], rel(e["path"])))
FRONT_OF = {b: a for a, b in PAIRS}
SHARED_SOURCES = {rel(e["shared_a"]) for e in quest if e.get("shared_a")}
BACKS = set(FRONT_OF)


def pack_lines(pack, base):
    """base: the pack folder's path from the collection's root (lower case)."""
    player, encounter, doubles, notes = [], [], [], []
    files = sorted(p for k in KINDS if (pack / k).is_dir() for p in (pack / k).rglob("*.jpg"))
    have = {base + "/" + "/".join(f.relative_to(pack).with_suffix("").parts).lower(): f for f in files}
    shown = lambda f: "/".join(f.relative_to(pack).with_suffix("").parts[1:])  # without Player/Encounter/Quest
    used = set()
    for key, f in have.items():
        if key in BACKS:
            front = have.get(FRONT_OF[key])
            if front is None:
                notes.append(f"?? no side A built for {shown(f)}")
                continue
            doubles.append((shown(front), shown(f)))
            used |= {key, FRONT_OF[key]}
    for key, f in have.items():
        if key in used or "(errata)" in f.stem.lower():
            continue
        m = re.match(r"^(.*) \(Side A\)$", f.stem)  # contracts
        if m:
            b = f.with_name(f"{m[1]} (Side B).jpg")
            if b.exists():
                doubles.append((shown(f), shown(b)))
            else:
                notes.append(f"?? no Side B for {shown(f)}")
            continue
        if f.stem.endswith("(Side B)"):
            continue
        kind = f.relative_to(pack).parts[0]
        if kind == "Player":
            code = player_code.get(key)
            if code is None:
                notes.append(f"?? not in the manifest, 1 copy assumed: {shown(f)}")
            player.append((quantity.get(code, 1), shown(f)))
        elif kind == "Encounter":
            encounter.append((1, shown(f)))
        elif key in SHARED_SOURCES:
            pass  # a side A whose cards are all printed through the copies of other numbers
        else:
            notes.append(f"?? no side B known, printed one-sided: {shown(f)}")
            encounter.append((1, shown(f)))
    doubles.sort()
    # MPC numbers its boxes: every line is the slot (or slot range) and the image that goes there
    slot = [0]

    def span(n, name):
        a, slot[0] = slot[0] + 1, slot[0] + n
        return f"{a} - {name}" if n == 1 else f"{a}-{slot[0]} - {name}"
    lines = ["fronts:"]
    lines += [span(n, name) for n, name in player + encounter]
    lines += [span(1, a) for a, _ in doubles]
    lines += ["", "backs:"]
    slot = [0]
    for label, group in (("Player back", player), ("Encounter back", encounter)):
        if group:
            lines.append(span(sum(n for n, _ in group), label))
    lines += [span(1, b) for _, b in doubles]
    total = sum(n for n, _ in player + encounter) + len(doubles)
    lines += ["", f"total: {total} cards"]
    if notes:
        lines += ["", "notes:"] + notes
    return lines, total, notes


def collection_base(pack):
    """The pack folder's path as in the collection: Ancient Mathoms (and its Version B) stripped off."""
    parts = list(pack.relative_to(ROOT).parts)
    while parts and not re.match(r"^\d\d - ", parts[0]):
        parts = parts[1:]
    return "/".join(parts).lower()


def main():
    packs = sorted({p.parent for k in KINDS for p in ROOT.rglob(k)  # not in Ancient Mathoms (user, 2026-12-24)
                    if p.is_dir() and "Ancient Mathoms" not in p.relative_to(ROOT).parts})
    total = 0
    for pack in packs:
        lines, n, notes = pack_lines(pack, collection_base(pack))
        if DRY:
            print(f"== {pack.relative_to(ROOT)}\n" + "\n".join(lines))
        else:
            (pack / "copies.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        total += n
        print(f"{n:5d}  {pack.relative_to(ROOT)}" + (f"   ({len(notes)} notes)" if notes else ""))
    print(f"{len(packs)} packs, {total} cards")


if __name__ == "__main__":
    main()
