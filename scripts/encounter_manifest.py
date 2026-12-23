"""Index the encounter card scans: which Hall of Beorn card each scan is.

RingsDB has only player cards; the encounter cards come from Hall of Beorn's export
(https://hallofbeorn.com/Export/Cards, RingsDB's field names plus engagement_cost, threat_strength,
quest_points, shadow, encounter_set). Its codes collide with RingsDB's (02001 is a quest there and
Bilbo here) and repeat, so encounter cards are keyed "<HoB pack code>-<position>" (Core-092), with a
side letter for double-sided cards (TDH-006a).

Scans: <root>/<pack or cycle>/[<nn> - <pack>/]Encounter/[<set>/]<NNN>[a|b] - <name>[ (errata)].jpg
The pack folder's name is matched to a Hall of Beorn pack, NNN to the position; where the name
there differs, or the file has no number, the card of that name in the pack is taken.
Run: encounter_manifest.py ROOT DATA [HoB export]
  with the export: writes data/encounter_cards.json (the encounter cards of the export, keyed)
  always: writes data/encounter_manifest.json and prints what did not match
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
PLAYER_TYPES = {"hero", "ally", "attachment", "event", "treasure", "contract", "player-side-quest"}


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s.replace("_", "'"))


if len(sys.argv) > 3:  # a fresh export: keep its encounter cards, keyed
    export = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    keyed, seen = {}, Counter()
    for c in export:
        if c["type_code"] == "quest" or c["type_code"] in PLAYER_TYPES and not c.get("encounter_set"):
            continue  # player cards come from RingsDB; quest cards are a later step
        key = f"{c['pack_code']}-{c['position']:03d}"
        seen[key] += 1
        if seen[key] > 1:  # the second side of a double-sided card (ships), or a repeat
            first = keyed.pop(key) if key in keyed else None
            if first is not None:
                keyed[key + "a"] = dict(first, code=key + "a")
            key += "abcdefgh"[seen[key] - 1]
        keyed[key] = dict(c, hob_code=c["code"], code=key)
    (DATA / "encounter_cards.json").write_text(json.dumps(list(keyed.values()), indent=0, ensure_ascii=False),
                                               encoding="utf-8")
    print(len(keyed), "encounter cards written")

cards = json.loads((DATA / "encounter_cards.json").read_text(encoding="utf-8"))
pack_by_name = {}
for c in cards:
    pack_by_name.setdefault(norm(c["pack_name"]), c["pack_code"])
    pack_by_name.setdefault(norm(re.sub(r"^The Hobbit: ", "", c["pack_name"])), c["pack_code"])
by_pos, by_name = defaultdict(list), defaultdict(list)
for c in cards:
    by_pos[(c["pack_code"], c["position"])].append(c)
    by_name[(c["pack_code"], norm(c["name"]))].append(c)

out, problems = [], []
# the encounter side of a two-sided player card sits with the player cards: "073 - Gollum (Enemy).jpg"
# (side A is the hero Sméagol, 072); "(Enemy)" left out of the name
SCANS = sorted(ROOT.glob("**/Encounter/**/*.jpg")) + sorted(ROOT.glob("**/Player/* (Enemy).jpg"))
for f in SCANS:
    parts = f.relative_to(ROOT).parts
    folder = parts[parts.index("Encounter" if "Encounter" in parts else "Player") - 1]
    pack = pack_by_name.get(norm(re.sub(r"^\d+ - ", "", folder)))
    if pack is None:
        problems.append(f"no pack for folder {folder}: {f.name}")
        continue
    m = re.match(r"(?:(\d+)([ab]?)\s*-\s*)?(.*?)(_\d+)?( \(errata\))?$", f.stem.removesuffix(" (Enemy)"))
    pos, side, name, copy, errata = m.group(1), m.group(2), m.group(3), m.group(4), bool(m.group(5))
    if copy:
        problems.append(f"second copy, skipped: {f.relative_to(ROOT)}")
        continue
    cand = by_pos.get((pack, int(pos)), []) if pos else []
    if side:
        cand = [c for c in cand if c["code"].endswith(side)]
    c = max(cand, key=lambda c: SequenceMatcher(None, norm(name), norm(c["name"])).ratio(), default=None)
    if c is None or SequenceMatcher(None, norm(name), norm(c["name"])).ratio() < 0.8:
        named = by_name.get((pack, norm(name)), [])
        if len(named) == 1:
            c = named[0]
        else:
            problems.append(f"no card {pack} #{pos} '{name}'" + (f" (there: '{c['name']}')" if c else ""))
            continue
    out.append({"path": str(f), "pack": pack, "position": c["position"], "errata": errata, "code": c["code"],
                "type": c["type_code"], "encounter_set": c.get("encounter_set"), "name": c["name"]})

(DATA / "encounter_manifest.json").write_text(json.dumps(out, indent=0, ensure_ascii=False), encoding="utf-8")
print(len(out), "scans indexed")
print(Counter(e["type"] for e in out if not e["errata"]).most_common())
for p in problems:
    print(" ", p)
