"""Quest cards: match every quest stage scan in the collection's Quest folders to its Hall of Beorn
quest card and the side it shows -> data/quest_manifest.json; the quest cards themselves, keyed
"<HoB pack code>-<position>" like the encounter cards, -> data/quest_cards.json.

Scans: <root>/<pack or cycle>/[<nn> - <pack>/]Quest/<NNN> - <stage><side> - <name>[ (errata)].jpg,
e.g. "119 - 1A - Flies and Spiders.jpg". Side letters A/B; a card with C/D (E/F, G/H) is the second
(third, fourth) card of that stage number, e.g. 3C/3D. Branching stages have one side A and several
cards that are only a side B, each with its own number and title (Khazad-dum 070 "2A - Search for an
Exit", 070 "2B - Heading Down", 071 "2B - Heading Up", ...; Mount Gundabad 2B..2H): a letter whose
pair letter is on the same number is that side, otherwise only A is a side A. Such a card shares the
side A scan ("shared_a"). Hall of Beorn names a card by side A, so a side B scan of another title is
taken when its number has one card. The campaign cards (campaign_manifest.py) and the other files in
the Quest folders are left out and listed.
Run: quest_manifest.py DATA HOB_EXPORT [SCANS]
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

DATA, EXPORT = Path(sys.argv[1]), Path(sys.argv[2])
SCANS = Path(sys.argv[3] if len(sys.argv) > 3 else "D:/LotR LCG/Enhanced Proxies")
LEFT_OUT = ("21 - Standalone Scenarios", "23 - The Hunt for the Dreadnaught")  # other prints (as
# cards.STANDALONE_FOLDERS): later, if at all
NAME = re.compile(r"^(\d+) ?- ?(\d+)([A-H]) - (.*?)(_\d+)?( \(errata\))?$")


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s.replace("_", "'"))


def split_sides(text):
    """Hall of Beorn's '<b>Side A</b> ... <b>Side B</b> ...' (C/D, E/F on a stage's other cards) -> (A, B)."""
    m = re.match(r"(?s)\s*<b>Side [ACEG]</b>\s*(.*?)\s*(?:<b>Side [B-H]</b>\s*(.*))?$", text or "")
    if not m or not m[0].lstrip().startswith("<b>Side"):
        return (text or "").strip(), ""
    return m[1].strip(), (m[2] or "").strip()


def main():
    export = json.loads(EXPORT.read_text(encoding="utf-8"))
    quests = {}
    for c in export:
        if c["type_code"] != "quest":
            continue
        key = f"{c['pack_code']}-{c['position']:03d}"
        if key in quests and quests[key]["name"] == c["name"]:
            continue  # listed twice (TBR-022)
        if key in quests:  # two cards on one position (TRotK 73..77): told apart by name
            key += next(s for s in "bcd" if key + s not in quests)
        a, b = split_sides(c["text"])
        quests[key] = dict(c, hob_code=c["code"], code=key, text_a=a, text_b=b)
    (DATA / "quest_cards.json").write_text(json.dumps(list(quests.values()), indent=0, ensure_ascii=False),
                                           encoding="utf-8")

    pack_by_name = {}
    for c in export:
        for n in (c["pack_name"], re.sub(r"^The Hobbit: ", "", c["pack_name"])):
            pack_by_name.setdefault(norm(n), c["pack_code"])
    by_pos, by_name = defaultdict(list), defaultdict(list)
    for q in quests.values():
        by_pos[(q["pack_code"], q["position"])].append(q)
        by_name[(q["pack_code"], norm(q["name"]))].append(q)
    campaign = {e["path"] for e in json.loads((DATA / "campaign_manifest.json").read_text(encoding="utf-8"))}

    out, skipped, problems = [], [], []
    files = []
    for p in sorted(SCANS.glob("**/Quest/*.jpg")):
        if str(p) in campaign:
            continue
        if p.relative_to(SCANS).parts[0] in LEFT_OUT:
            continue
        m = NAME.match(p.stem)
        if not m:
            skipped.append(str(p.relative_to(SCANS)))
            continue
        files.append((p, m))
    def partner(p, m):
        """The scan of the other side: the pair letter (A/B, C/D, ...) of the same stage, on the same
        number or with the same name (the collection's numbers slip: The Black Serpent 105 1A / 106 1B)."""
        i = "ABCDEFGH".index(m[3])
        for f, n in files:
            if (f.parent == p.parent and int(n[2]) == int(m[2]) and n[3] == "ABCDEFGH"[i ^ 1] and n[5] == m[5]
                    and (n[1] == m[1] or norm(n[4]) == norm(m[4]))):
                return f
        return None

    for p, m in files:
        num, stage, letter, name, copy, errata = int(m[1]), int(m[2]), m[3], m[4], m[5], bool(m[6])
        if copy:
            skipped.append(f"{p.relative_to(SCANS)} (second copy)")
            continue
        folder = p.parent.parent.name
        pack = pack_by_name.get(norm(re.sub(r"^\d+ - ", "", folder)))
        if pack is None:
            problems.append(f"no pack for folder {folder}: {p.name}")
            continue
        paired = partner(p, m) is not None
        side = "AB"["ABCDEFGH".index(letter) % 2] if paired else "A" if letter == "A" else "B"
        cand = by_pos.get((pack, num), [])
        q = max(cand, key=lambda q: SequenceMatcher(None, norm(name), norm(q["name"])).ratio(), default=None)
        if q is None or SequenceMatcher(None, norm(name), norm(q["name"])).ratio() < 0.8:
            named = by_name.get((pack, norm(name)), [])
            if len(named) == 1:
                q = named[0]
            elif len(cand) == 1 and side == "B":  # a side B with its own title
                q = cand[0]
            elif not cand:  # not in Hall of Beorn (MG-136): its text from CardGame.tools (quest_text.py)
                q = dict(code=f"{pack}-{num:03d}", name=name.replace("_", "'"), encounter_set=None)
                problems.append(f"not in Hall of Beorn: {q['code']} '{name}' (kept)")
            else:
                problems.append(f"no quest {pack} #{num} '{name}'" + (f" (there: '{q['name']}')" if q else ""))
                continue
        shared_a = None
        if not paired and side == "B":
            a = [(abs(int(n[1]) - num), str(f)) for f, n in files
                 if f.parent == p.parent and int(n[2]) == stage and n[3] == "A" and not n[6] and not n[5]]
            if not a:
                problems.append(f"{p.name}: side B alone, no side A scan")
            shared_a = min(a)[1] if a else None
        out.append(dict(path=str(p), code=q["code"], side=side, stage=f"{stage}{letter}", errata=errata,
                        name=q["name"], scan_name=name, encounter_set=q.get("encounter_set"), shared_a=shared_a))

    sides = defaultdict(list)
    for e in out:
        if not e["errata"]:
            sides[e["code"]].append(e["side"] if not e["shared_a"] else "B (A shared)")
    for code, s in sorted(sides.items()):
        if sorted(s) not in (["A", "B"], ["B (A shared)"], ["A"]):
            problems.append(f"{code} {quests[code]['name'] if code in quests else ''}: sides {s}")
    renamed = [e for e in out if norm(e["scan_name"]) != norm(e["name"])]
    (DATA / "quest_manifest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} scans, {len(sides)} quest cards ->", DATA / "quest_manifest.json")
    print(f"{len(quests)} Hall of Beorn quest cards ->", DATA / "quest_cards.json")
    print("left out:", *skipped, sep="\n  ")
    print("side B title differs from the card's name:", len(renamed))
    for e in renamed:
        print(f"  {e['code']} {e['stage']}: {e['scan_name']!r} / {e['name']!r}")
    print("problems:", *problems, sep="\n  ")


if __name__ == "__main__":
    main()
