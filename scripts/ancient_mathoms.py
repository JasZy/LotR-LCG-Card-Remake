"""ancient_mathoms.md -> data/ancient_mathoms.json (overrides) and data/ancient_mathoms_b.json (Version B).
Usage, from scripts/: python ancient_mathoms.py .."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
CARDS = {c["code"]: c for c in json.loads((ROOT / "data/all_cards.json").read_text(encoding="utf-8"))}
md = (ROOT / "ancient_mathoms.md").read_text(encoding="utf-8")

TRAITS = ["Dwarf", "Noble", "Orc", "Warrior", "Rohan", "Gondor", "Dúnedain", "Silvan", "Noldor", "Eagle",
          "Creature", "Song", "Healer", "Scout", "Ranger", "Hobbit", "Underground", "Mountain", "Trap",
          "Outlands", "Dale", "Esgaroth"]
TRIGGERS = r"(Combat Action|Quest Action|Planning Action|Valour Action|Response|Action|Forced|Setup)"
ICONS = {"W": "willpower", "A": "attack", "D": "defense", "T": "threat", "Leadership": "leadership",
         "Tactics": "tactics", "Spirit": "spirit", "Lore": "lore"}
KEYWORD_LINE = re.compile(r"^((Ranged|Sentinel|Restricted|Secrecy \d)[.\s]*)+$")


def markup(lines, name, md_name):
    out = []
    for ln in lines:
        ln = ln.strip().replace(md_name, name)
        if KEYWORD_LINE.match(ln) and not ln.endswith("."):
            ln += "."
        # mask the card's own name so traits inside it stay plain
        ln = ln.replace(name, "\0")
        for t in TRAITS:
            ln = re.sub(rf"(?<![\w\[]){t}(?![\w\]])", f"<b><i>{t}</i></b>", ln)
        ln = ln.replace("\0", name)
        ln = re.sub(r"\[(W|A|D|T|Leadership|Tactics|Spirit|Lore)\]", lambda m: f"[{ICONS[m.group(1)]}]", ln)
        ln = re.sub(rf'(^|")({TRIGGERS}):', r"\1<b>\2:</b>", ln)
        out.append(ln)
    return "\n".join(out)


def header_fields(code, head):
    """Fields from '(code, [unique] [sphere] type, cost/threat N, W/A/D/H, Traits.)'."""
    c = CARDS[code]
    f = {}
    parts = [p.strip() for p in head.split(",")]
    for p in parts[1:]:
        if m := re.fullmatch(r"(cost|threat) (\w+)", p):
            f[m.group(1)] = m.group(2) if m.group(1) == "cost" else int(m.group(2))
        elif m := re.fullmatch(r"(\d)/(\d)/(\d)/(\d+)", p):
            f.update(zip(("willpower", "attack", "defense", "health"), map(int, m.groups())))
        elif re.search(r"\b(hero|ally|attachment|event)\b", p):
            if p.startswith("unique"):
                f["is_unique"] = True
        elif p.endswith(".") and p[0].isupper():
            f["traits"] = p
    return f


def diff(code, fields):
    c = CARDS[code]
    out = {}
    for k, v in fields.items():
        if k == "traits":
            if {t.strip() for t in v.split(".") if t.strip()} == {t.strip() for t in (c["traits"] or "").split(".") if t.strip()}:
                continue
        elif str(c.get(k)) == str(v):
            continue
        out[k] = v
    return out


# sections: one per card, the latest occurrence of a code wins (Part 2 late revisions replace Part 1)
main, alt = {}, {}
blocks = re.split(r"\n(?=\*\*)", md)
for b in blocks:
    m = re.match(r"\*\*(.+?)\*\* \((\d+), ([^)]*)\)", b)
    if not m:
        continue
    md_name, code, rest = m.group(1), m.group(2), m.group(3)
    name = CARDS[code]["name"]
    head = code + ", " + rest
    body = b.split("\n")
    # stop at a section rule / heading
    cut = next((i for i, l in enumerate(body) if l.startswith(("---", "===", "#", "("))), len(body))
    body = body[:cut]
    if any(l.startswith("- Version") for l in body):
        # versions: either "> text" after each "- Version" line, or shared text with per-version stats
        versions, cur, shared = [], None, []
        for l in body[1:]:
            if l.startswith("- Version"):
                cur = {"label": l, "text": []}
                versions.append(cur)
            elif l.startswith(">"):
                (cur["text"] if cur else shared).append(l[1:].strip())
        texts = [v["text"] for v in versions if v["text"]]
        if len(texts) == 1 and all(re.search(r"cost \w+, \d/", v["label"]) for v in versions):
            shared = texts[0]  # one text after the versions, which differ only in numbers (Erestor)
            for v in versions:
                v["text"] = []
        for v in versions:
            fields = header_fields(code, head)
            if sm := re.search(r"cost (\w+), (\d)/(\d)/(\d)/(\d+)", v["label"]):
                fields["cost"] = sm.group(1)
                fields.update(zip(("willpower", "attack", "defense", "health"), map(int, sm.groups()[1:])))
            v["fields"] = fields
            v["text"] = v["text"] or shared
        # main: Version A, except where the md says B was favoured (Minas Tirith Lampwright)
        pick = 1 if code == "06061" else 0
        for target, v in ((main, versions[pick]), (alt, versions[1 - pick])):
            d = diff(code, v["fields"])
            d["text"] = markup(v["text"], name, md_name)
            d["_version"] = v["label"].lstrip("- ").split(" (")[0].split(":")[0]
            target[code] = d
        continue
    text = [l[1:].strip() for l in body if l.startswith(">")]
    d = diff(code, header_fields(code, head))
    t = markup(text, name, md_name)
    if t != CARDS[code]["text"]:
        d["text"] = t
    main[code] = d

# draft mistakes the md points out: keep the printed value
main["04137"].pop("traits", None)            # Vilya: the draft's "Item" for Ring
main["06058"].pop("traits", None)            # Lord of Morthond: Title, not the draft's Item. Armor
main["132003"]["text"] = "Ranged.\n" + main["132003"]["text"]  # Bard: Ranged dropped by oversight

main = {"_readme": "Ancient Mathoms (ancient_mathoms.md) as overrides: build with OVERRIDES=data/ancient_mathoms.json. "
        "Cards with two versions carry the chosen one here; the other is in ancient_mathoms_b.json.", **main}
alt = {"_readme": "The other version of the Ancient Mathoms cards that have two.", **alt}
for fn, d in (("ancient_mathoms.json", main), ("ancient_mathoms_b.json", alt)):
    (ROOT / "data" / fn).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(len(main) - 1, "cards;", len(alt) - 1, "with a second version")
