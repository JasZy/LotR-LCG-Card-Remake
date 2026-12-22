"""Index the player card scans: which RingsDB card each scan is.

Scans: <root>/<pack or cycle>/[<nn> - <pack>/]Player/<NNN> - <name>[ (errata)].jpg
The pack folder's name is matched to a RingsDB pack; NNN is the card's position in that pack.
Writes data/manifest.json: one entry per scan (path, pack code, position, errata, card code, type,
sphere, name), and prints scans without a card and name mismatches.
Run: manifest.py ROOT DATA
"""
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

ROOT, DATA = Path(sys.argv[1]), Path(sys.argv[2])


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s.replace("_", "'"))


cards = json.loads((DATA / "all_cards.json").read_text(encoding="utf-8"))
packs = json.loads((DATA / "packs.json").read_text(encoding="utf-8"))
pack_by_name = {norm(p["name"]): p["code"] for p in packs}
card_by_pos = {(c["pack_code"], c["position"]): c for c in cards}

out, problems = [], []
for d in sorted(ROOT.glob("**/Player")):
    pack = pack_by_name.get(norm(re.sub(r"^\d+ - ", "", d.parent.name)))
    if pack is None:
        problems.append(f"no pack for folder {d}")
        continue
    for f in sorted(d.glob("*.jpg")):
        m = re.match(r"(\d+)\s*-\s*(.*?)( \(errata\))?$", f.stem)
        if not m:
            problems.append(f"name not understood: {f}")
            continue
        pos, name, errata = int(m.group(1)), m.group(2), bool(m.group(3))
        c = card_by_pos.get((pack, pos))
        if c is None:
            problems.append(f"no card {pack} #{pos}: {f.name}")
            continue
        sim = SequenceMatcher(None, norm(name), norm(c["name"])).ratio()
        if sim < 0.8:
            problems.append(f"name differs {pack} #{pos}: file '{name}' vs RingsDB '{c['name']}'")
        out.append({"path": str(f), "pack": pack, "position": pos, "errata": errata, "code": c["code"],
                    "type": c["type_code"], "sphere": c["sphere_code"], "name": c["name"]})

# the Hobbit boxes' treasures: player cards on RingsDB, but their scans are among the encounter sets
for d in sorted(ROOT.glob("**/Encounter")):
    pack = pack_by_name.get(norm(re.sub(r"^\d+ - ", "", d.parent.name)))
    for f in sorted(d.glob("*/*.jpg")):
        m = re.match(r"(\d+)\s*-\s*(.*?)( \(errata\))?$", f.stem)
        c = card_by_pos.get((pack, int(m.group(1)))) if pack and m else None
        if c and c["type_code"] == "treasure" and pack in ("OHaUH", "OtD") and SequenceMatcher(None, norm(m.group(2)), norm(c["name"])).ratio() >= 0.8:
            out.append({"path": str(f), "pack": pack, "position": int(m.group(1)), "errata": bool(m.group(3)),
                        "code": c["code"], "type": c["type_code"], "sphere": c["sphere_code"], "name": c["name"]})

(DATA / "manifest.json").write_text(json.dumps(out, indent=0, ensure_ascii=False), encoding="utf-8")
from collections import Counter
print(len(out), "scans indexed")
print(Counter((e["type"], e["sphere"]) for e in out if not e["errata"]).most_common())
for p in problems:
    print(" ", p)
