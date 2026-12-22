"""Campaign cards: match every campaign / setup scan in the collection's Quest folders to its Hall of
Beorn card (data/encounter_cards.json) and the side it shows -> data/campaign_manifest.json.

Three groups:
- "saga":    The Lord of the Rings saga boxes and the standalone scenarios (1568 x 2140, fan-made
             print): side A = art, title, "The Lord of the Rings Part N" banner, text, CAMPAIGN /
             SETUP banner; side B ("Reverse") = one full parchment page of text
- "revcore": the Revised Core Set's campaign cards (816 x 1110, official print), named
             core_set_campaign_cards-N; only the three campaign cards and their reverses are taken,
             the boons and burdens on that sheet are other card types
Run: campaign_manifest.py DATA [SCANS]
"""
import json
import re
import sys
from pathlib import Path

DATA = Path(sys.argv[1])
SCANS = Path(sys.argv[2] if len(sys.argv) > 2 else "D:/LotR LCG/Enhanced Proxies")

# the saga folders: their scans carry the original saga box's numbers (030 = TBR-030)
PACKS = {"01 - The Black Riders": "TBR", "02 - The Road Darkens": "RD", "03 - The Treason of Saruman": "ToS",
         "04 - The Land of Shadow": "TLoS", "05 - The Flame of the West": "TFotW",
         "06 - The Mountain of Fire": "TMoF", "04 - Fog on the Barrow-downs": "FotBD",
         "05 - The Old Forest": "TOF", "08 - The Siege of Annuminas": "TSoA", "09 - Attack on Dol Guldur": "AoDG"}
BY_NAME = {"AoDG": {"Standard Game Mode": "AoDG-031", "Epic Multiplayer Mode": "AoDG-032"}}  # numbered 000
# Revised Core sheet: page -> (code, side); the other pages are boons and burdens
REVCORE = {1: ("RevCore-129", "A"), 2: ("RevCore-129", "B"), 3: ("RevCore-130", "A"), 4: ("RevCore-130", "B"),
           5: ("RevCore-131", "A"), 6: ("RevCore-131", "B")}
NOT_CAMPAIGN = {"The One Ring"}  # in the Black Riders' Quest folder, an objective (one_ring.py)


def main():
    cards = {c["code"]: c for c in json.loads((DATA / "encounter_cards.json").read_text(encoding="utf-8"))}
    out = []
    for p in sorted(SCANS.glob("**/Quest/*.jpg")):
        name = p.stem
        if re.match(r"^\S+ ?- ?\d+[A-Z]+ - ", name):
            continue  # a quest stage (1A, 2B, ...)
        m = re.match(r"core_set_campaign_cards-(\d+)$", name)
        if m:
            if int(m[1]) not in REVCORE:
                continue
            code, side = REVCORE[int(m[1])]
            group = "revcore"
        else:
            pack = PACKS.get(p.parent.parent.name)
            m = re.match(r"^(\S+) - (.*?)( \(errata\))?( \(Reverse\))?$", name)
            if not pack or not m:
                continue
            title = m[2]
            if title in NOT_CAMPAIGN:
                continue
            side = "B" if title == "Reverse" or m[4] else "A"
            code = BY_NAME.get(pack, {}).get(title) or f"{pack}-{int(m[1]):03d}"
            group = "saga"
        c = cards.get(code)
        assert c and c["type_code"] in ("campaign", "gencon-setup"), f"{p}: {code} is not a campaign card"
        if side == "A" and group == "saga" and "Reverse" not in name:
            assert re.sub(r"[^\w ]", "_", c["name"]) == re.sub(r"[^\w ]", "_", m[2]), f"{p}: {code} is {c['name']}"
        out.append(dict(path=str(p), code=code, side=side, group=group, errata="(errata)" in name,
                        type=c["type_code"], name=c["name"]))
    sides = {}
    for e in out:
        sides.setdefault(e["code"], []).append(e["side"] + ("e" if e["errata"] else ""))
    for code, s in sides.items():
        if sorted(x[0] for x in s if not x.endswith("e")) != ["A", "B"]:
            print(f"  {code} {cards[code]['name']}: sides {s}")
    (DATA / "campaign_manifest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} scans, {len(sides)} cards ->", DATA / "campaign_manifest.json")


if __name__ == "__main__":
    main()
