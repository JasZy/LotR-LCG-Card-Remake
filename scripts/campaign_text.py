"""Campaign cards' text, both sides -> data/campaign_text.json.

Hall of Beorn (data/encounter_cards.json) has both sides' rules text in one field ("<b>Side A</b> ...
<b>Side B</b> ...") but only side A's flavour. CardGame.tools (https://lotr.cardgame.tools, its
SQLite database lotr_lcg.db, kept in out/campaign/) has each side on its own, flavour included, and
the banner under the art ("The Lord of the Rings Part 1") as side B's title, but no markup.

Per side: text from Hall of Beorn (its markup), flavour from CardGame.tools (side A: Hall of Beorn
where CardGame.tools has none); the banner from CardGame.tools. Where the two disagree in words, the
difference is printed: the scans decide, in campaign.py's FIXES.
Run: campaign_text.py DATA OUT
"""
import difflib
import json
import re
import sqlite3
import sys
from pathlib import Path

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DB = OUT / "campaign" / "lotr_lcg.db"
USE_CGT = {"RD-019"}  # Hall of Beorn has a quest stage's text here (checked against the scan)
LABEL = re.compile(r"(?m)(^|(?<=[.)]\s))(Setup|Resolution|Forced|Response|Action|When Revealed|Travel|Shadow)( \([^)]*\))?:(?!</b>)")
PRODUCT = {"RevCore": "MEC101", "TBR": "MEC32", "RD": "MEC34", "ToS": "MEC45", "TLoS": "MEC46", "TFotW": "MEC54",
           "TMoF": "MEC62", "FotBD": "uMEC36", "TOF": "uMEC37", "AoDG": "uMEC74"}  # TSoA: not in CardGame.tools


def plain(s):
    s = re.sub(r"<[^>]+>|~", "", s or "")
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\\n", "\n")
    return re.sub(r"\s+", " ", s).strip()


def bold_labels(s):
    """'Resolution:' and the other ability labels bold where Hall of Beorn / CardGame.tools have them plain."""
    s = re.sub(r"<b>([^<]*?)</b>:", r"<b>\1:</b>", s)  # "<b>Setup</b>:" -> "<b>Setup:</b>"
    return LABEL.sub(lambda m: f"{m[1]}<b>{m[2]}{m[3] or ''}:</b>", s)


def show_diff(what, a, b):
    a, b = plain(a), plain(b)
    if a == b:
        return
    sm = difflib.SequenceMatcher(None, a.split(), b.split())
    for op, i0, i1, j0, j1 in sm.get_opcodes():
        if op != "equal":
            print(f"    {what}: HoB {' '.join(a.split()[i0:i1])!r}  CGT {' '.join(b.split()[j0:j1])!r}")


def main():
    cards = {c["code"]: c for c in json.loads((DATA / "encounter_cards.json").read_text(encoding="utf-8"))}
    manifest = json.loads((DATA / "campaign_manifest.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    out = {}
    for code in dict.fromkeys(e["code"] for e in manifest):
        c = cards[code]
        m = re.match(r"(?s)\s*<b>Side A</b>\s*(.*?)\s*<b>Side B</b>\s*(.*)", c["text"])
        assert m, f"{code}: no Side A / Side B in Hall of Beorn's text"
        hob = {"A": dict(text=m[1], flavor=c.get("flavor") or ""), "B": dict(text=m[2], flavor="")}
        pack, num = code.split("-")
        cgt = {}
        if pack in PRODUCT:
            row = db.execute("select c.FrontSlug, c.BackSlug from productCards pc join cards c on c.Slug = pc.CardSlug "
                             "where pc.ProductCode = ? and cast(pc.Number as int) = ?",
                             (PRODUCT[pack], int(re.sub(r"\D", "", num)))).fetchone()
            assert row, f"{code}: not in CardGame.tools"
            for side, slug in (("A", row["FrontSlug"]), ("B", row["BackSlug"])):
                cgt[side] = dict(db.execute("select Title, Text, FlavorText from cardSides where Slug = ?", (slug,)).fetchone())
        print(f"{code} {c['name']}" + ("" if cgt else "  (Hall of Beorn only)"))
        card = dict(name=c["name"], subtitle=cgt["B"]["Title"] if cgt else "", type=c["type_code"],
                    encounter_set=c.get("encounter_set"), illustrator=c.get("illustrator"))
        for side in "AB":
            text, flavor = hob[side]["text"], hob[side]["flavor"]
            if cgt:
                show_diff(f"{side} text", text, cgt[side]["Text"])
                f = (cgt[side]["FlavorText"] or "").replace("\\n", "\n")
                if side == "A" and flavor:
                    show_diff("A flavour", flavor, f)
                flavor = flavor or f
            if code in USE_CGT:
                text, flavor = cgt[side]["Text"], (cgt[side]["FlavorText"] or "").replace("\\n", "\n")
            card[side] = dict(text=bold_labels(text.strip()), flavor=flavor.strip())
        out[code] = card
    (DATA / "campaign_text.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(out), "cards ->", DATA / "campaign_text.json")


if __name__ == "__main__":
    main()
