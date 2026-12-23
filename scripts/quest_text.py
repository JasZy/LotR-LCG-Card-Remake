"""Quest cards' text, both sides -> data/quest_text.json (keyed by card code, then side "A" / "B").

Sources:
- Hall of Beorn (data/quest_cards.json, from quest_manifest.py): rules text with markup (<b>Forced:</b>,
  [willpower]), both sides in one field split at "<b>Side A</b>" / "<b>Side B</b>" (C/D, E/F on a
  stage's other cards); some cards have no markers (the text is one side's, or both run together)
- CardGame.tools (out/campaign/lotr_lcg.db, see campaign_text.py): each side on its own, its title
  (side B's can differ: Khazad-dum's "Search for an Exit" 2A / "Heading Down" 2B), flavour, quest
  points; plain text (icons as words: "+1 Willpower")

Per side: the text from Hall of Beorn where its split is clean (both markers, or none and the text is
plainly one side's), otherwise CardGame.tools' with its labels set bold and icon words made icons;
flavour, titles and quest points from CardGame.tools (Hall of Beorn's side A flavour where it has
none). Where the two differ in words the difference is printed: the scans decide, in quest.py's FIXES.
Run: quest_text.py DATA OUT
"""
import difflib
import html
import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DB = OUT / "campaign" / "lotr_lcg.db"
PRODUCT_ABBR = {"RaH": "RAH", "RD": "TRD", "TTiTD": "TTitD"}  # Hall of Beorn pack code -> CardGame.tools abbreviation
LABEL = re.compile(r"(?m)(^|(?<=[.)]\s))(Setup|Resolution|Forced|Response|Action|When Revealed|Travel|Shadow|"
                   r"Quest Action|Planning Action|Combat Action|Refresh Action|Encounter Action|Travel Action|"
                   r"Valour Action|Valour Response)( \([^)]*\))?:(?!</b>)")
# where both sources are wrong, the text as the scan prints it: (code, side) -> text
FROM_SCAN = {
    # Roam Across Rhovanion, Rescue Tiny: both sources have side B's text on side A and none on B
    ("RAR-048", "A"): "<b>When Revealed:</b> The first player searches the encounter deck, discard pile, and victory "
                      "display for a Grey Moorland, adds it to the staging area, and attaches the set-aside Tiny "
                      "objective-ally to it as a guarded objective. Shuffle the encounter deck. Each other player "
                      "reveals an encounter card.",
    ("RAR-048", "B"): "The 'when revealed' effects of treachery cards cannot be canceled.\n<b>Forced:</b> When the "
                      "players defeat this stage, remove it from the game. Advance to a random stage 2A, if able. "
                      "Otherwise, advance to stage 3A.\nThe players cannot travel to the Grey Moorland guarding Tiny "
                      "unless there is at least 5 progress on this stage. This stage cannot be defeated unless the "
                      "first player controls Urdug and Tiny.",
}
# CardGame.tools' slugs drop a scenario name's punctuation: the name as printed
SCENARIO_NAMES = {"The Stewards Fear": "The Steward's Fear", "Celebrimbors Secret": "Celebrimbor's Secret",
                  "Deadmens Dike": "Deadmen's Dike", "The Kings Quest": "The King's Quest",
                  "We Must Away Ere Break of Day": "We Must Away, Ere Break of Day", "Helms Deep": "Helm's Deep",
                  "Shelobs Lair": "Shelob's Lair"}
# the same slip in every card of a pack, against the scans: (pack, wrong, right); ~ keeps a word plain
TEXT_FIXES = [("RaH", r"\bthe Orc['\u2019]s (area|stage)", r"the ~Orcs' \1"),  # Race Across Harad: plain "Orcs'"
              ("RaH", r"\bMumak", "M\u00fbmak")]  # and Mûmak, Mûmakil
ICON_WORDS = {"Willpower": "[willpower]", "Attack": "[attack]", "Defense": "[defense]", "Threat": "[threat]"}


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s.replace("_", "'"))


def plain(s):
    s = re.sub(r"<[^>]+>|~", "", s or "")
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\\n", "\n")
    for word, icon in ICON_WORDS.items():
        s = s.replace(icon, word)
    return re.sub(r"\s+", " ", s).strip()


def bold_labels(s):
    s = re.sub(r"<b>([^<]*?)</b>:", r"<b>\1:</b>", s)  # "<b>Setup</b>:" -> "<b>Setup:</b>"
    return LABEL.sub(lambda m: f"{m[1]}<b>{m[2]}{m[3] or ''}:</b>", s)


def from_cgt(s):
    s = (s or "").replace("\\n", "\n").strip()
    s = re.sub(r"\n\s*\n", "\n", s)
    for word, icon in ICON_WORDS.items():  # "+1 Willpower", "1 Threat" (an icon after a number)
        s = re.sub(rf"(?<=[+\-\d] ){word}\b", icon, s)
    return bold_labels(s)


def words_diff(a, b):
    a, b = plain(a).split(), plain(b).split()
    out = []
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append(f"HoB {' '.join(a[i0:i1])!r} CGT {' '.join(b[j0:j1])!r}")
    return out


def similar(a, b):
    return difflib.SequenceMatcher(None, plain(a), plain(b), autojunk=False).ratio()


def tokens(s):
    """Words with their markup attached; a line break is a token of its own."""
    return [t for t in re.split(r"[ \t]+|(\n)", s or "") if t]


def tplain(t):
    return plain(t).lower().strip(".,;:!?()\"'")


def union(hob, cgt):
    """Hall of Beorn's text (its markup) with the words only CardGame.tools has put in (Hall of Beorn
    drops sentences: Khazad-dum 066 B, A Journey to Rhosgobel 061 B, The Black Riders 029 B; checked on
    the scans). Words only Hall of Beorn has stay (keyword lines such as "Battle. (Characters use
    [attack] ...)", which CardGame.tools keeps in another field); where the two read differently Hall of
    Beorn's stays (the scans decide, in FIXES)."""
    a, b = tokens(hob), tokens(from_cgt(cgt))
    out = []
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, [tplain(t) for t in a], [tplain(t) for t in b],
                                                      autojunk=False).get_opcodes():
        out += b[j0:j1] if op == "insert" else a[i0:i1]
    return re.sub(r" ?\n ?", "\n", " ".join(out)).strip()


def scenario_sets(out):
    """Hall of Beorn's scenario pages (cached by easy_mode.py and this script): card slug -> the
    scenario's encounter sets, in the page's order, nightmare sets left out."""
    by_slug = {}
    for p in sorted((out / "encounter" / "hob_scenarios").glob("*.html")):
        if p.name.startswith("_"):
            continue
        t = p.read_text(encoding="utf-8")
        sets = [html.unescape(x).replace("%20", " ") for x in re.findall(r'EncounterSet=((?:[^"&]|&#x?[0-9A-Fa-f]+;)+)', t)]
        sets = [x for x in dict.fromkeys(sets) if not x.endswith("Nightmare")]
        for slug in re.findall(r'href="/LotR/Details/([^"]+)"', t):
            by_slug.setdefault(html.unescape(slug), (p.stem, sets))
    return by_slug


def cgt_card(db, products, q, es):
    """CardGame.tools' card for a Hall of Beorn quest: its product, number (a branch card's side B has
    its own BackNumber: Mount Gundabad 135 / 136..142) and titles; where the collection's number is off
    the titles and stage decide."""
    abbr = PRODUCT_ABBR.get(q["pack_code"], q["pack_code"])
    rows = []
    for p in [c for c, a in products if a == abbr]:
        rows += db.execute("select c.FrontSlug, c.BackSlug, pc.Number, pc.BackNumber from productCards pc "
                           "join cards c on c.Slug = pc.CardSlug where pc.ProductCode = ?", (p,)).fetchall()
    rows = [r for r in rows if r["FrontSlug"].startswith("Quest-")]
    pos = int(re.sub(r"\D", "", q["code"].split("-")[1]))
    stage = str(int(es[0]["stage"][:-1]))
    a_titles = {norm(q["name"])} | {norm(e["scan_name"]) for e in es if e["side"] == "A"}
    b_titles = {norm(e["scan_name"]) for e in es if e["side"] == "B"}

    def num(x):
        return int(re.sub(r"\D", "", x)) if x and re.sub(r"\D", "", x) else None

    def score(r):
        f, b = (db.execute("select Title, Stage from cardSides where Slug = ?", (s,)).fetchone()
                for s in (r["FrontSlug"], r["BackSlug"]))
        n = 2 if num(r["BackNumber"]) == pos else 2 if num(r["Number"]) == pos and not r["BackNumber"] else \
            1 if num(r["Number"]) == pos else 0
        return (n + 3 * (norm(b["Title"]) in b_titles) + (norm(f["Title"]) in a_titles)
                + (f["Stage"] or "").startswith(stage))

    best = max(rows, key=score, default=None)
    return best if best is not None and score(best) >= 3 else None


def main():
    quests = {q["code"]: q for q in json.loads((DATA / "quest_cards.json").read_text(encoding="utf-8"))}
    manifest = json.loads((DATA / "quest_manifest.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    products = db.execute("select Code, Abbreviation from products").fetchall()
    out, report = {}, []
    sets_of = scenario_sets(OUT)
    set_names = {norm(q["encounter_set"]): q["encounter_set"] for q in quests.values() if q.get("encounter_set")}
    for code in dict.fromkeys(e["code"] for e in manifest):
        es = [e for e in manifest if e["code"] == code]
        q = quests.get(code, dict(code=code, pack_code=code.split("-")[0], name=es[0]["name"], text="",
                                  flavor="", text_a="", text_b="", quest_points=None, encounter_set=None))
        row = cgt_card(db, products, q, es)
        if row is None:
            report.append(f"{code} {q['name']}: not in CardGame.tools")
            cgt = {"A": None, "B": None}
        else:
            cgt = {side: dict(db.execute("select * from cardSides where Slug = ?", (slug,)).fetchone())
                   for side, slug in (("A", row["FrontSlug"]), ("B", row["BackSlug"]))}
        marked = "<b>Side" in (q.get("text") or "")
        hob = {"A": q["text_a"], "B": q["text_b"]}
        if not marked and q.get("text") and cgt["A"]:  # one side's text, or both run together
            ta, tb = similar(q["text"], cgt["A"]["Text"]), similar(q["text"], cgt["B"]["Text"])
            both = similar(q["text"], (cgt["A"]["Text"] or "") + " " + (cgt["B"]["Text"] or ""))
            if both > max(ta, tb) + .05:
                hob = {"A": None, "B": None}  # run together: CardGame.tools' split
            else:
                hob = {"A": q["text"], "B": ""} if ta >= tb else {"A": "", "B": q["text"]}
        if cgt["A"] and hob["A"] and hob["B"] and similar(hob["A"], cgt["B"]["Text"]) > similar(hob["A"], cgt["A"]["Text"]) \
                and similar(hob["B"], cgt["A"]["Text"]) > similar(hob["B"], cgt["B"]["Text"]):
            # CardGame.tools has the sides' text the wrong way round (The Wilds of Rhovanion 066: the
            # Setup on side B; the scan has it on 1A, as Hall of Beorn)
            report.append(f"{code}: CardGame.tools' sides swapped back")
            for k in ("Text", "FlavorText"):
                cgt["A"][k], cgt["B"][k] = cgt["B"][k], cgt["A"][k]
        card = dict(name=q["name"], pack=q["pack_code"], encounter_set=q.get("encounter_set"),
                    scenario=re.sub(r"^.*-[A-H]{1,2}-(.*)-front$", r"\1", cgt["A"]["Slug"]).replace("_", " ")
                    if cgt["A"] else None, illustrator=q.get("illustrator"), hob=code in quests)
        card["scenario"] = SCENARIO_NAMES.get(card["scenario"], card["scenario"])
        if card["scenario"] and norm(card["scenario"]) in set_names:  # its accents and hyphens (The Nîn-in-Eilph)
            card["scenario"] = set_names[norm(card["scenario"])]
        for side in "AB":
            c = cgt[side] or {}
            text = hob[side]
            source = "HoB"
            if text is None or (not text and c.get("Text")):
                text, source = from_cgt(c.get("Text")), "CGT"
            elif c.get("Text") is not None:
                for d in words_diff(text, c["Text"]):
                    report.append(f"{code} {side} text: {d}")
                merged = union(text, c["Text"])
                if merged != text:
                    text, source = merged, "HoB+CGT"
            flavor = (c.get("FlavorText") or "").replace("\\n", "\n").strip()
            if side == "A" and q.get("flavor"):
                if flavor:
                    for d in words_diff(q["flavor"], flavor):
                        report.append(f"{code} A flavour: {d}")
                flavor = flavor or q["flavor"]
            for pack, bad, good in TEXT_FIXES:
                if q["pack_code"] == pack and text:
                    text = re.sub(bad, good, text)
                    flavor = re.sub(bad, good, flavor)
            if (code, side) in FROM_SCAN:
                text, source = FROM_SCAN[(code, side)], "scan"
            stages = [e["stage"] for e in es if e["side"] == side and not e["errata"]]
            if not stages and side == "A" and es[0]["shared_a"]:  # the side A this card shares
                stages = [e["stage"] for e in manifest if e["path"] == es[0]["shared_a"]]
            title = c.get("Title") or q["name"]
            for e in es:  # the scan's name where it reads the same: its capitals ("Blocked by Shadow") and
                n = e["scan_name"].replace("_", "'")  # punctuation ("Full Sail Ahead!"), unless it lost some
                if e["side"] == side and norm(n) == norm(title) and len(n) >= len(title):
                    title = n
            card[side] = dict(title=title, stage=stages[0] if stages else None,
                              text=bold_labels(text or ""), text_from=source, flavor=flavor,
                              quest_points=c.get("QuestPoints") if side == "B" else None)
        qp = q.get("quest_points")
        if qp is not None and card["B"]["quest_points"] is None:
            card["B"]["quest_points"] = qp
        elif qp is not None and qp != card["B"]["quest_points"]:
            report.append(f"{code} quest points: HoB {qp} CGT {card['B']['quest_points']}")
        page = sets_of.get((q.get("url") or "").rsplit("/", 1)[-1])
        if page is None:  # not in Hall of Beorn (MG-136): its stage's other card's
            page = next((sets_of.get((quests[e["code"]].get("url") or "").rsplit("/", 1)[-1])
                         for e in manifest if e["path"] == es[0].get("shared_a") and e["code"] in quests), None)
        if page is None:
            report.append(f"{code} {q['name']}: no scenario page (encounter sets)")
        card["scenario_page"], card["encounter_sets"] = page or (None, [])
        out[code] = card
    (DATA / "quest_text.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(out), "cards ->", DATA / "quest_text.json")
    print(len(report), "differences:")
    for r in report:
        print(" ", r)


if __name__ == "__main__":
    main()
