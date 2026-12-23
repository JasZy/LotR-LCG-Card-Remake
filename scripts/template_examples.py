"""template_examples.py - example cards of every template, the scan left and the rebuilt card right.

Usage: python template_examples.py <out> <data> <built cards folder> <destination> pick|panes

pick:  chooses the examples per template and writes <out>/template_examples.json; prints the codes to
       build, one line per builder ("PLAYER ...", "ENCOUNTER ...", "ESQ ...", "QUEST ...").
panes: <destination>/<template> - <what> - <code> - <scan>.jpg, two panes at the same height: the
       scan and the rebuilt card from the built cards folder (in the collection's folders).

Per template (every sphere of the player layouts, every encounter layout and variant, the cards with
templates of their own, quest sides A/B and campaign fronts/backs), where the template has them:
longest and shortest title, most and least text (rules, shadow, flavour), the most paragraphs, the
longest flavour, the longest shadow, the longest traits, the most text icons and further cards until
every icon the template's cards use is shown, Victory, a unique card, a value that is no number (X, -),
an easy-mode copy (golden ring), and the two ship-enemies with the ship's wheel.
"""
import json
import re
import sys
from glob import escape as glob_escape
from pathlib import Path

import cv2
import numpy as np

OUT, DATA, SRC, DEST = (Path(a) for a in sys.argv[1:5])
MODE = sys.argv[5]
sys.argv = sys.argv[:5]
import compare_extra as ce  # noqa: E402  (reads <out> <data> <built> <destination> from sys.argv)
from cards import CARDS, ENCOUNTER_MANIFEST  # noqa: E402

PICKS = OUT / "template_examples.json"
WHEEL = {"FotS-022", "ASoCH-127"}  # ship-enemies with the ship's wheel (build_encounter SCAN_INK)
VALUE_FIELDS = ("cost", "threat", "willpower", "attack", "defense", "health", "engagement_cost",
                "threat_strength", "quest_points")
EASY = json.loads((DATA / "easy_mode.json").read_text(encoding="utf-8"))


def plain(s):
    return re.sub(r"<[^>]+>|\s+", " ", s or "").strip()


def icons(*texts):
    return set(re.findall(r"\[([a-z_]+)\]", " ".join(t or "" for t in texts)))


def special_value(c):
    for f in VALUE_FIELDS:
        v = c.get(f)
        if isinstance(v, str) and v.strip() and not v.strip().isdigit():
            return f"{f} {v}"
    return None


def choose(items):
    """items: [(key, d)] with d: title, text, shadow, flavor, traits, victory, unique, value, easy, wheel.
    Returns {key: [what, ...]}."""
    tags = {}

    def tag(key, what):
        tags.setdefault(key, []).append(what)

    def best(what, score, keep=lambda d: True):
        cand = [(k, d) for k, d in items if keep(d)]
        if cand:
            tag(max(cand, key=lambda kd: score(kd[1]))[0], what)

    total = lambda d: len(plain(d["text"])) + len(plain(d.get("shadow"))) + len(plain(d.get("flavor")))
    best("longest title", lambda d: len(d["title"] or ""))
    best("shortest title", lambda d: -len(d["title"] or ""), lambda d: d["title"])
    best("most text", total)
    best("least text", lambda d: -total(d))
    best("most paragraphs", lambda d: len([p for p in (d["text"] or "").split("\n") if p.strip()]),
         lambda d: (d["text"] or "").count("\n") >= 2)
    best("longest flavour", lambda d: len(plain(d.get("flavor"))), lambda d: plain(d.get("flavor")))
    best("longest shadow", lambda d: len(plain(d.get("shadow"))), lambda d: plain(d.get("shadow")))
    best("longest " + (items[0][1].get("traits_label") or "traits") if items else "", lambda d: len(d.get("traits") or ""), lambda d: d.get("traits"))
    best("victory", total, lambda d: d.get("victory"))
    best("unique", lambda d: len(d["title"] or ""), lambda d: d.get("unique"))
    best("no-number value", total, lambda d: d.get("value"))
    best("easy-mode gold ring", total, lambda d: d.get("easy"))
    for k, d in items:
        if d.get("wheel"):
            tag(k, "ship's wheel")
    # text icons: the card with the most, then more until every icon these cards use is shown
    left = set().union(*(d["icons"] for _, d in items)) if items else set()
    first = True
    while left:
        k, d = max(items, key=lambda kd: (len(kd[1]["icons"] & left), len(kd[1]["icons"])))
        tag(k, ("most icons " if first else "icons ") + "+".join(sorted(d["icons"] & left)))
        left -= d["icons"]
        first = False
    return tags


def card_items():
    """{template: [(manifest entry, data)]} for the player and encounter cards and their own templates."""
    groups = {}
    for e in ce.MANIFEST + ENCOUNTER_MANIFEST:
        if e["errata"] or e["code"] not in CARDS:
            continue
        t = ce.template_of(e)
        if t is None:
            continue
        c = CARDS[e["code"]]
        d = dict(title=c.get("name"), text=c.get("text"), shadow=c.get("shadow"), flavor=c.get("flavor"),
                 traits=c.get("traits"), victory=c.get("victory"), unique=c.get("is_unique"),
                 value=special_value(c), easy=EASY.get(e["code"], 0) > 0, wheel=e["code"] in WHEEL,
                 icons=icons(c.get("text"), c.get("shadow")))
        groups.setdefault(t[0], []).append((e, d))
    return groups


def quest_items():
    groups = {}
    texts = json.loads((DATA / "quest_text.json").read_text(encoding="utf-8"))
    hob = {q["code"]: q for q in json.loads((DATA / "quest_cards.json").read_text(encoding="utf-8"))}
    for e in json.loads((DATA / "quest_manifest.json").read_text(encoding="utf-8")):
        t = texts.get(e["code"])
        if e["errata"] or not t:
            continue
        s = t[e["side"]]
        d = dict(title=s["title"], text=s["text"], flavor=s["flavor"], traits=t["scenario"], traits_label="scenario name",
                 victory=(hob.get(e["code"]) or {}).get("victory") if e["side"] == "B" else None,
                 value=None if s["quest_points"] is None or str(s["quest_points"]).isdigit() else f"qp {s['quest_points']}",
                 icons=icons(s["text"]))
        groups.setdefault(f"quest {e['side']}", []).append((dict(e, kind="quest"), d))
    return groups


def campaign_items():
    groups = {}
    texts = json.loads((DATA / "campaign_text.json").read_text(encoding="utf-8"))
    for e in json.loads((DATA / "campaign_manifest.json").read_text(encoding="utf-8")):
        t = texts.get(e["code"])
        if e["errata"] or not t:
            continue
        s = t[e["side"]]
        d = dict(title=t["name"], text=s["text"], flavor=s["flavor"], traits=t.get("subtitle"), traits_label="subtitle", icons=icons(s["text"]))
        groups.setdefault(f"campaign {'front' if e['side'] == 'A' else 'back'}", []).append((dict(e, kind="campaign"), d))
    return groups


def pick():
    groups = {**card_items(), **quest_items(), **campaign_items()}
    picks, codes = [], {"PLAYER": set(), "ENCOUNTER": set(), "ESQ": set(), "QUEST": set(), "CAMPAIGN": set()}
    for name, items in sorted(groups.items()):
        keyed = [(i, d) for i, (_, d) in enumerate(items)]
        for i, what in choose(keyed).items():
            e = items[i][0]
            picks.append(dict(template=name, what=what, code=e["code"], path=e["path"]))
            c = CARDS.get(e["code"], {})
            kind = e.get("kind") or ("ESQ" if c.get("type_code") == "encounter-side-quest"
                                     else "ENCOUNTER" if "hob_code" in c else "PLAYER")
            codes[kind.upper()].add(e["code"])
        print(f"{name:30} {len(items):5} cards  {sum(p['template'] == name for p in picks):3} examples", file=sys.stderr)
    PICKS.write_text(json.dumps(picks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(picks), "examples", file=sys.stderr)
    for k, v in codes.items():
        print(k, ",".join(sorted(v)))


def built(path):
    f = SRC / Path(path).relative_to(ce.ROOT).with_suffix(".jpg")
    if f.exists():
        return f
    copies = sorted(f.parent.glob(f"{glob_escape(f.stem)} (*).jpg")) if f.parent.exists() else []
    return copies[-1] if copies else None  # the last copy: the golden one where there is one


def panes():
    n = 0
    for p in json.loads(PICKS.read_text(encoding="utf-8")):
        f = built(p["path"])
        if f is None:
            print("not built:", p["code"], p["path"])
            continue
        new, old = ce.read(f), ce.read(p["path"])
        h = new.shape[0]
        old = cv2.resize(old, (round(old.shape[1] * h / old.shape[0]), h), interpolation=cv2.INTER_AREA)
        img = np.hstack([old, np.full((h, 24, 3), 255, np.uint8), new])
        what = ", ".join(p["what"])
        name = re.sub(r'[<>:"/\\|?*]', "_", f"{p['template']} - {what} - {p['code']} - {Path(p['path']).stem}")[:200]
        ce.write(DEST / f"{name}.jpg", img)
        n += 1
    print(n, "examples written to", DEST)


if __name__ == "__main__":
    pick() if MODE == "pick" else panes()
