"""compare_extra.py - three panes for the cards whose templates are outside the layout pipeline.

Usage: python compare_extra.py <out> <data> <built cards folder> <destination>

The cards of template_check's EXTRA images: <destination>/<folder>/<code> - <name>.jpg with the
original scan, the rebuilt card, and the rebuilt card again tinted with its template's mask
(transparent red = template, green = the scan's own). Folders: contract A/B/none, psq <sphere>,
burden, brace, one-ring, <layout> baggins/fellowship.
<destination>/all/<template> - <code> - <name>.jpg: one example of every template, the layout
pipeline's player and encounter templates too: per template the middle card of those built with
it ("example"); with LONGEST=1 also the one with the longest title and the one with the longest rules text.
ONLY_ALL=1: just the 'all' folder. LIST=1: write nothing, print the codes 'all' uses (to rebuild them).
"""
import json
import os
import re
import sys
from functools import lru_cache
from glob import escape as glob_escape
from pathlib import Path

import cv2
import numpy as np

from cards import CARDS, ENCOUNTER_MANIFEST, MANIFEST as CARD_MANIFEST, is_encounter, layout_of, sphere_of

OUT, DATA, SRC, DEST = (Path(a) for a in sys.argv[1:5])
TINT = 0.3
SKIP_SPHERES = ("tactics", "spirit", "lore")  # left out of 'all'
ONLY_ALL = os.environ.get("ONLY_ALL") == "1"  # just <destination>/all
LONGEST = os.environ.get("LONGEST") == "1"    # 'all' also gets the longest title and longest text per template
LIST = os.environ.get("LIST") == "1"          # only print the cards 'all' would show (CODES ...), write nothing
RED, GREEN = np.array([40, 40, 230], np.float32), np.array([40, 200, 40], np.float32)  # BGR
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf8"))
ROOT = Path(os.path.commonpath([m["path"] for m in MANIFEST]))
assert len(CARD_MANIFEST) == len(MANIFEST)


def read(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flags)


@lru_cache(maxsize=None)
def alpha_of(png, rotate=False):
    t = read(png, cv2.IMREAD_UNCHANGED)
    a = t[..., 3] if t.ndim == 3 and t.shape[2] == 4 else (t if t.ndim == 2 else np.full(t.shape[:2], 255, np.uint8))
    return cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE) if rotate else a


def job(e):
    """(folder, mask) for a manifest entry, or None if it is not one of these cards."""
    code, typ, sphere = e["code"], e["type"], e["sphere"]
    if typ == "contract":
        m = re.search(r"Side ([AB])", e["path"])
        side = m.group(1) if m else "none"
        return f"contract {side}", alpha_of(OUT / "contracts" / f"contract_{side}.png")
    if typ == "player-side-quest":
        return f"psq {sphere}", alpha_of(OUT / "side_quests" / f"psq_{sphere}.png", rotate=True)
    if code in ("143021", "144015"):
        return "burden", alpha_of(OUT / "treasures" / "burden.png")
    if code == "144014":
        return "brace", alpha_of(OUT / "treasures" / "brace.png")
    if code == "21001":
        return "one-ring", alpha_of(OUT / "one_ring" / "painted_out.png")
    if sphere in ("baggins", "fellowship") and typ in ("hero", "ally", "attachment", "event"):
        p = OUT / "templates" / f"{typ}_{sphere}.png"
        return (f"{typ} {sphere}", alpha_of(p)) if p.exists() else None
    return None


def template_of(e):
    """(name, mask) of the template a card is built with, for the 'all' folder."""
    j = job(e) if "hob_code" not in CARDS[e["code"]] else None
    if j:
        return j
    c = CARDS[e["code"]]
    layout, sphere = layout_of(c), sphere_of(c)
    if c["type_code"] == "encounter-side-quest":
        p = OUT / "encounter" / "side_quests" / "esq.png"
        return ("encounter side quest", alpha_of(p, rotate=True)) if p.exists() else None
    if is_encounter(c):
        p = OUT / "treasures" / "burden.png" if sphere == "burden" else OUT / "encounter" / "templates" / f"{layout}_{sphere}.png"
        name = "encounter burden" if sphere == "burden" else f"{layout} {sphere}"
    else:
        p, name = OUT / "templates" / f"{layout}_{sphere}.png", f"{layout} {sphere}"
    return (name, alpha_of(p)) if p.exists() else None


def plain(text):
    return re.sub(r"<[^>]+>|\s+", " ", text or "").strip()


def built(e):
    """The built card of a manifest entry (encounter cards may only have copies "(1)", "(2)")."""
    f = SRC / Path(e["path"]).relative_to(ROOT).with_suffix(".jpg")
    if f.exists():
        return f
    copies = sorted(f.parent.glob(f"{glob_escape(f.stem)} (*).jpg")) if f.parent.exists() else []
    return copies[0] if copies else None


def panes(e, f, a):
    new, old = read(f), read(e["path"])
    h = new.shape[0]
    old = cv2.resize(old, (round(old.shape[1] * h / old.shape[0]), h), interpolation=cv2.INTER_AREA)
    gap = np.full((h, 24, 3), 255, np.uint8)
    return np.hstack([old, gap, new, gap, overlay(new, a)])


def write(target, img):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(target))
    except OSError:  # open in a viewer: the rest still gets written
        print(f"  LOCKED, not written: {target.name}")


def overlay(new, a):
    a = cv2.resize(a, (new.shape[1], new.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    img = new.astype(np.float32) * (1 - TINT) + (RED * a + GREEN * (1 - a)) * TINT
    return img.clip(0, 255).astype(np.uint8)


def main():
    n = 0
    for e in ([] if ONLY_ALL else MANIFEST):
        if e["errata"]:
            continue
        j = job(e)
        if j is None:
            continue
        folder, a = j
        f = SRC / Path(e["path"]).relative_to(ROOT).with_suffix(".jpg")
        if not f.exists():
            print("not built:", f)
            continue
        write(DEST / folder / f"{e['code']} - {Path(e['path']).stem}.jpg", panes(e, f, a))
        n += 1
    print(n, "comparisons")
    # all: one example per template
    groups = {}
    for e in MANIFEST + ENCOUNTER_MANIFEST:
        if e["errata"] or e["code"] not in CARDS or (f := built(e)) is None:
            continue
        t = template_of(e)
        if t is None:
            continue
        groups.setdefault(t[0], []).append((e, f, t[1]))
    codes = []
    for name, cards in sorted(groups.items()):
        if name.rsplit(" ", 1)[-1] in SKIP_SPHERES:  # one coloured sphere (leadership) stands for all four
            continue
        picks = {"example": cards[len(cards) // 2],
                 "longest title": max(cards, key=lambda x: len(CARDS[x[0]["code"]].get("name") or "")),
                 "longest text": max(cards, key=lambda x: len(plain(CARDS[x[0]["code"]].get("text"))))}
        if not LONGEST:
            picks = {"example": picks["example"]}
        for tag, (e, f, a) in picks.items():
            codes.append(e["code"])
            if LIST:
                continue
            write(DEST / "all" / f"{name} - {tag} - {e['code']} - {Path(e['path']).stem}.jpg", panes(e, f, a))
        print(f"all: {name:28} {len(cards):4} cards: " + ", ".join(f"{t} {e['code']}" for t, (e, _, _) in picks.items()))
    print(len(groups), "templates in all")
    if LIST:
        print("CODES " + ",".join(sorted(set(codes))))


if __name__ == "__main__":
    main()
