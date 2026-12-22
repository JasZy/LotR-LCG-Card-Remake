"""sort_by_type.py - move built cards from the collection's folders into one folder per type and sphere.

Usage: python sort_by_type.py <built cards folder> <destination>

Every card in the built folder (as build_cards.py and build_encounter.py write it, in the scan
collection's folders) goes to <destination>/<type>/<sphere>/<code> - <file name>; encounter cards
have no sphere and go to <destination>/<type>/. Files no scan explains go to <destination>/_other,
in their own folders. Handy to compare all cards of one frame side by side.
"""
import os
import shutil
import sys
from glob import escape as glob_escape
from pathlib import Path

from cards import CARDS, ENCOUNTER_MANIFEST, MANIFEST, is_encounter, layout_of, sphere_of

SRC, DEST = Path(sys.argv[1]), Path(sys.argv[2])
ROOT = Path(os.path.commonpath([m["path"] for m in MANIFEST]))


def main():
    moved, other = 0, 0
    for e in MANIFEST + ENCOUNTER_MANIFEST:
        f0 = SRC / Path(e["path"]).relative_to(ROOT).with_suffix(".jpg")
        copies = [g for g in f0.parent.glob(f"{glob_escape(f0.stem)} (*).jpg") if g.stem[len(f0.stem) + 2:-1].isdigit()]
        for f in [f0] + sorted(copies, key=lambda g: int(g.stem[len(f0.stem) + 2:-1])):  # encounter copies: "(1)", "(2)"
            if not f.exists():
                continue
            c = CARDS[e["code"]]
            layout = layout_of(c) or c.get("type_code") or "unknown"
            folder = DEST / layout if is_encounter(c) else DEST / layout / (sphere_of(c) or "none")
            folder.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), folder / f"{e['code']} - {f.name}")
            moved += 1
    for f in SRC.rglob("*.jpg"):
        out = DEST / "_other" / f.relative_to(SRC)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), out)
        other += 1
    print(moved, "cards sorted,", other, "other files to _other")


if __name__ == "__main__":
    main()
