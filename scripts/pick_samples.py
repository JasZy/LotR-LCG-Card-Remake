"""pick_samples.py - a random sample of cards to check every layout with.

Usage: python pick_samples.py [per group, default 5] [seed]

Player layouts: one sphere picked at random, plus neutral where the layout has neutral cards.
Encounter layouts: every group (the layout, and each of its variants such as the ship-enemy).
Prints two lines: the player codes and the encounter codes, comma separated, for
build_cards.py and build_encounter.py.
"""
import random
import sys

from cards import CARDS, ENCOUNTER_MANIFEST, MANIFEST, is_encounter, layout_of, sphere_of

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else None)


def main():
    groups = {}
    for e in MANIFEST + ENCOUNTER_MANIFEST:
        c = CARDS.get(e["code"])
        if e["errata"] or not c or not layout_of(c):
            continue
        groups.setdefault((is_encounter(c), layout_of(c), sphere_of(c)), set()).add(e["code"])
    chosen = []
    for enc in (False, True):
        layouts = sorted({l for e_, l, s in groups if e_ == enc})
        for layout in layouts:
            spheres = sorted(s for e_, l, s in groups if e_ == enc and l == layout)
            if enc:
                pick = spheres
            else:
                coloured = [s for s in spheres if s != "neutral"]
                pick = ([rng.choice(coloured)] if coloured else []) + (["neutral"] if "neutral" in spheres else [])
            for s in pick:
                codes = sorted(groups[(enc, layout, s)])
                chosen.append((enc, rng.sample(codes, min(N, len(codes)))))
                print(f"{layout:20} {s:15} {len(codes):4} cards", file=sys.stderr)
    print(",".join(c for enc, cs in chosen if not enc for c in cs))
    print(",".join(c for enc, cs in chosen if enc for c in cs))


if __name__ == "__main__":
    main()
