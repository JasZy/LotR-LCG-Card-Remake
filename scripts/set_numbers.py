"""set_numbers.py - every encounter card's numbers in its set, "n/m", from what the scans print.

build_encounter.py numbers the copies of a set one after another in collector order. That goes wrong
where the printed cards do otherwise: campaign cards and burdens carry no number in the set (rules,
in build_encounter.py), and a few sets number cards printed elsewhere in the box first, count a
double-sided card once, or hold a card Hall of Beorn puts in another set. The scans show the truth:
read_set_numbers.py reads the "n/m" of every scan. Here each read card gets
  total: the m its scan prints
  start: its copies are a run of numbers holding the printed n; of the possible runs, the one closest
         to where the rules put it (a scan may show any of its copies)
A reading that does not fit its neighbours is overruled (the reader takes a 4 for a 1 now and then);
cards that no longer fit within the printed total get no number, as on the cards.
Writes data/set_numbers.json: code -> [first number, total], with the set as a third item for a card
printed in another set than Hall of Beorn gives (its set icon is that set's), or null: no number.
Run: set_numbers.py OUT DATA
"""
import contextlib
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    import build_encounter as be
    from cards import CARDS

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
MIN_SCORE = 0.42


def readings():
    best = {}
    for name in ("set_numbers_read.csv", "set_numbers_read_test.csv"):  # the second: re-read with every total allowed
        p = OUT / "encounter" / name
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            score = float(r["score"])
            if score < MIN_SCORE:
                continue
            if r["code"] not in best or score >= best[r["code"]][2]:
                best[r["code"]] = (int(r["n"]), int(r["m"]), score)
    return best


def place(codes, read, trusted, total, sq_first=True):
    """Numbers for one set: the trusted read cards in the order of their printed numbers; before
    each, the unread cards that come before it in collector order (encounter side quests first, at
    the start of the set, when sq_first), as far as there is room; the unread rest after the last. An unread card
    named as a read one is its other side (double-sided) and shares its number; a card that no longer
    fits within the total gets none (flip sides, boons and side quests printed without one).
    Returns code -> [first, total] or None, and a score: readings held minus gaps and dropped cards."""
    idx = {c: i for i, c in enumerate(codes)}
    q = {c: CARDS[c].get("quantity") or 1 for c in codes}
    names = {CARDS[c]["name"]: c for c in trusted}
    pool = [c for c in codes if c not in trusted and not (q[c] == 1 and CARDS[c]["name"] in names)]
    pool.sort(key=lambda c: (sq_first and CARDS[c]["type_code"] != "encounter-side-quest", idx[c]))
    out, nxt, prev, gaps = {}, 1, None, 0
    for r in sorted(trusted, key=lambda c: (read[c][0], idx[c])):
        n = read[r][0]
        for c in [c for c in pool if idx[c] < idx[r] or (sq_first and nxt == 1 and CARDS[c]["type_code"] == "encounter-side-quest")]:
            if nxt + q[c] <= n:
                out[c] = [nxt, total]
                nxt += q[c]
                pool.remove(c)
        for c in list(pool):  # a gap before n: filled by a card printed further on (Find Shelter 18)
            if nxt + q[c] <= n - q[r] + 1 and not (prev and prev[0] == n):
                out[c] = [nxt, total]
                nxt += q[c]
                pool.remove(c)
        if prev and prev[0] == n and q[r] == 1:  # the other side of a double-sided card: same number
            first = prev[1]
        else:
            first = max(nxt, n - q[r] + 1)  # the earliest run that holds n, else straight after
            gaps += first - nxt
        prev = (n, first)
        out[r] = [first, total]
        nxt = max(nxt, first + q[r])
    pool.sort(key=lambda c: idx[c])
    for c in pool:
        out[c] = [nxt, total] if nxt + q[c] - 1 <= total else None
        nxt += q[c]
    for c in codes:
        if c not in out:  # the other side of a read card
            out[c] = list(out[names[CARDS[c]["name"]]])
    held = sum(1 for c in codes if c in read and out[c] and out[c][0] <= read[c][0] < out[c][0] + q[c])
    end = max(o[0] + q[c] - 1 for c, o in out.items() if o)
    dropped = sum(1 for o in out.values() if o is None)
    return out, held - 0.3 * gaps - 0.3 * abs(end - total) - 0.2 * dropped


def main():
    read = readings()
    rules = be.RULE_SET_NUMBER  # code -> (first, total) by the rules alone
    out, changed, distrusted, moved = {}, [], [], {}
    by_set = defaultdict(list)
    for code, c in CARDS.items():
        if code in rules:
            by_set[(c["pack_code"], c["encounter_set"])].append(code)
    for codes in by_set.values():
        codes.sort(key=lambda c: rules[c][0])  # collector order (the rules' numbering)
    totals = {k: Counter(read[c][1] for c in v if c in read).most_common(1) for k, v in by_set.items()}
    totals = {k: t[0][0] for k, t in totals.items() if t}
    # a card whose scan prints another set's total belongs to that set (The Corsair Fleet, 1/45 of
    # the Pelennor Fields)
    for key, codes in list(by_set.items()):
        for c in [c for c in codes if c in read and read[c][1] != totals.get(key)]:
            home = [k for k, t in totals.items() if k[0] == key[0] and k != key and t == read[c][1]]
            if len(home) == 1:
                codes.remove(c)
                by_set[home[0]].insert(0, c)
                moved[c] = home[0][1]
    for key, codes in by_set.items():
        if key not in totals:
            for c in codes:
                out[c] = list(rules[c])
            continue
        total = totals[key]
        # encounter side quests first (Desert Crossing: Seek Shade 1) or in collector order (The
        # Weather Hills: Find Shelter 18); whichever holds more readings, side quests first on a tie
        fits = []
        for sq_first in (True, False):
            trusted = [c for c in codes if c in read and read[c][1] == total]
            dropped = []
            best, score = place(codes, read, trusted, total, sq_first)
            while True:  # drop the reading that most improves the fit (a 4 read as a 1, 11 as 31)
                tries = [(place(codes, read, [t for t in trusted if t != c], total, sq_first), c) for c in trusted]
                if not tries:
                    break
                (o, sc), c = max(tries, key=lambda x: x[0][1])
                if sc <= score:
                    break
                best, score = o, sc
                trusted.remove(c)
                dropped.append(c)
            fits.append((score, sq_first, best, trusted, dropped))
        score, _, best, trusted, dropped = max(fits, key=lambda f: (f[0], f[1]))
        distrusted += dropped
        out.update(best)
        for c in codes:
            if (tuple(out[c]) if out[c] else None) != tuple(rules[c]):
                changed.append((c, rules[c], out[c], "read" if c in trusted else "misread" if c in distrusted else "placed"))
    for c, home in moved.items():  # the set whose icon it carries: [first, total, set]
        if out.get(c):
            out[c] = out[c] + [home]
    (DATA / "set_numbers.json").write_text(json.dumps(out, indent=0, sort_keys=True), encoding="utf-8")
    print(f"{len(out)} cards, {len(read)} read from their scans; {len(distrusted)} readings overruled by "
          f"their neighbours; {len(changed)} differ from the rules")
    for code, old, new, why in sorted(changed):
        print(f"  {code:13} {old[0]}/{old[1]} -> {'%d/%d' % tuple(new) if new else 'none'}  ({why})  {CARDS[code]['name']}")


if __name__ == "__main__":
    main()
