"""scenario_names.py - the scenario name in the bar under an objective's title, read from the scans.

Usage: python scenario_names.py <out> <data>

Hall of Beorn gives no scenario per card, and the encounter set is not always the name printed in
the bar (the saga objectives print the scenario or the box). So for each objective, objective-ally
and boon the candidates (its encounter set, its pack, the scan's folder, every encounter set of its
pack) are set in the title lettering, and the one most like the scan's own bar wins.
Writes data/scenario_names.json ({code: name}, plus "_score": {code: match}) and comparison pages
out/scenario_check/page_<n>.jpg: the scan's bar, the bar as built, the name and its match.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import titletype
from cards import CARDS, ENCOUNTER_MANIFEST

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
ENC = OUT / "encounter"
LAYOUTS = ("objective", "objective-ally", "objective-ally-boon", "objective-hero", "objective-location")
FONT = OUT / "font"
# the bar's text: x centre, baseline, cap height (measured on the scans)
CX, BASE, CAP = 783, 352, 29.0
BAR = (296, 362, 300, 1262)  # y0, y1, x0, x1: where the name may be
INK = (24, 22, 20)


def stem(e):
    from cards import file_stem
    return file_stem(e)


def lettering(name, cap=CAP, tracking=1.0):
    """The name in the title lettering, all small capitals scaled to the bar's capital height."""
    m, _ = titletype._load(str(FONT))
    small = m["glyphs"].get(f"{ord('a'):04x}", {}).get("height") or m["cap"] * 0.8
    a, base = titletype.render(name.lower(), cap * m["cap"] / small, FONT, tracking)
    return a, base


def place(name, shape, tracking=1.0):
    if not name.strip():
        return np.zeros(shape, np.float32)
    a, base = lettering(name, CAP, tracking)
    out = np.zeros(shape, np.float32)
    h, w = a.shape
    x0, y0 = int(round(CX - w / 2)), int(round(BASE - base))
    ys, xs = slice(max(0, y0), y0 + h), slice(max(0, x0), x0 + w)
    out[ys, xs] = a[max(0, -y0):max(0, -y0) + out[ys, xs].shape[0], max(0, -x0):max(0, -x0) + out[ys, xs].shape[1]]
    return out


def ink(scan):
    y0, y1, x0, x1 = BAR
    g = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1].astype(np.float32)
    bg = cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32)
    return np.clip((bg - g) / 120, 0, 1)


_placed = {}


def score(name, scan_ink):
    y0, y1, x0, x1 = BAR
    if name not in _placed:
        _placed[name] = cv2.GaussianBlur(place(name, (2140, 1568))[y0:y1, x0:x1], (0, 0), 2)
    a, b = _placed[name], cv2.GaussianBlur(scan_ink, (0, 0), 2)
    best = -1
    for dx in range(-24, 25, 4):  # a little play left and right
        rs = np.roll(a, dx, axis=1)
        ra, rb = rs - rs.mean(), b - b.mean()
        best = max(best, float((ra * rb).sum() / (np.sqrt((ra ** 2).sum() * (rb ** 2).sum()) + 1e-6)))
    return best


def candidates(e, card, sets_of_pack):
    c = [card.get("encounter_set"), card.get("pack_name"), Path(e["path"]).parent.name]
    c += sorted(sets_of_pack.get(card.get("pack_code"), ()))
    seen, out = set(), []
    for n in c:
        if n and n.lower() not in seen and n != "Encounter":
            seen.add(n.lower())
            out.append(n)
    return out


def main():
    sets_of_pack = {}
    for c in CARDS.values():
        if c.get("encounter_set") and "hob_code" in c:
            sets_of_pack.setdefault(c["pack_code"], set()).add(c["encounter_set"])
    every = sorted({n for v in sets_of_pack.values() for n in v} | {c.get("pack_name") for c in CARDS.values()
                                                                      if "hob_code" in c and c.get("pack_name")})
    names, scores, rows = {}, {}, []
    for e in ENCOUNTER_MANIFEST:
        if e["errata"]:
            continue
        card = CARDS[e["code"]]
        layout = next((l for l in LAYOUTS if (ENC / "aligned" / l / f"{stem(e)}.png").exists()), None)
        if layout is None:
            continue
        scan = cv2.imdecode(np.fromfile(str(ENC / "aligned" / layout / f"{stem(e)}.png"), np.uint8), cv2.IMREAD_COLOR)
        si = ink(scan)
        if (si > 0.5).sum() < 300:  # an empty bar on the scan: none on the card
            ranked = [(1.0, "")]
        else:
            ranked = sorted(((score(n, si), n) for n in candidates(e, card, sets_of_pack)), reverse=True)
            if ranked[0][0] < 0.45:  # maybe not its pack's: any scenario's name, if clearly better
                other = max((score(n, si), n) for n in every)
                if other[0] > ranked[0][0] + 0.15:
                    ranked.insert(0, other)
            if ranked[0][0] < 0.15:  # nothing like any name: an empty bar
                ranked.insert(0, (1.0, ""))
        s, n = ranked[0]
        names[e["code"]], scores[e["code"]] = n, round(s, 3)
        rows.append((e["code"], layout, n, s, scan))
        print(f"{e['code']:12} {layout:20} {s:.2f}  {n}" + (f"   (next: {ranked[1][1]} {ranked[1][0]:.2f})" if len(ranked) > 1 else ""))
    (DATA / "scenario_names.json").write_text(json.dumps({**names, "_score": scores}, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    pages(rows)


def pages(rows, per=30):
    """Scan's bar | the bar as built, worst match first."""
    d = OUT / "scenario_check"
    d.mkdir(exist_ok=True)
    for f in d.glob("page_*.jpg"):
        f.unlink()
    y0, y1, x0, x1 = 286, 366, 230, 1336
    tpl = {}
    rows = sorted(rows, key=lambda r: r[3])
    for i in range(0, len(rows), per):
        out = []
        for code, layout, n, s, scan in rows[i:i + per]:
            if layout not in tpl:
                tpl[layout] = cv2.imread(str(ENC / "templates" / f"{layout}_encounter.png"), cv2.IMREAD_UNCHANGED)
            t = tpl[layout].astype(np.float32)
            a = t[..., 3:] / 255
            new = t[..., :3] * a + scan * (1 - a)  # the template over this card's own art
            al = place(n, scan.shape[:2])[..., None]
            new = (new * (1 - al) + np.array(INK[::-1], np.float32) * al).astype(np.uint8)
            label = np.full((y1 - y0, 420, 3), 255, np.uint8)
            cv2.putText(label, code, (8, 30), 0, 0.8, (0, 0, 0), 2)
            cv2.putText(label, f"match {s:.2f}", (8, 64), 0, 0.7, (0, 0, 200) if s < 0.5 else (0, 120, 0), 2)
            out.append(np.hstack([label, scan[y0:y1, x0:x1], np.full((y1 - y0, 12, 3), 255, np.uint8), new[y0:y1, x0:x1]]))
            out.append(np.full((6, out[-1].shape[1], 3), 255, np.uint8))
        cv2.imwrite(str(d / f"page_{i // per + 1}.jpg"), np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
