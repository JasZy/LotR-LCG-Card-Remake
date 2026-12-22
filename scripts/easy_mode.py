"""easy_mode.py - which encounter card copies are taken out in easy mode, and their golden ring.

Easy mode removes the copies whose encounter set icon has a golden ring. The early printings had no
rings (Shadows of Mirkwood to Heirs of Numenor), so the scans cannot tell: Hall of Beorn's scenario
pages list every card's count in normal and in easy mode, and the difference is the number of
golden copies. Where only some copies are golden, they are the last ones of the card in the set
(the scans: Core-091 6/14, Core-115 2/10, TGH-070 7/9, TLR-045 8/9 golden; ASitE-013 2/10,
ASitE-058 1/9 not).

  1. data/easy_mode.json: card code -> golden copies (only cards with any), from the scenario pages
     (cached under out/encounter/hob_scenarios/)
  2. out/encounter/gold_ring.png: the ring, averaged from the scans that have it (BGRA, the ring
     only, centred on the disc)

Run: easy_mode.py OUT DATA [--refetch]
"""
import html
import json
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
CACHE = OUT / "encounter" / "hob_scenarios"
HOB = "https://hallofbeorn.com"
ROW = re.compile(r'href="/LotR/Details/([^"]+)"><span[^>]*>[^<]*</span></a>\s*'
                 r'<span[^>]*>([^<]*)</span>\s*<span[^>]*>([^<]*)</span>\s*<span[^>]*>([^<]*)</span>')
# disc centres per layout (build_encounter.LAYOUT), where the scans' ring sits
DISC = {"enemy": (1313, 1095), "treachery": (1310, 1096), "location": (1311, 1097),
        "objective": (1286, 1107), "objective-ally": (1289, 1107), "objective-location": (1286, 1107)}
HALF = 110          # patch half size
RING = (70, 92)     # radii (px) between which the ring lies


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")


def golden_copies(refetch=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    index = CACHE / "_index.html"
    if refetch or not index.exists():
        index.write_text(get(HOB + "/LotR/Scenarios"), encoding="utf-8")
    links = sorted(set(re.findall(r'href="(/LotR/Scenarios/[^"#?]+)"', index.read_text(encoding="utf-8"))))
    gold = defaultdict(int)
    for link in links:
        f = CACHE / (link.rsplit("/", 1)[-1] + ".html")
        if refetch or not f.exists():
            f.write_text(get(HOB + link), encoding="utf-8")
            time.sleep(0.3)
        for slug, normal, easy, _nightmare in ROW.findall(f.read_text(encoding="utf-8")):
            num = lambda s: 0 if s.strip() in ("-", "") else int(s)
            try:
                gold[html.unescape(slug)] = max(gold[html.unescape(slug)], num(normal) - num(easy))
            except ValueError:
                pass
    cards = json.loads((DATA / "encounter_cards.json").read_text(encoding="utf-8"))
    out = {}
    for c in cards:
        g = gold.get(c["url"].rsplit("/", 1)[-1], 0)
        if g > 0:
            out[c["code"]] = min(g, c.get("quantity") or 1)
    (DATA / "easy_mode.json").write_text(json.dumps(out, indent=0, sort_keys=True), encoding="utf-8")
    print(f"{len(links)} scenarios: {len(out)} cards with golden copies -> data/easy_mode.json")
    return out


def ring_share(patch):
    """Share of the ring band that is gold."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[-HALF:HALF, -HALF:HALF]
    band = (np.hypot(xx, yy) > RING[0]) & (np.hypot(xx, yy) < RING[1] - 6)
    h, s, v = hsv[..., 0][band], hsv[..., 1][band], hsv[..., 2][band]
    return float(((h > 8) & (h < 30) & (s > 110) & (v > 110)).mean())


def gold_ring(gold):
    patches = []
    for layout, (cx, cy) in DISC.items():
        for f in sorted((OUT / "encounter" / "aligned" / layout).glob("*.png")):
            if f.name.split(" - ")[0] not in gold:
                continue
            im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            p = im[cy - HALF:cy + HALF, cx - HALF:cx + HALF]
            if ring_share(p) > 0.3:
                patches.append(p.astype(np.float32))
    print(f"golden ring from {len(patches)} scans")
    # line them up on the running median (the alignment leaves a few px)
    ref = np.median(patches, axis=0)
    for _ in range(2):
        g0 = cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)
        lined = []
        for p in patches:
            (dx, dy), _ = cv2.phaseCorrelate(g0, cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64))
            if abs(dx) > 8 or abs(dy) > 8:
                continue
            lined.append(cv2.warpAffine(p, np.float32([[1, 0, -dx], [0, 1, -dy]]), (2 * HALF, 2 * HALF),
                                        borderMode=cv2.BORDER_REPLICATE))
        ref = np.median(lined, axis=0)
    # the ring alone: where the median is gold, closed into a clean annulus, feathered
    hsv = cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2HSV)
    goldish = ((hsv[..., 0] > 6) & (hsv[..., 0] < 32) & (hsv[..., 1] > 80) & (hsv[..., 2] > 70))
    # the ring's own centre (a little above the disc point): a circle fitted to the gold pixels
    ys, xs = np.nonzero(cv2.morphologyEx(goldish.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    A = np.c_[2 * xs, 2 * ys, np.ones(len(xs))]
    (ccx, ccy, c0), *_ = np.linalg.lstsq(A, xs ** 2 + ys ** 2, rcond=None)
    yy, xx = np.mgrid[0:2 * HALF, 0:2 * HALF]
    r = np.hypot(xx - ccx, yy - ccy)
    print(f"ring centre {ccx - HALF:+.1f}, {ccy - HALF:+.1f} px from the disc point")
    prof = [goldish[(r >= k) & (r < k + 1)].mean() for k in range(HALF)]
    inside = [k for k in range(HALF) if prof[k] > 0.5]
    r0, r1 = min(inside), max(inside) + 1
    # drawn in perspective (thick at the top, thin at the bottom): the ring is where it is gold,
    # closed over the dark letters of its inscription, within the band
    m = cv2.morphologyEx(goldish.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = m * ((r > r0 - 14) & (r < r1 + 4))
    alpha = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.0)
    print(f"ring radii {r0}..{r1} px")
    out = np.dstack([ref, alpha * 255]).round().clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(OUT / "encounter" / "gold_ring.png"), out)
    return r0, r1


def main():
    gold = golden_copies("--refetch" in sys.argv)
    gold_ring(gold)


if __name__ == "__main__":
    main()
