"""template_check.py - the templates as images to draw marks on.

Usage: python template_check.py <out> [layout,...]   (only these: images you are marking stay)
       NEUTRAL=ally,hero python template_check.py <out> ally,hero   (also "<layout> neutral.jpg")
       EXTRA=1 python template_check.py <out>   (only the templates below, none of the others)

For every layout: out/template_check/<layout>.jpg, the template over an example scan, tinted:
transparent red where the template is used, transparent green where the card's own art shows.
The same image, unmarked, goes to out/template_clean/<layout>.jpg. Mark in solid red what should
be template, in solid green what should be the card's art; apply_marks.py reads the difference.

EXTRA=1: the templates outside the layout pipeline, each written only by this mode:
  "<layout> baggins/fellowship.jpg"  the player layouts' baggins and fellowship templates
  "contract A/B/none.jpg"            out/contracts/contract_*.png
  "psq <sphere>.jpg"                 out/side_quests/psq_*.png (player side quests, landscape)
  "esq.jpg"                          out/encounter/side_quests/esq.png (encounter side quests, upright;
                                     its marks are read by encounter_side_quests.py --templates)
  "burden.jpg", "brace.jpg"          out/treasures/ (saga burden frame, Brace of Coneys)
  "one-ring.jpg"                     out/one_ring/template.png: red where the scan was painted out
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from cards import card_of, sphere_of

OUT = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
TINT = 0.28  # how strongly the areas are tinted
RED, GREEN = np.array([40, 40, 230], np.float32), np.array([40, 200, 40], np.float32)  # BGR
PLAYER_SPHERE = ("leadership", "boon", "treasure", "neutral")
# NEUTRAL=ally,hero,...: also the neutral template of these layouts
VARIANT_IMAGES = {"ship-objective", "ship-enemy"}  # "<layout> <variant>.jpg" too, with NEUTRAL set
NEUTRAL = set(filter(None, os.environ.get("NEUTRAL", "").split(",")))
EXTRA = bool(os.environ.get("EXTRA"))
EXTRA_SPHERES = ("baggins", "fellowship")


def middle(files):
    files = sorted(files)
    return files[len(files) // 2] if files else None


def manifest_scan(code):
    import json
    m = json.load(open(OUT.parent / "data" / "manifest.json", encoding="utf8"))
    return next((Path(e["path"]) for e in m if e["code"] == code), None)


def extra_jobs():
    """(name, template png, example scan, alpha png or None) for the EXTRA templates."""
    jobs = []
    for p in sorted((OUT / "templates").glob("*_*.png")):
        layout, sphere = p.stem.rsplit("_", 1)
        if sphere in EXTRA_SPHERES:
            scans = [f for f in (OUT / "aligned" / layout).glob("*.png") if sphere_of(card_of(f)) == sphere]
            jobs.append((f"{layout} {sphere}", p, middle(scans), None))
    ca = OUT / "contracts" / "aligned"
    for side in ("A", "B", "none"):
        scans = [f for f in ca.glob("*.png") if (f"(Side {side})" in f.stem) == (side != "none")
                 and (side != "none" or "(Side" not in f.stem)]
        jobs.append((f"contract {side}", OUT / "contracts" / f"contract_{side}.png", middle(scans), None))
    for p in sorted((OUT / "side_quests").glob("psq_*.png")):
        sphere = p.stem.split("_", 1)[1]
        scans = [f for f in (OUT / "side_quests" / "aligned").glob("*.png") if sphere_of(card_of(f)) == sphere]
        jobs.append((f"psq {sphere}", p, middle(scans), None))
    esq = OUT / "encounter" / "side_quests"
    jobs.append(("esq", esq / "esq.png", middle((esq / "aligned").glob("*.png")), None))
    jobs.append(("burden", OUT / "treasures" / "burden.png", middle((OUT / "treasures" / "aligned" / "burden").glob("*.png")), None))
    jobs.append(("brace", OUT / "treasures" / "brace.png", manifest_scan("144014"), None))
    jobs.append(("one-ring", OUT / "one_ring" / "template.png", manifest_scan("21001"), OUT / "one_ring" / "painted_out.png"))
    return [j for j in jobs if j[1].exists()]


def main():
    jobs = []
    for d, aligned in ((OUT / "templates", OUT / "aligned"), (OUT / "encounter" / "templates", OUT / "encounter" / "aligned")):
        layouts = {}
        for p in sorted(d.glob("*_*.png")):
            layout, sphere = p.stem.rsplit("_", 1)
            if (aligned / layout).is_dir():
                layouts.setdefault(layout, {})[sphere] = p
        for layout, by_sphere in layouts.items():
            sph = next((s for s in PLAYER_SPHERE + ("encounter",) if s in by_sphere), next(iter(by_sphere)))
            p = by_sphere[sph]
            scans = sorted((aligned / layout).glob("*.png"))
            same = [f for f in scans if sphere_of(card_of(f)) == sph]  # an example of this sphere (not a ship)
            scans = same or scans
            jobs.append((layout, p, scans[len(scans) // 2] if scans else None))
            for v in VARIANT_IMAGES & set(by_sphere):
                vs = [f for f in sorted((aligned / layout).glob("*.png")) if sphere_of(card_of(f)) == v]
                jobs.append((f"{layout} {v}", by_sphere[v], vs[len(vs) // 2] if vs else None))
            # the neutral template of a player layout: "<layout> neutral.jpg", over a neutral card
            if NEUTRAL and layout in NEUTRAL and "neutral" in by_sphere:
                ns = [f for f in scans if sphere_of(card_of(f)) == "neutral"]
                jobs.append((f"{layout} neutral", by_sphere["neutral"], ns[len(ns) // 2] if ns else None))
    jobs = [(n, p, s, None) for n, p, s in jobs
            if not (ONLY and n.split(" ")[0] not in ONLY or bool(NEUTRAL) != (" " in n))]  # NEUTRAL: only those
    if EXTRA:
        jobs = [j for j in extra_jobs() if not ONLY or j[0].split(" ")[0] in ONLY]
    for d in ("template_check", "template_clean"):
        (OUT / d).mkdir(exist_ok=True)
    for layout, p, scan, alpha in jobs:
        t = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)
        a = t[..., 3:] / 255 if t.shape[2] == 4 else np.ones(t.shape[:2] + (1,), np.float32)
        if alpha is not None:
            a = cv2.imread(str(alpha), cv2.IMREAD_GRAYSCALE).astype(np.float32)[..., None] / 255
        back = np.full(t.shape[:2] + (3,), 128, np.float32)
        if scan is not None:
            back = cv2.imdecode(np.fromfile(str(scan), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
            if back.shape[:2] != t.shape[:2]:
                back = cv2.resize(back, t.shape[1::-1], interpolation=cv2.INTER_AREA)
        front = t[..., :3] * (1 - TINT) + RED * TINT
        back = back * (1 - TINT) + GREEN * TINT
        img = (front * a + back * (1 - a)).clip(0, 255).astype(np.uint8)
        for d in ("template_check", "template_clean"):
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(OUT / d / f"{layout}.jpg"))
        print(f"{layout:22} {p.name:28} over {scan.name if scan else '(grey)'}")


if __name__ == "__main__":
    main()
