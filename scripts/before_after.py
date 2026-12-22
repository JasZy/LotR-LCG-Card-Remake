"""before_after.py - scan, the previous build and a fresh build of chosen cards, side by side.

usage: python before_after.py <out dir> <build dir> <code[:note]> ...
The fresh cards are built into <build dir> (build_cards.py / build_encounter.py with CARDS_OUT);
"before" is the card in D:/LotR LCG/_remade_build. The deviation CSVs are kept as they were.
Writes <out dir>/<code>.jpg per card and <out dir>/all.jpg.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SCANS = Path("D:/LotR LCG/Enhanced Proxies")
BEFORE = Path("D:/LotR LCG/_remade_build")
FONT = "C:/Windows/Fonts/arialbd.ttf"
H = 900


def font(n):
    return ImageFont.truetype(FONT, n)


def main():
    out, build = Path(sys.argv[1]), Path(sys.argv[2])
    items = [a.split(":", 1) + [""] for a in sys.argv[3:]]
    out.mkdir(parents=True, exist_ok=True)
    man = {e["code"]: (e, False) for e in json.load(open(ROOT / "data/manifest.json", encoding="utf8"))}
    man.update({e["code"]: (e, True) for e in json.load(open(ROOT / "data/encounter_manifest.json", encoding="utf8"))})
    player = [c for c, *_ in items if not man[c][1]]
    enc = [c for c, *_ in items if man[c][1]]
    env = {**os.environ, "CARDS_OUT": str(build), "PYTHONIOENCODING": "utf-8",
           "ENC_LAYOUTS": "enemy,treachery,location,objective,objective-ally,objective-ally-boon,objective-hero,objective-location"}
    keep = [ROOT / "out/deviation_player.csv", ROOT / "out/encounter/deviation_encounter.csv"]
    saved = {p: p.read_bytes() for p in keep if p.exists()}
    try:
        sd = ROOT / "scripts"
        if player:
            subprocess.run([sys.executable, "build_cards.py", "../out", "../data", ",".join(player)], cwd=sd, env=env,
                           stdout=subprocess.DEVNULL, check=True)
        if enc:
            subprocess.run([sys.executable, "build_encounter.py", "../out", "../data", ",".join(enc)], cwd=sd, env=env,
                           stdout=subprocess.DEVNULL, check=True)
    finally:
        for p, b in saved.items():
            p.write_bytes(b)
    sheets = []
    for code, note, *_ in items:
        e = man[code][0]
        rel = Path(e["path"]).relative_to(SCANS).with_suffix("")
        cands = [rel.with_suffix(".jpg"), rel.with_name(rel.name + " (1)").with_suffix(".jpg")]
        new = next((build / c for c in cands if (build / c).exists()), None)
        old = next((BEFORE / c for c in cands if (BEFORE / c).exists()), None)
        if new is None:
            print("not built:", code)
            continue
        panes = [("scan", Path(e["path"])), ("before", old), ("after", new)]
        ims = []
        for cap, p in panes:
            if p is None:
                continue
            im = Image.open(p).convert("RGB")
            im = im.resize((round(im.width * H / im.height), H), Image.LANCZOS)
            c = Image.new("RGB", (im.width, H + 50), "white")
            c.paste(im, (0, 50))
            ImageDraw.Draw(c).text((4, 8), cap, fill="black", font=font(32))
            ims.append(c)
        w = sum(i.width for i in ims) + 20 * (len(ims) - 1)
        sheet = Image.new("RGB", (w, H + 130), "white")
        d = ImageDraw.Draw(sheet)
        d.text((4, 4), f"{e['name']} ({code})", fill=(160, 0, 0), font=font(36))
        d.text((4, 46), note, fill="black", font=font(26))
        x = 0
        for i in ims:
            sheet.paste(i, (x, 80))
            x += i.width + 20
        sheet.save(out / f"{code}.jpg", quality=90)
        sheets.append(sheet)
        print(out / f"{code}.jpg")


if __name__ == "__main__":
    main()
