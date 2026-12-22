"""template_overview.py - every template next to an original scan of the same type (and sphere).
Pairs are laid out in a grid, one sheet per group (player, encounter, other) plus one sheet with all.

usage: python template_overview.py <out dir>
"""
import json, os, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
O = ROOT / "out"
FONT = "C:/Windows/Fonts/arialbd.ttf"
H = 560  # card height in the sheet


def font(size):
    return ImageFont.truetype(FONT, size)


def on_checker(p):
    """The template over a light checkerboard, so see-through areas show."""
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    d = ImageDraw.Draw(bg)
    s = 40
    for y in range(0, im.height, s):
        for x in range((y // s) % 2 * s, im.width, 2 * s):
            d.rectangle((x, y, x + s - 1, y + s - 1), fill=(205, 235, 235, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB")


def fit(im):
    return im.resize((round(im.width * H / im.height), H), Image.LANCZOS)


def pair(name, tpl, scan, scan_name):
    t, s = on_checker(tpl), Image.open(scan).convert("RGB")
    if (t.width > t.height) != (s.width > s.height):  # side quests: landscape template, portrait scan
        s = s.rotate(90, expand=True)
    a, b = fit(t), fit(s)
    w = a.width + b.width + 10
    out = Image.new("RGB", (w, H + 78), "white")
    out.paste(a, (0, 70)); out.paste(b, (a.width + 10, 70))
    d = ImageDraw.Draw(out)
    d.text((2, 2), name, fill=(160, 0, 0), font=font(26))
    d.text((2, 36), "template", fill="black", font=font(20))
    d.text((a.width + 12, 36), ("scan: " + scan_name)[:34], fill="black", font=font(20))
    return out


def grid(tiles, cols, title):
    w = max(t.width for t in tiles); h = max(t.height for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * (w + 30), rows * (h + 30) + 70), "white")
    ImageDraw.Draw(out).text((10, 10), title, fill="black", font=font(44))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (w + 30), 70 + (i // cols) * (h + 30)))
    return out


def main():
    dest = Path(sys.argv[1]); dest.mkdir(parents=True, exist_ok=True)
    pm = json.load(open(ROOT / "data/manifest.json", encoding="utf8"))
    em = json.load(open(ROOT / "data/encounter_manifest.json", encoding="utf8"))

    def first(man, **kw):
        for e in man:
            if all(e.get(k) == v for k, v in kw.items()):
                return e["path"], e["name"]
        return None

    def aligned(folder, contains=""):
        for f in sorted(Path(folder).iterdir()):
            if contains in f.name and f.suffix == ".png":
                return f, f.stem
        return None

    groups = {"player": [], "encounter": [], "other": []}
    for t in sorted((O / "templates").glob("*.png")):
        layout, sphere = t.stem.split("_", 1)
        if layout in ("treasure", "treasure-hobbit"):
            s = aligned(O / "aligned" / layout)
        else:
            s = first(pm, type=layout, sphere=sphere)
        groups["player"].append((t.stem, t, s))
    enc_type = {"enemy_encounter": dict(type="enemy"), "enemy_ship-enemy": dict(type="ship-enemy"),
                "location_encounter": dict(type="location"), "objective_encounter": dict(type="objective"),
                "objective-ally_encounter": dict(type="objective-ally"),
                "objective-ally_ship-objective": dict(type="ship-objective"),
                "objective-ally_objective-hero": dict(type="objective-hero"),
                "objective-hero_encounter": dict(type="objective-hero"),
                "objective-location_encounter": dict(type="objective-location"),
                "treachery_encounter": dict(type="treachery")}
    for t in sorted((O / "encounter/templates").glob("*.png")):
        if t.stem == "objective-ally-boon_encounter":
            s = aligned(O / "encounter/aligned/objective-ally-boon")
        else:
            s = first(em, **enc_type[t.stem])
        groups["encounter"].append((t.stem, t, s))
    for side in ("A", "B", "none"):
        s = aligned(O / "contracts/aligned", f"(Side {side})" if side != "none" else "")
        if side == "none":  # the one-sided contract: no "(Side" in its name
            s = next(((f, f.stem) for f in sorted((O / "contracts/aligned").glob("*.png")) if "(Side" not in f.name), None)
        groups["other"].append((f"contract_{side}", O / f"contracts/contract_{side}.png", s))
    for t in sorted((O / "side_quests").glob("psq_*.png")):
        groups["other"].append((t.stem, t, first(pm, type="player-side-quest", sphere=t.stem[4:])))
    groups["other"].append(("treasure burden", O / "treasures/burden.png", aligned(O / "treasures/aligned/burden")))
    groups["other"].append(("treasure brace (Brace of Coneys)", O / "treasures/brace.png", first(pm, name="Brace of Coneys")))
    groups["other"].append(("The One Ring", O / "one_ring/template.png", first(pm, name="The One Ring")))

    sheets = []
    for g, items in groups.items():
        tiles = []
        for name, tpl, s in items:
            if s is None:
                print("no scan for", name); continue
            tiles.append(pair(name, tpl, s[0], s[1]))
        sh = grid(tiles, 4, f"Templates: {g} ({len(tiles)})")
        sh.save(dest / f"templates_{g}.jpg", quality=88)
        print(dest / f"templates_{g}.jpg", sh.size)


if __name__ == "__main__":
    main()
