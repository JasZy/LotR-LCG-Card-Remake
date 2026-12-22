"""problem_examples.py - one sheet per open problem: the scan (old) and the rebuilt card (new)
side by side, with zoomed crops of the problem area. Reads the double-pane review images in
Remade Proxies; crop boxes are given in the review image's pixels.

usage: python problem_examples.py <out dir>
"""
import os, sys
from PIL import Image, ImageDraw, ImageFont

RP = "D:/LotR LCG/Remade Proxies"
EP = "D:/LotR LCG/Enhanced Proxies"
FONT = "C:/Windows/Fonts/arialbd.ttf"


def font(size):
    return ImageFont.truetype(FONT, size)


def fit(im, h):
    return im.resize((round(im.width * h / im.height), h), Image.LANCZOS)


def scaled(box, s):
    return tuple(round(v * s) for v in box)


def labelled(im, text, size=34):
    pad = size + 16
    out = Image.new("RGB", (im.width, im.height + pad), "white")
    out.paste(im, (0, pad))
    ImageDraw.Draw(out).text((6, 6), text, fill="black", font=font(size))
    return out


def row(ims, gap=24, bg="white"):
    w = sum(i.width for i in ims) + gap * (len(ims) - 1)
    h = max(i.height for i in ims)
    out = Image.new("RGB", (w, h), bg)
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out


def column(ims, gap=30):
    w = max(i.width for i in ims)
    h = sum(i.height for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for i in ims:
        out.paste(i, (0, y))
        y += i.height + gap
    return out


def sheet(title, notes, review, s, zooms, out_path, card_h=1100, zoom_h=420):
    """review: path of a double-pane image; s: its display->pixel scale;
    zooms: [(caption, old_box, new_box)] in display coordinates."""
    im = Image.open(review).convert("RGB")
    mid = im.width // 2
    old, new = im.crop((0, 0, mid, im.height)), im.crop((mid, 0, im.width, im.height))
    top = row([labelled(fit(old, card_h), "OLD (scan)"), labelled(fit(new, card_h), "NEW (rebuilt)")])
    parts = [top]
    for cap, ob, nb in zooms:
        a, b = im.crop(scaled(ob, s)), im.crop(scaled(nb, s))
        h = zoom_h if max(a.height, b.height) < 3 * zoom_h else zoom_h * 2
        h = min(h, round(800 * a.height / a.width))  # each crop at most ~800 px wide
        parts.append(labelled(row([labelled(fit(a, h), "old", 26), labelled(fit(b, h), "new", 26)]), cap, 30))
    body = column(parts)
    head = Image.new("RGB", (max(body.width, 1400), 60 + 40 * len(notes)), "white")
    d = ImageDraw.Draw(head)
    d.text((10, 8), title, fill=(160, 0, 0), font=font(44))
    for i, n in enumerate(notes):
        d.text((14, 64 + 40 * i), n, fill="black", font=font(28))
    final = column([head, body])
    final.save(out_path, quality=90)
    print(out_path, final.size)


def scans_only(title, notes, paths, out_path, card_h=900):
    ims = [labelled(fit(Image.open(p).convert("RGB"), card_h), cap, 30) for cap, p in paths]
    body = row(ims)
    head = Image.new("RGB", (body.width, 60 + 40 * len(notes)), "white")
    d = ImageDraw.Draw(head)
    d.text((10, 8), title, fill=(160, 0, 0), font=font(44))
    for i, n in enumerate(notes):
        d.text((14, 64 + 40 * i), n, fill="black", font=font(28))
    column([head, body]).save(out_path, quality=90)
    print(out_path)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    saga = f"{RP}/20 - The Lord of the Rings Saga/02 - The Road Darkens/Encounter/Journey in the Dark"
    sheet("1. Saga burden built with the normal treachery template",
          ["Pursued by the Enemy (RD-086). Scan: red frame, chains on the text box, whiter parchment.",
           "New: grey treachery frame, no chains, set count 39/43 that the scan does not have."],
          f"{saga}/086 - Pursued by the Enemy.jpg", 1.345,
          [("Frame, banner and chains", (100, 820, 1100, 1010), (1270, 820, 2270, 1010)),
           ("Title column", (100, 20, 260, 820), (1270, 20, 1430, 820))],
          f"{out}/1_burden_template.jpg")
    sheet("2. Wrong encounter set icon on saga burdens",
          ["Pursued by the Enemy: scan shows the Black Rider icon, new shows a swirl icon."],
          f"{saga}/086 - Pursued by the Enemy.jpg", 1.345,
          [("Set icon", (880, 740, 1070, 930), (2040, 740, 2230, 930))],
          f"{out}/2_burden_set_icon.jpg")
    sheet("3a. Outlier: Mordor Warg (enemy)",
          ["Scan has a red-black border on the left; new has grey frame there.",
           "New also has a smeared/streaked right edge (edge fill), seen on many cards."],
          f"{RP}/13 - The Sands of Harad/Encounter/Mordor Orcs/064 - Mordor Wargs (1).jpg", 1.345,
          [("Left column", (0, 100, 380, 900), (1182, 100, 1562, 900)),
           ("Right edge", (900, 250, 1165, 750), (2060, 250, 2324, 750))],
          f"{out}/3a_mordor_warg.jpg")
    sheet("3b. Outlier: ship-objective (high score by design, but check these)",
          ["Dol Amroth Warship. Scan background is a mirrored-text bleed, so a high score is expected.",
           "Real faults in new: '(Sunny)' written as a word instead of the icon; set count 1/26 vs 2/26."],
          f"{RP}/12 - Dream-chaser/05 - A Storm on Cobas Haven/Encounter/123 - Dol Amroth Warship (1).jpg", 1.345,
          [("On-course icon", (170, 1075, 900, 1165), (1340, 1115, 2140, 1215)),
           ("Set count", (900, 880, 1040, 935), (2060, 885, 2200, 945)),
           ("Right edge", (900, 250, 1165, 750), (2060, 250, 2324, 750))],
          f"{out}/3b_ship_objective.jpg")
    sheet("4a. Side quest (own script, not in template_check, no hand marks)",
          ["Gather Information: white glow/halo around the text box and the title banner in new."],
          f"{RP}/09 - The Lost Realm/Player/014 - Gather Information.jpg", 1.19,
          [("Text box edge", (80, 40, 520, 700), (1270, 40, 1710, 700))],
          f"{out}/4a_side_quest.jpg")
    sheet("4b. Contract (own script, not in template_check, no hand marks)",
          ["The Burglar's Turn: smudge left of the title banner and a smeared right edge in new."],
          f"{RP}/18 - The Vengeance of Mordor/01 - Wrath and Ruin/Player/024 - The Burglar_s Turn (Side A).jpg", 1.35,
          [("Title banner", (60, 640, 1060, 800), (1230, 640, 2230, 800)),
           ("Right edge", (900, 300, 1165, 800), (2060, 300, 2324, 800))],
          f"{out}/4b_contract.jpg")
    sheet("6. Black spot left of the hit point digit",
          ["Leftover of a scan digit in the hit point circle (enemy template). Also on ship-objectives."],
          f"{RP}/13 - The Sands of Harad/Encounter/Mordor Orcs/064 - Mordor Wargs (1).jpg", 1.345,
          [("Mordor Warg hit points", (150, 730, 340, 890), (1320, 730, 1510, 890))],
          f"{out}/6_hp_spot_enemy.jpg")
    sheet("6b. Same spot on a ship-objective",
          ["Dol Amroth Warship hit points."],
          f"{RP}/12 - Dream-chaser/05 - A Storm on Cobas Haven/Encounter/123 - Dol Amroth Warship (1).jpg", 1.345,
          [("Hit points", (160, 740, 340, 920), (1330, 740, 1510, 920))],
          f"{out}/6b_hp_spot_ship.jpg")
    scans_only("5. No template yet: these are not rebuilt at all (scan only)",
               ["47 encounter side quests, 8 saga objectives with their own frame, 855 quest cards."],
               [("Encounter side quest", f"{EP}/09 - The Lost Realm/Encounter/Angmar Orcs/046 - Orc Ambush.jpg"),
                ("Saga objective", f"{EP}/20 - The Lord of the Rings Saga/01 - The Black Riders/Encounter/A Shadow of the Past/078 - Gandalf_s Delay.jpg"),
                ("Quest card", f"{EP}/01 - Core Set/Quest/119 - 1A - Flies and Spiders.jpg")],
               f"{out}/5_no_template.jpg")
    hp_templates(f"{out}/6c_hp_templates.jpg")


def hp_templates(out_path):
    """The hit point circle of each template that has one, on cyan where the template is see-through."""
    T = "out/encounter/templates"
    items = [("enemy", f"{T}/enemy_encounter.png", (380, 1080)), ("ship-enemy", f"{T}/enemy_ship-enemy.png", (380, 1080)),
             ("objective-ally", f"{T}/objective-ally_encounter.png", (342, 1100)),
             ("ship-objective", f"{T}/objective-ally_ship-objective.png", (342, 1100)),
             ("objective-hero", f"{T}/objective-hero_encounter.png", (342, 1100)),
             ("objective-ally-boon", f"{T}/objective-ally-boon_encounter.png", (342, 1100)),
             ("location (quest pts)", f"{T}/location_encounter.png", (252, 1128)),
             ("hero (player)", "out/templates/hero_tactics.png", (340, 1106)),
             ("ally (player)", "out/templates/ally_lore.png", (340, 1106))]
    tiles = []
    for cap, p, (x, y) in items:
        im = Image.open(os.path.join(os.path.dirname(__file__), "..", p)).convert("RGBA")
        bg = Image.new("RGBA", im.size, (0, 255, 255, 255))
        bg.alpha_composite(im)
        tiles.append(labelled(bg.convert("RGB").crop((x - 110, y - 110, x + 110, y + 110)).resize((440, 440), Image.LANCZOS), cap, 28))
    body = column([row(tiles[:5]), row(tiles[5:])])
    head = Image.new("RGB", (body.width, 150), "white")
    d = ImageDraw.Draw(head)
    d.text((10, 8), "6c. Hit point circle in the templates (no digit drawn yet)", fill=(160, 0, 0), font=font(44))
    d.text((14, 64), "enemy / ship-enemy: dark smudge just above the centre = the black spot on built cards.", fill="black", font=font(28))
    d.text((14, 104), "objective-ally, ship-objective, objective-hero, boon: a red scan digit is still in the template.", fill="black", font=font(28))
    column([head, body]).save(out_path, quality=90)
    print(out_path)


if __name__ == "__main__":
    main()
