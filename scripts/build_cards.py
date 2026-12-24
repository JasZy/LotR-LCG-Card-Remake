"""Build every card: scan as art, template on top, title, text and numbers on that.

- art: the aligned scan (the template hides its frame)
- template: out/templates/<layout>_<sphere>.png
- title: the lettering built from the scans (titletype), unique symbol in front; events sideways
- traits, rules text, flavour: Times New Roman, shrunk together until they fit the text box;
  RingsDB markup: <b>, <i>, [icons]; quotes made curly, "-1" set with an en dash
- numbers: the averaged digits from digits.py (one per slot kind and value, the same on every
  card with that value), with the scans' averaged shadow around them
- footer: illustrator, copyright line, set icon and card number (drawn after the bleed)
- bleed: outside CARD_EDGE the card's edge pixels are smeared outwards, blurred along the edge
Usage: build_cards.py OUT DATA [card numbers, comma separated]
Writes out/cards/png/<as in the collection>.png (lossless master) and out/cards/jpg/... .jpg (q95,
4:4:4), both tagged 300 dpi like the scans, and out/cards_sheet.jpg.
"""
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import titletype
from cards import alias, card_of, code_of, geometry, layout_of, prepared, sphere_of

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
# optional: card code prefixes, comma separated ("01" = the core set, "01001" = Aragorn)
ONLY = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
# the built cards: CARDS_OUT (run_all.sh sets it next to the scans), else OUT/cards; the folders and
# file names of the collection, one file per format (the extension tells them apart)
CARDS = Path(os.environ.get("CARDS_OUT") or OUT / "cards")
# (user 2026-12-18: no PNG any more; add "png": {"format": "PNG", "compress_level": 6} for a lossless master)
FORMATS = {"jpg": {"format": "JPEG", "quality": 95, "subsampling": 0}}  # q95, 4:4:4
# The scans are about 2% too wide for their height: matched against the official images on RingsDB
# and Hall of Beorn, the art is scaled 1.6% (player cards) to 2.2% (encounter cards) more across
# than down. save() narrows every card by WIDTH_SCALE (build_encounter.py sets its own); the height
# and the bleed stay. At 575 dpi the 88 mm card is ~1990 px high, the image ~69 x 94.5 mm with bleed
WIDTH_SCALE = 1 / 1.0166
DPI = (575, 575)
SLOTS = json.loads((OUT / "templates" / "slots.json").read_text())
FONT_DIR = OUT / "font"
TITLE_M = json.loads((FONT_DIR / "metrics.json").read_text())

FONTS = "C:/Windows/Fonts/"
FACE = {"r": "times.ttf", "b": "timesbd.ttf", "i": "timesi.ttf", "bi": "timesbi.ttf"}
INK = (24, 22, 20)  # text colour, RGB
CARD_EDGE = (80, 76, 1488, 2044)  # x0 y0 x1 y1: the printed card; outside it is bleed
BLEED_GROWTH = 0.6                 # blur (sigma, px) along the edge per px outside the card
BLEED_SIGMAS = (1.5, 4, 10, 20, 35, 55)
TYPE_PREFIX = False                # True: file names start with the type (hero, ally...) for reviewing
ART_OVERLAP, ART_FADE = 0, 0.7  # the template masks are hand-finished (final_masks.py): used as drawn, only anti-aliased

TITLE_AREA = {"hero": [335, 1243, 1190, 1326], "ally": [335, 1243, 1190, 1326],
              "attachment": [420, 165, 1260, 250], "event": [188, 320, 292, 990]}
VERTICAL_TITLE = {"event"}  # titles set sideways, reading upward (build_encounter adds the treachery)
# long titles are squeezed to the widest the scans print (Galdor of the Havens, In Service of the Steward)
TITLE_MAX_W = {"hero": 760, "ally": 820, "attachment": 745, "event": 640}
# text box: x0, x1, y_top, y_bottom; heroes keep clear of the sphere icon bottom left
# (the scans' lines reach x 1340: Sneak Attack's flavour, Swift Raider)
# (the scans' trait line starts at y 1377 (ally) / 1378 (hero), ours was 13-14 px lower)
# (tops: where the scans' trait line starts, measured 2026-12-23: attachment 11 px, treasure-hobbit 12 px
# and event 44 px higher than before)
TEXT_BOX = {"hero": (205, 1340, 1365, 1878), "ally": (205, 1340, 1364, 1878),
            "event": (228, 1372, 1286, 1880), "attachment": (200, 1340, 1257, 1878),
            "treasure-hobbit": (200, 1300, 1256, 1800)}  # the set icon sits bottom right
# traits at one size whatever the rules text shrinks to (user: every type): the scans print them ~62.5 px on every
# card (attachments, treasures the same, events ~63) (trait line width against ours, 51 cards, 2026-12-23: 61.5 px in our Times), also where the rules text is set smaller
TRAIT_SIZE = {"ally": 61.5, "hero": 61.5, "attachment": 61.5, "treasure-hobbit": 61.5, "event": 62}
# space between the traits and the rules text, x the body size (ally: the scans' body starts 73 px below the traits' top)
TRAIT_AFTER = {"ally": 0.12, "hero": 0.22,  # (hero: the body 78 px below the traits' top, ally 73)
                "attachment": 0.22, "treasure-hobbit": 0.24, "event": -0.06}  # (event: the trait line and the body only 61 px apart)
# no traits: the rules text starts where it would under a trait line (user; the event scans: 1358 against 1304)
TRAIT_RESERVE = {"ally", "hero", "attachment", "treasure", "treasure-hobbit", "event"}
# the trait line at a fixed height (its line top, on the finished card), the rest of the text where it
# was: burdens print their traits right under the BURDEN banner (scans: ink top ~1292; user). Set by
# build_encounter.py and treasures_other.py while they build a burden
TRAIT_TOP = {}
# long titles shrink evenly (height too), on their baseline, instead of only getting narrower: the ally
# scans do (Eagles of the Misty Mountains ~0.8, Knight of the White Tower ~0.9)
TITLE_SHRINK = {"ally"}
# the template made lighter in a box (x0, y0, x1, y1): its dark pixels times gain (lum < dark), soft
# edged: the ally cost shield came out ~13% darker than on the scans (median of 51 cards)
TEMPLATE_GAIN = {"ally": ((235, 100, 455, 395), 1.14, 110)}
alias(TITLE_AREA, TITLE_MAX_W, TEXT_BOX, TITLE_M["layouts"], TRAIT_SIZE, TRAIT_AFTER, TEMPLATE_GAIN)
SCAN_TITLE = set()  # layouts whose title bar is marked as card art: the scan's printed title stays
HERO_ICON = (330, 1785)  # below y 1785, hero lines start at x 330
# body text: the originals set it at about 60 px (cap height 40) with lines 1.07 x the size apart, and only go
# smaller when the text does not fit (measured on the scans: line pitch clusters at 64, 60 and 56 px)
SIZE_MAX, SIZE_MIN = 60, 30
LEAD = 1.07
# flavour: 48 px under a 60 px body, lines one size apart (Sneak Attack, Aragorn)
FLAVOR_SCALE, FLAVOR_LEAD = 0.8, 1.0
# footer, after the layout of the official cards: black band under the frame
FOOTER_TOP = 2004                   # below the frame's bottom line
FOOTER_BASELINE = 2033  # capitals centred in the band 2004..2044 (2044 is the cut)
FOOTER_SIZE = 28                    # Times, px
# official cards (RingsDB images, 2026-12-21): the illustrator starts at x 179; the card number is set
# from a fixed left edge (x ~1270, its right end moves with the digits) with the set icon just left of it
FOOTER_LEFT, FOOTER_RIGHT = 176, 1410
FOOTER_NUMBER_X = 1270  # left edge of the card number; None: the number ends at FOOTER_RIGHT
FOOTER_WHITE = 235
# copyright year: the pack's release year (data/packs.json, RingsDB); a pack whose printed year
# differs goes in YEAR_FIX
PACK_YEAR = {p["code"]: int(p["available"][:4])
             for p in json.loads((DATA / "packs.json").read_text(encoding="utf-8")) if p.get("available")}
# the year the official cards print, where it is not the release year (read off a RingsDB card
# image of every pack, 2026-12-18; mostly the year before the release)
YEAR_FIX = {"Core": 2010, "KD": 2011, "OtD": 2012, "VoI": 2013, "TLR": 2014, "ToS": 2014, "WoE": 2014, "EfMG": 2014, "AtE": 2014, "ToR": 2014, "BoCD": 2014, "TDR": 2014, "TGH": 2015, "FotS": 2015, "TitD": 2015, "TotD": 2015, "DR": 2015, "SoCH": 2015, "CoC": 2015, "M": 2016, "RAH": 2016, "BtS": 2016, "TBS": 2016, "DoCG": 2016, "CoP": 2016, "TWoR": 2017, "TGoF": 2018, "MG": 2018, "TFoW": 2018, "ASitE": 2018, "TCoU": 2019, "CotW": 2019, "UtAM": 2019, "TLoS": 2019, "TFoN": 2019}
NO_HYPHEN = {"HfG", "CatC", "JtR", "HoEM", "TDM", "RtM"}  # these print "Middle Earth Enterprises"
SPACED_FROM = "TLR"  # released from The Lost Realm on: "© 2014", with a space


RELEASED = {p["code"]: p["available"] for p in json.loads((DATA / "packs.json").read_text(encoding="utf-8"))
            if p.get("available")}


def copyright_line(pack_code):
    y = YEAR_FIX.get(pack_code, PACK_YEAR[pack_code])
    c = "\u00a9 " if RELEASED[pack_code] >= RELEASED[SPACED_FROM] else "\u00a9"
    me = "Middle Earth" if pack_code in NO_HYPHEN else "Middle-earth"
    return f"{c}{y} {me} Enterprises {c}{y} FFG"


# ---------- helpers ----------

def save(path, img, narrowed=None, **opts):
    """Write (BGR image, PIL options) via a temporary file and swap it in; retry while a viewer
    briefly holds the file."""
    tmp = path.with_suffix(".tmp" + path.suffix)
    buf = io.BytesIO()
    if narrowed is None:  # (build() makes the finished card's width itself)
        narrowed = img.shape[1] == final_w()
    if WIDTH_SCALE != 1 and not narrowed:
        img = cv2.resize(img, (round(img.shape[1] * WIDTH_SCALE), img.shape[0]), interpolation=cv2.INTER_AREA)
    Image.fromarray(img[..., ::-1]).save(buf, dpi=DPI, **opts)
    for attempt in range(20):
        try:
            tmp.write_bytes(buf.getvalue())
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.5)
    raise OSError(f"could not write {path} (open in another program?)")


def card_path(rel, ext):
    return CARDS / f"{rel}.{ext}"


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def font(style, size, _cache={}):
    key = (style, size)
    if key not in _cache:
        _cache[key] = ImageFont.truetype(FONTS + FACE[style], size)
    return _cache[key]


# icons drawn larger than the text's 0.78 em: spirit's star is whole now (icons.point_symmetric),
# 102 px where the cut-off one was 80
ICON_SCALE = {"spirit": 1.25}


def icon(name, _cache={}):
    if name not in _cache:
        _cache[name] = cv2.imread(str(OUT / "icons" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    return _cache[name]


def typographic(s):
    s = s.replace("&quot;", '"').replace("&amp;", "&")
    s = re.sub(r'(?<=[A-Za-z\u00c0-\u00ff])"(?=[a-z])', "\u2019", s)  # they"ll, troll"s: an apostrophe
    s = re.sub(r'(^|[\s(\[—–-])"', "\\1\u201c", s)
    s = s.replace('"', "\u201d")
    s = re.sub(r"(^|[\s(\[\u201c\u2014\u2013-])'", "\\1\u2018", s)  # an opening single quote
    s = s.replace("'", "\u2019")
    s = re.sub(r"(^|\s)-(\d)", "\\1\u2013\\2", s)
    s = s.replace("...", "\u2026")
    return s


# ---------- rich text: runs of (style, text) and icons, wrapped into lines ----------

def tokens(markup, base_style):
    """Split RingsDB markup into tokens: ("word", style, text, space_after) and ("icon", name)."""
    out, bold, ital = [], base_style in ("b", "bi"), base_style in ("i", "bi")
    for part in re.split(r"(<b>|</b>|<i>|</i>|\[[a-z]+\])", markup):
        if part == "<b>":
            bold = True
        elif part == "</b>":
            bold = base_style in ("b", "bi")
        elif part == "<i>":
            ital = True
        elif part == "</i>":
            ital = base_style in ("i", "bi")
        elif part.startswith("[") and part.endswith("]"):
            out.append(("icon", part[1:-1], False))
        elif part:
            style = ("b" if bold else "") + ("i" if ital else "") or "r"
            for m in re.finditer(r"(\S+)(\s*)", part):
                out.append(("word", style, m.group(1), bool(m.group(2))))
            if part[:1].isspace() and out and len(out) > 1:
                pass
            if part[:1].isspace() and len(out) >= 1:
                # a space before this text belongs to the previous token
                for k in range(len(out) - 1, -1, -1):
                    if out[k] is not None:
                        break
    # spaces before a token: mark the previous token as followed by a space
    fixed = []
    for t in out:
        fixed.append(t)
    return fixed


def token_space_fix(markup, toks):
    """Icons and tag boundaries: decide spaces from the markup itself (text around the tags)."""
    plain = re.sub(r"<[^>]+>", "", markup)
    plain = re.sub(r"\[[a-z]+\]", "\u0001", plain)
    i, out = 0, []
    for t in toks:
        if t[0] == "word":
            j = plain.find(t[2], i)
            i = j + len(t[2])
        else:
            j = plain.find("\u0001", i)
            i = j + 1
        space = i < len(plain) and plain[i].isspace()
        out.append((t[0], t[1], t[2] if t[0] == "word" else None, space))
    return out


def measure(tok, size):
    kind, a, text, _ = tok
    if kind == "icon":
        ic = icon(a)
        h = size * 0.78 * ICON_SCALE.get(a, 1)
        return ic.shape[1] * h / ic.shape[0]
    return font(a, size).getlength(text)


def wrap(toks, size, left_at, right, y0, leading):
    """Greedy wrap. left_at(y) gives the left edge for a line whose top is y."""
    lines, cur, x, y = [], [], None, y0
    space = font("r", size).getlength(" ")
    left = left_at(y)
    x = left
    # tokens with no space between them stay on one line together (an opening quote and the bold
    # word after it, a word and its icon)
    units, u = [], []
    for i, t in enumerate(toks):
        u.append(t)
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        number_icon = t[0] == "word" and re.fullmatch(r"[+\-–−]?(\d+|X)", t[2]) and nxt is not None and nxt[0] == "icon"
        if t[3] and not number_icon:  # "+3 [attack]": the number keeps its icon
            units.append(u)
            u = []
    if u:
        units.append(u)
    for unit in units:
        ws = [measure(t, size) for t in unit]
        w = sum(ws)
        if cur and x + w > (right(y) if callable(right) else right):  # side quests: right edge by line
            lines.append((y, cur))
            y += leading
            left = left_at(y)
            cur, x = [], left
        for t, wt in zip(unit, ws):
            cur.append((x, t, wt))
            x += wt + (space if t[3] else 0)
    if cur:
        lines.append((y, cur))
        y += leading
    return lines, y


def ink_rows(f, ch):
    """Top and bottom of a glyph's ink, relative to the baseline (rendered, so exact)."""
    asc = f.getmetrics()[0]
    im = Image.new("L", (int(f.size * 2), int(f.size * 2)))
    ImageDraw.Draw(im).text((f.size // 4, asc), ch, font=f, fill=255, anchor="ls")
    a = np.asarray(im, np.float32) / 255
    rows = a.max(1)
    ys = np.nonzero(rows > 0.5)[0]
    return ys[0] - asc, ys[-1] + 1 - asc, a.sum(0).max()  # last: ink thickness (column sum)


def dash_bar(f, ch, _cache={}):
    """A dash bar as thick as the font's hyphen, at the dash's own height."""
    key = (f.path, f.size, ch)
    if key not in _cache:
        _, _, th = ink_rows(f, "-")
        d0, d1, _ = ink_rows(f, ch)
        _cache[key] = (th * 0.85, (d0 + d1) / 2)
    return _cache[key]


def draw_tokens(mask, lines, size):
    """Draw wrapped lines into the L-mode mask (white = ink)."""
    d = ImageDraw.Draw(mask)
    ascent = font("r", size).getmetrics()[0]
    for y, items in lines:
        base = y + ascent
        for x, t, w in items:
            if t[0] == "word":
                f = font(t[1], size)
                d.text((x, base), t[2], font=f, fill=255, anchor="ls")
                for i, ch in enumerate(t[2]):  # Times' dashes are hairlines (italic: ~1 px): redraw them as bars
                    if ch in "\u2013\u2014":
                        th, mid = dash_bar(f, ch)
                        x0 = x + f.getlength(t[2][:i]) + size * 0.02
                        x1 = x + f.getlength(t[2][:i + 1]) - size * 0.02
                        d.rectangle((x0, base + mid - th / 2, x1, base + mid + th / 2), fill=255)
            else:
                ic = icon(t[1])
                h0 = size * 0.78
                h = int(round(h0 * ICON_SCALE.get(t[1], 1)))
                wpx = max(1, int(round(ic.shape[1] * h / ic.shape[0])))
                im = Image.fromarray(cv2.resize(ic, (wpx, h), interpolation=cv2.INTER_AREA))
                top = base - h0 * 0.88 - (h - h0) / 2  # a larger icon grows evenly up and down
                mask.paste(Image.new("L", im.size, 255), (int(round(x)), int(round(top))), im)


RIGHT_AT = {}  # layout: right(y) -> the right edge for a line starting at y


def layout_text(card, layout, size):
    """Lay out traits, rules text and flavour at one size; returns (blocks, bottom)."""
    x0, x1, top, bottom = TEXT_BOX[layout]
    R = RIGHT_AT.get(layout) or x1  # a right edge by line (something hangs into the box), else the box's

    def left_at(y):
        if layout == "hero" and y + size > HERO_ICON[1]:
            return HERO_ICON[0]
        return x0

    blocks, y = [], top
    lead = size * LEAD
    traits = (card.get("traits") or "").strip()
    if not traits and layout in TRAIT_RESERVE:  # an empty trait line
        y += TRAIT_SIZE.get(layout, size) * LEAD + size * TRAIT_AFTER.get(layout, 0.25)
    if traits:
        tsize = TRAIT_SIZE.get(layout, size)
        toks = token_space_fix(typographic(traits), tokens(typographic(traits), "bi"))
        lines, _ = wrap(toks, tsize, left_at, R, y, tsize * LEAD)
        # centre every trait line
        centred = []
        for ly, items in lines:
            width = items[-1][0] + items[-1][2] - items[0][0]
            shift = (x0 + x1) / 2 - width / 2 - items[0][0]
            centred.append((ly, [(x + shift, t, w) for x, t, w in items]))
        if layout in TRAIT_TOP:  # pinned: moved up (or down) to its place; the text below is not
            dy = TRAIT_TOP[layout] - y
            centred = [(ly + dy, items) for ly, items in centred]
        blocks.append((centred, tsize))
        y += tsize * LEAD * len(lines) + size * TRAIT_AFTER.get(layout, 0.25)
    text = card.get("text") or ""
    for pi, para in enumerate(p for p in text.split("\n") if p.strip()):
        if pi:
            y += size * 0.35
        toks = token_space_fix(typographic(para), tokens(typographic(para), "r"))
        lines, y = wrap(toks, size, left_at, R, y, lead)
        blocks.append((lines, size))
    flavor = card.get("flavor") or ""
    if flavor.strip():
        fsize = int(round(size * FLAVOR_SCALE))
        flead = fsize * FLAVOR_LEAD
        y += size * 0.5
        cite, quote = split_source(flavor)
        for para in [p for p in quote.split("\n") if p.strip()]:
            toks = token_space_fix(typographic(para), tokens(typographic(para), "i"))
            lines, y = wrap(toks, fsize, left_at, R, y, flead)
            blocks.append((lines, fsize))
        if cite:
            c = "\u2014" + typographic(cite)
            toks = token_space_fix(c, tokens(c, "i"))
            lines, _ = wrap(toks, fsize, left_at, x1 - 40, y, flead)
            # attribution: set to the right
            right = []
            for ly, items in lines:
                width = items[-1][0] + items[-1][2] - items[0][0]
                shift = (x1 - 40) - width - items[0][0]
                right.append((ly, [(x + shift, t, w) for x, t, w in items]))
            blocks.append((right, fsize))
            y += flead * len(lines)
    if card.get("victory"):
        # "Victory 3.": bold, set to the right under the rest (the saga boons print it so)
        y += size * 0.2
        v = f"Victory {card['victory']}."
        lines, _ = wrap(token_space_fix(v, tokens(v, "b")), size, left_at, x1, y, lead)
        right = []
        for ly, items in lines:
            width = items[-1][0] + items[-1][2] - items[0][0]
            shift = x1 - width - items[0][0]
            right.append((ly, [(x + shift, t, w) for x, t, w in items]))
        blocks.append((right, size))
        y += lead * len(lines)
    return blocks, y


# ---------- numbers from the card's own scan ----------

DIGITS = OUT / "digits"
DIGIT_AT = json.loads((DIGITS / "digits.json").read_text())
STAT_ROWS = ("willpower", "attack", "defense")
# the scans' shadow around white cost digits is darker than the averaged one (user: allies, events)
# kind: (gain on the averaged shadow, strength of the extra fading shadow, its spread in px)
SHADE_REACH = 8  # px around a digit where its averaged shadow is kept
SHADE_GAIN = {"cost_ally": (1.9, 0.7, 11), "cost_event": (1.6, 0.35, 11), "cost_attachment": (1.5, 0.6, 11)}
SHADE_DROP = {"cost_event": (21, 1.3, 5), "hp": (8, 0.9, 3)}  # kind: (length in px, darkness, softness): cast down-right
# values whose ink does not sit on the digits' baseline: lifted by px (the dash is printed at mid-height:
# its centre at y 235.5 on Ranger of the North's scan, the digits' baseline at 281)
VALUE_LIFT = {("cost_ally", "-"): 42}
OUTLINE = {"hp": (4, 0.92, 10, 0.6)}  # kind: (outline px, its darkness, glow blur, glow darkness): the scans' black edge and shade


def shift_img(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]))


# one digit set for every card type (user): the red hit points and the black stats are the same print on
# heroes, allies, enemies and objectives, so the player slots use the encounter averages (more scans, 0-9)
SHARED_DIGITS = {"hp": "ehp", "stat": "estat"}
SHARED_GAP = 9  # px between the digits of a two-digit value (the encounter hit points' gap)


def digit_paths(kind, value):
    """The averaged digit image(s) for this value: [(png, shade png)], one per printed digit."""
    if kind in SHARED_DIGITS:
        if value is None or not str(value).isdigit():
            return None
        d = OUT / "encounter" / "digits"
        return [(d / f"{SHARED_DIGITS[kind]}_{c}.png", d / f"{SHARED_DIGITS[kind]}_{c}_shade.png") for c in str(value)]
    return [(DIGITS / f"{kind}_{value}.png", DIGITS / f"{kind}_{value}_shade.png")]


# crisp black prints (location threat): a stricter cleanup, the averaging left grey blots and specks (user)
CRISP_DIGITS = {"lthr"}


def clean_digit(a, crisp=False):
    """An averaged digit's alpha without the averaging's smudge: grey fuzz stuck to the outside and
    half ink inside the loops. Keeps the solid ink, its ~2 px anti-aliased edge, and nothing else.
    crisp: only clearly dark ink counts, specks under a stroke's width go, and the edge is short."""
    if crisp:
        a = np.clip((a - 0.4) / 0.3, 0, 1)
    k = 5 if crisp else 3
    core = cv2.morphologyEx((a >= 0.5).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        core = np.isin(lab, [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.03 * big]).astype(np.uint8)
    near = cv2.GaussianBlur(cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(np.float32), (0, 0), 0.8)
    return clear_holes(a * np.clip(near * 1.5, 0, 1))


def read_digit(kind, value):
    """(colour, alpha 0-255, shade or None) of the value, two-digit values set side by side on one baseline."""
    parts = []
    for p, sh in digit_paths(kind, value):
        m = read(p).astype(np.float32)
        shade = cv2.imread(str(sh), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255 if sh.exists() else np.zeros(m.shape[:2], np.float32)
        parts.append((m, shade))
    if len(parts) == 1:
        m, shade = parts[0]
        return m, (shade if digit_paths(kind, value)[0][1].exists() else None)
    h = max(m.shape[0] for m, _ in parts)
    boxes = [np.nonzero(m[..., 3].max(0) > 128)[0] for m, _ in parts]
    w = sum(b.max() - b.min() + 1 for b in boxes) + SHARED_GAP * (len(parts) - 1) + 80
    out, sh_out, x = np.zeros((h, w, 4), np.float32), np.zeros((h, w), np.float32), 40
    for (m, shade), b in zip(parts, boxes):
        x0 = x - b.min()
        lo, hi = max(x0, 0), min(x0 + m.shape[1], w)
        out[:m.shape[0], lo:hi] = np.maximum(out[:m.shape[0], lo:hi], m[:, lo - x0:hi - x0])
        sh_out[:m.shape[0], lo:hi] = np.maximum(sh_out[:m.shape[0], lo:hi], shade[:, lo - x0:hi - x0])
        x += b.max() - b.min() + 1 + SHARED_GAP
    return out, sh_out


def master(kind, value, _cache={}):
    """The averaged digit for this slot kind and value: colour (BGR float) and alpha."""
    key = (kind, value)
    if key not in _cache:
        m, shade = read_digit(kind, value)
        if shade is not None:  # the digit's own shadow only: the averaging also catches the pattern behind it
            near = cv2.dilate((m[..., 3] > 64).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SHADE_REACH + 1,) * 2))
            shade = shade * cv2.GaussianBlur(near.astype(np.float32), (0, 0), SHADE_REACH / 3)
        _cache[key] = (m[..., :3], clean_digit(m[..., 3] / 255), shade)
    return _cache[key]


def clear_holes(a):
    """The inside of a digit's loops (0, 6, 8, 9...) fully see-through: averaging the scans left half
    ink there (a dark blotch inside the stat 0). Only the edge's anti-aliasing (~1.5 px) stays."""
    ink = (a > 0.5).astype(np.uint8)
    n, lab = cv2.connectedComponents(1 - ink, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    holes = np.isin(lab, [k for k in range(1, n) if k not in border]) & (ink == 0)
    if not holes.any():
        return a
    dist = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 3)
    keep = np.clip(2.0 - dist, 0, 1)  # 1 next to the ink, 0 from 2 px in
    out = a.copy()
    out[holes] = a[holes] * keep[holes]
    return out


def place(img, m_col, m_a, shade, at):
    """Put a master digit with its ink centred across at[0] and its bottom on the baseline at[1],
    with the scans' averaged shadow around it."""
    h, w = m_a.shape
    ys, xs = np.nonzero(m_a > 0.5)
    x0 = int(round(at[0] - (xs.min() + xs.max()) / 2))
    y0 = int(round(at[1] - ys.max()))
    t = img[y0:y0 + h, x0:x0 + w]
    a = m_a[..., None]
    if shade is not None:
        t = t * (1 - shade[..., None])
    img[y0:y0 + h, x0:x0 + w] = t * (1 - a) + m_col * a


def slot_box(kind, at, _cache={}):
    """The box all of this kind's averaged digits can cover when placed at `at`, padded."""
    if kind not in _cache:
        x0 = y0 = 10 ** 6
        x1 = y1 = -10 ** 6
        src = (OUT / "encounter" / "digits", SHARED_DIGITS[kind]) if kind in SHARED_DIGITS else (DIGITS, kind)
        for f in src[0].glob(f"{src[1]}_*.png"):
            if f.stem.endswith("_shade") or not f.stem.split("_")[-1].isdigit() and kind in SHARED_DIGITS:
                continue
            ys, xs = np.nonzero(read(f)[..., 3] > 128)
            cx = (xs.min() + xs.max()) / 2
            x0, x1 = min(x0, xs.min() - cx), max(x1, xs.max() - cx)
            y0, y1 = min(y0, ys.min() - ys.max()), max(y1, 0)
        _cache[kind] = (x0, y0, x1, y1)
    x0, y0, x1, y1 = _cache[kind]
    pad = 10
    return (int(at[0] + x0 - pad), int(at[1] + y0 - pad), int(at[0] + x1 + pad), int(at[1] + y1 + pad))


def from_scan(img, scan, kind, at):
    """No averaged digit for this value (X, -, or none on the card): take what the scan prints there,
    with a soft edge."""
    x0, y0, x1, y1 = slot_box(kind, at)
    a = np.zeros((y1 - y0, x1 - x0), np.float32)
    a[6:-6, 6:-6] = 1
    a = cv2.GaussianBlur(a, (0, 0), 3)[..., None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + scan[y0:y1, x0:x1].astype(np.float32) * a


def has_master(kind, value):
    ps = None if value is None else digit_paths(kind, value)
    return bool(ps) and all(p.exists() for p, _ in ps)


def numbers(img, card, layout, scan):
    vals = {"cost": card.get("cost"), "threat": card.get("threat"), "hit_points": card.get("health"),
            "willpower": card.get("willpower"), "attack": card.get("attack"), "defense": card.get("defense")}
    for slot in SLOTS[layout]["number_ovals_cx_cy_rx_ry"]:
        kind = {"cost": f"cost_{geometry(layout)}", "hit_points": "hp"}.get(slot, slot)
        at = DIGIT_AT[f"{geometry(layout)}.{slot}"]
        if not has_master(kind, vals[slot]):
            from_scan(img, scan, kind, at)
            print(f"  {slot} {vals[slot]!r}: taken from the scan")
            continue
        col, a, shade = master(kind, vals[slot])
        if (kind, vals[slot]) in VALUE_LIFT:
            at = (at[0], at[1] - VALUE_LIFT[(kind, vals[slot])])
        if kind in OUTLINE:  # a thin black outline and a dark glow drawn from the digit's own shape
            r, dark, sigma, glow = OUTLINE[kind]
            af = a.astype(np.float32)
            ring = cv2.GaussianBlur(cv2.dilate(af, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))), (0, 0), 1)
            halo = cv2.GaussianBlur(af, (0, 0), sigma)
            halo = halo / (halo.max() + 1e-6) * glow
            own = shade if shade is not None else 0
            shade = np.clip(np.maximum.reduce([np.broadcast_to(own, af.shape).astype(np.float32), ring * dark, halo]), 0, 0.95)
        if shade is not None and kind in SHADE_GAIN:
            # the scans' shadow, darker, and a soft glow of shadow fading away from the digit
            gain, glow, sigma = SHADE_GAIN[kind]
            fade = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma)
            fade = fade / (fade.max() + 1e-6) * glow
            shade = np.clip(np.maximum(shade * gain, fade), 0, 0.95)
        if shade is not None and kind in SHADE_DROP:
            # a shadow cast down and to the right, fading as it goes
            length, depth, soft = SHADE_DROP[kind]
            drop = np.zeros_like(a, np.float32)
            for k in range(1, length + 1):
                drop = np.maximum(drop, (1 - k / (length + 1)) * shift_img(a.astype(np.float32), k, k * 1.2))
            shade = np.clip(np.maximum(shade, depth * cv2.GaussianBlur(drop, (0, 0), soft)), 0, 0.95)
        place(img, col, a, shade, at)
    if layout in ("hero", "ally"):
        for stat in STAT_ROWS:
            at = DIGIT_AT[f"stat.{stat}"]
            if not has_master("stat", vals[stat]):
                from_scan(img, scan, "stat", at)
                print(f"  {stat} {vals[stat]!r}: taken from the scan")
                continue
            col, a, _ = master("stat", vals[stat])
            place(img, col, a, None, at)


# ---------- one resampling per layer (the art, the template, the digits; the text none) ----------

def master_matrix(layout):
    """The layout -> master transform (layout_align.json) as a 3x3 matrix; identity if none."""
    to_master(None, layout)
    t = to_master.__defaults__[0]["t"].get(layout)
    if not t:
        return np.eye(3)
    M = t.get("M") or [[t.get("sx", t["s"]), 0, t["dx"]], [0, t.get("sy", t["s"]), t["dy"]]]
    return np.vstack([np.array(M, float), [0, 0, 1]])


LAYOUT_W = 1568  # the layouts' (templates', aligned scans') width


def final_w(w=LAYOUT_W):
    """The finished card's width: the layout's, narrowed by WIDTH_SCALE."""
    return round(w * WIDTH_SCALE)


def final_matrix(layout):
    """Layout coordinates -> the finished card: the master transform, then the width correction
    (as cv2.resize maps pixel centres), so everything is resampled at most once."""
    r = final_w() / LAYOUT_W
    S = np.array([[r, 0, 0.5 * r - 0.5], [0, 1, 0], [0, 0, 1]])
    return S @ master_matrix(layout)


def final_x(img_w, x):
    """An x of the layout's coordinates on an image of width img_w: the finished card's (narrowed)
    or the layout's own (other scripts' cards, narrowed on saving)."""
    if img_w == final_w() and img_w != LAYOUT_W:
        r = img_w / LAYOUT_W
        return (x + 0.5) * r - 0.5
    return x


REFINE_X = ((60, 200, 1300, 1950), (1350, 1500, 1300, 1950))  # refine_align.py LEFT, RIGHT
REFINE_Y = ((60, 250, 60, 300), (300, 1300, 1880, 2010))      # refine_align.py TOP, BOTTOM


def _alignment(base, _cache={}):
    """card file stem -> (original scan, 3x3 original -> aligned) from <base>/alignment.csv (align.py)."""
    if base not in _cache:
        import csv
        import math
        from cards import ENCOUNTER_LAYOUTS, LAYOUTS, cards, file_stem
        src = {file_stem(e): Path(p) for p, e, *_ in cards(tuple(LAYOUTS) + tuple(ENCOUNTER_LAYOUTS))}
        out = {}
        f = base / "alignment.csv"
        if f.exists():
            # card, layout, sphere, matches, inliers, dx, dy, scale, rotation (a header row or not)
            for r in csv.reader(open(f, encoding="utf-8")):
                if len(r) < 9 or r[0] not in src:
                    continue
                s, th = float(r[7]), math.radians(float(r[8]))
                A = np.array([[s * math.cos(th), -s * math.sin(th), float(r[5])],
                              [s * math.sin(th), s * math.cos(th), float(r[6])], [0, 0, 1]])
                out[r[0]] = (src[r[0]], A)  # the last row of a card counts (re-aligned)
        # refine_align.py stretched some aligned scans once more, linearly per axis: the aligned
        # scan at p is the unrefined one at R p, so original -> aligned is R^-1 A
        f = base / "refine.csv"
        if f.exists():
            (l0, l1, *_), (r0, r1, *_) = REFINE_X
            (_, _, t0, t1), (_, _, b0, b1) = REFINE_Y
            xc0, xc1, yc0, yc1 = (l0 + l1) / 2, (r0 + r1) / 2, (t0 + t1) / 2, (b0 + b1) / 2
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r["card"] not in out or not (int(r["fixed_x"]) or int(r["fixed_y"])):
                    continue
                R = np.eye(3)
                if int(r["fixed_x"]):
                    lx, rx = float(r["left_dx"]), float(r["right_dx"])
                    k = (rx - lx) / (xc1 - xc0)
                    R[0] = [1 + k, 0, lx - k * xc0]
                if int(r["fixed_y"]):
                    ty, by = float(r["top_dy"]), float(r["bottom_dy"])
                    k = (by - ty) / (yc1 - yc0)
                    R[1] = [0, 1 + k, ty - k * yc0]
                out[r["card"]] = (out[r["card"]][0], np.linalg.inv(R) @ out[r["card"]][1])
        _cache[base] = out
    return _cache[base]


def art_in_master(scan_path, layout, aligned):
    """The card's art on the master's frame position in ONE resampling of the original scan (its
    alignment and the layout's master transform combined). Falls back to the aligned scan moved
    onto the master (two resamplings) where the original or its alignment is not known, or where
    the alignment no longer reproduces the aligned scan (refined, replaced by hand)."""
    T = final_matrix(layout)
    base = Path(scan_path).parents[2]
    hit = _alignment(base).get(Path(scan_path).stem)
    H, W = aligned.shape[:2]
    Wf = final_w(W)
    if hit and hit[0].exists():
        orig = read(hit[0])[..., :3]
        A = hit[1]
        check = cv2.warpAffine(orig, A[:2].astype(np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if np.abs(check.astype(np.int16) - aligned.astype(np.int16)).mean() < 4:
            return cv2.warpAffine(orig, (T @ A)[:2].astype(np.float32), (Wf, H), flags=cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        print(f"  {Path(scan_path).stem}: alignment no longer matches the aligned scan, art from the aligned scan")
    if np.allclose(T, np.eye(3)):
        return aligned.astype(np.float32)
    return cv2.warpAffine(aligned.astype(np.float32), T[:2].astype(np.float32), (Wf, H), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REPLICATE)


STAT_SLOT = (48, 128, 14)  # half width, height above the baseline, depth below it: a stat digit's area
STAT_OVAL = (68, 36)       # the lightened oval: half height, half width (px)
STAT_OVAL_UP = 50          # its centre above the digits' baseline (the digits are ~112 px tall)
STAT_OVAL_FULL = 0.35      # fully cleaned out to this part of the radius, then fading to the edge
STAT_LIGHTER = 1.03        # the oval a little lighter than the scans' parchment level (the fade takes some back)


STAT_CLEAN = {}  # layout -> () -> (slots, levels): stat areas cleaned on other layouts' templates


def stat_levels(layout):
    """Per stat row, how light the scans' parchment is behind the digit (luminance, 75th percentile of a
    60 x 105 box over the aligned scans of the layout; median). Cached in out/templates/_stat_clean."""
    f = OUT / "templates" / "_stat_clean" / f"levels_{layout}.json"
    if f.exists():
        return json.loads(f.read_text())
    lum = lambda c: c.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])
    files = sorted((OUT / "aligned" / layout).glob("*.png"))[:200]
    levels = {}
    for stat in STAT_ROWS:
        cx, base = (int(round(v)) for v in DIGIT_AT[f"stat.{stat}"])
        vals = [np.percentile(lum(read(p)[base - 100:base + 5, cx - 30:cx + 30, :3]), 75) for p in files]
        levels[stat] = float(np.median(vals))
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(levels))
    return levels


def stat_holes_clean(path, bgr, slots=None, levels=None):
    """The template's stat number areas scrambled and lightened (user, 2026-12-23): the cleaned
    slots keep blotches of the scans' digits, seen through the 0 and round every digit. Each pixel
    column of an area is shuffled up and down (the parchment's vertical grain stays, no shape does),
    then pixels darker than the parchment round the area are lifted to it; soft edged.
    Cached in out/templates/_stat_clean (the template itself is left as it is)."""
    # slots: [(stat, centre x, baseline)] and levels {stat: luminance} for other layouts (encounter
    # objective-allies, build_encounter.py); the player hero and ally rows by default
    cache = OUT / "templates" / "_stat_clean" / f"{Path(path).stem}_{int(os.path.getmtime(path))}_oval3.png"
    if cache.exists():
        return read(cache).astype(np.float32)
    out = bgr.clip(0, 255).astype(np.float32)
    rng = np.random.default_rng(7)
    hw, up, down = STAT_SLOT
    lum = lambda c: c @ np.float32([0.114, 0.587, 0.299])
    if slots is None:
        slots = [(stat, *(int(round(v)) for v in DIGIT_AT[f"stat.{stat}"])) for stat in STAT_ROWS]
    if levels is None:
        levels = stat_levels(Path(path).stem.split("_")[0])
    for stat, cx, base in slots:
        x0, x1, y0, y1 = cx - hw, cx + hw, base - up, base + down
        m = 16  # the parchment round the area, to match
        ring = out[y0 - m:y1 + m, x0 - m:x1 + m].copy()
        inner = np.zeros(ring.shape[:2], bool)
        inner[m:-m, m:-m] = True
        level = np.percentile(lum(ring[~inner]), 50)
        area = out[y0:y1, x0:x1].copy()
        for x in range(area.shape[1]):
            area[:, x] = area[rng.permutation(area.shape[0]), x]
        area = cv2.GaussianBlur(area, (0, 0), sigmaX=0.6, sigmaY=1.5)
        L = lum(area)
        lift = np.clip(level - 6 - L, 0, None)[..., None]  # only the darker pixels, up to the parchment
        area = area + lift * (area / np.maximum(L[..., None], 1))
        # then as light as the scans' parchment behind this row's digit (user: too dark, the top one most)
        target = levels[stat]
        now = np.percentile(lum(area[STAT_SLOT[1] - 100:STAT_SLOT[1] + 5, hw - 30:hw + 30]), 75)
        area = area * max(1.0, STAT_LIGHTER * target / max(now, 1))
        # an oval round the digit, full in its middle and fading out gradually (user: the rectangle was too big)
        ry_, rx_ = STAT_OVAL
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        r = np.hypot((xx - cx) / rx_, (yy - (base - STAT_OVAL_UP)) / ry_)
        t = np.clip((1 - r) / (1 - STAT_OVAL_FULL), 0, 1)  # 1 inside STAT_OVAL_FULL of the radius, 0 at the edge
        w = (t * t * (3 - 2 * t))[..., None]  # smoothstep
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - w) + area * w
    cache.parent.mkdir(exist_ok=True)
    for old in cache.parent.glob(f"{Path(path).stem}_*.png"):  # older versions of this template's copy
        if re.fullmatch(rf"{re.escape(Path(path).stem)}_\d+_\w+", old.stem):
            old.unlink()
    cv2.imwrite(str(cache), out.clip(0, 255).astype(np.uint8))
    return out


def template_in_master(path, layout, _cache={}):
    """The template (BGR, alpha 0..1) moved onto the master once (cached per file and its date)."""
    key = (str(path), os.path.getmtime(path), layout)
    if key not in _cache:
        t = read(path).astype(np.float32)
        if layout in ("hero", "ally") and Path(path).parent == OUT / "templates":
            t[..., :3] = stat_holes_clean(path, t[..., :3])
        elif layout in STAT_CLEAN:  # other layouts' stat digits (build_encounter: objective-allies)
            t[..., :3] = stat_holes_clean(path, t[..., :3], *STAT_CLEAN[layout]())
        if layout in TEMPLATE_GAIN and Path(path).parent == OUT / "templates":
            (gx0, gy0, gx1, gy1), gain, dark = TEMPLATE_GAIN[layout]
            lum = t[..., :3] @ np.float32([0.114, 0.587, 0.299])
            w = np.zeros(lum.shape, np.float32)
            w[gy0:gy1, gx0:gx1] = lum[gy0:gy1, gx0:gx1] < dark
            w = cv2.GaussianBlur(w, (0, 0), 4)
            t[..., :3] = (t[..., :3] * (1 + (gain - 1) * w[..., None])).clip(0, 255)
        F = final_matrix(layout)
        t = cv2.warpAffine(t, F[:2].astype(np.float32), (final_w(t.shape[1]), t.shape[0]), flags=cv2.INTER_LANCZOS4,
                           borderMode=cv2.BORDER_REPLICATE)
        if len(_cache) > 8:
            _cache.clear()
        _cache[key] = (t[..., :3].clip(0, 255), (t[..., 3] / 255).clip(0, 1))
    return _cache[key]


def layer_in_master(draw, shape, layout):
    """What draw(img) paints, as a layer moved onto the finished card once (capture_layer)."""
    return capture_layer(draw, shape, final_matrix(layout), (final_w(shape[1]), shape[0]))


# ---------- one resampling for the cards other scripts compose (contracts, side quests, ...) ----------

def narrowing(shape, axis=1):
    """The width correction of a card composed at shape (H, W, ...) as one matrix, and the size it
    comes out at: along x (axis 1), or along y (axis 0) for a card composed on its side, whose y is
    the finished card's x. (As cv2.resize maps pixel centres.)"""
    H, W = shape[:2]
    if axis == 1:
        n = round(W * WIDTH_SCALE)
        r = n / W
        return np.array([[r, 0, 0.5 * r - 0.5], [0, 1, 0], [0, 0, 1]]), (n, H)
    n = round(H * WIDTH_SCALE)
    r = n / H
    return np.array([[1, 0, 0], [0, r, 0.5 * r - 0.5], [0, 0, 1]]), (W, n)


def mapped(F, x, y):
    """A point through the 3x3 transform F."""
    return F[0, 0] * x + F[0, 1] * y + F[0, 2], F[1, 0] * x + F[1, 1] * y + F[1, 2]


def mapped_box(F, x0, x1, top, bottom):
    """A text box (x0, x1, top, bottom) through F (no turn: its sides stay level)."""
    xm, ym = (x0 + x1) / 2, (top + bottom) / 2
    return mapped(F, x0, ym)[0], mapped(F, x1, ym)[0], mapped(F, xm, top)[1], mapped(F, xm, bottom)[1]


def warp_once(img, F, size, flags=cv2.INTER_LANCZOS4):
    """img (float32) through F into size (w, h)."""
    return cv2.warpAffine(np.asarray(img, np.float32), F[:2].astype(np.float32), size, flags=flags,
                          borderMode=cv2.BORDER_REPLICATE)


def capture_layer(draw, shape, F, size):
    """What draw(img) paints (over, or darkening) on an image of shape, as a layer through F once:
    drawn on black and on white, which gives its colour (premultiplied) and alpha exactly."""
    import contextlib
    black, white = np.zeros(shape, np.float32), np.full(shape, 255, np.float32)
    draw(black)
    with contextlib.redirect_stdout(io.StringIO()):
        draw(white)
    a = (1 - (white - black).mean(2) / 255).clip(0, 1)
    M = F[:2].astype(np.float32)
    black = cv2.warpAffine(black, M, size, flags=cv2.INTER_CUBIC)
    a = cv2.warpAffine(a, M, size, flags=cv2.INTER_CUBIC).clip(0, 1)
    return black.clip(0, None), a


def put_title(mask, title, base, cx, by, F):
    """A typeset title (float 0..1) into the float mask on the finished card: its middle and baseline
    at the point (cx, by) of the composing frame, taken through F; the letters keep their shape."""
    fx, fy = mapped(F, cx, by)
    h, w = title.shape
    left, top = int(round(fx - w / 2)), int(round(fy - base))
    H, W = mask.shape
    sx0, sy0, sx1, sy1 = max(0, -left), max(0, -top), min(w, W - left), min(h, H - top)
    if sx1 > sx0 and sy1 > sy0:
        o = mask[top + sy0:top + sy1, left + sx0:left + sx1]
        np.maximum(o, title[sy0:sy1, sx0:sx1], out=o)


def recovered_alignment(orig, aligned, store, key, stamp):
    """original -> aligned (3x3) of a scan another script aligned without keeping the matrix: the
    aligned scan is a pure warp of the original, so feature matching and ECC find it again exactly.
    Kept in store (json) under key, until the aligned file changes (stamp: its mtime)."""
    data = json.loads(store.read_text()) if store.exists() else {}
    if key in data and data[key]["stamp"] == stamp:
        return np.array(data[key]["A"])
    sift = cv2.SIFT_create(nfeatures=8000)
    clahe = cv2.createCLAHE(2.0, (8, 8))

    def grey(im):
        return cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)

    def feat(g):
        return sift.detectAndCompute(clahe.apply(cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)), None)

    go, ga = grey(orig), grey(aligned)
    k1, d1 = feat(go)
    k2, d2 = feat(ga)
    good = [a for a, b in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2) if a.distance < .75 * b.distance]
    src = np.float32([k1[m.queryIdx].pt for m in good]) * 2
    dst = np.float32([k2[m.trainIdx].pt for m in good]) * 2
    A, _ = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=20000, confidence=.999)
    A = np.vstack([A, [0, 0, 1]])
    W = np.linalg.inv(A)[:2].astype(np.float32)  # ECC: the aligned scan's pixel -> the original's
    try:
        _, W = cv2.findTransformECC(ga.astype(np.float32), go.astype(np.float32), W, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7), None, 5)
        A = np.linalg.inv(np.vstack([W, [0, 0, 1]]))
    except cv2.error:
        pass
    data[key] = {"stamp": stamp, "A": A.tolist()}
    store.write_text(json.dumps(data, indent=1))
    return A


def art_once(orig, aligned, A, F, size, name=""):
    """The art through F in one resampling of the original scan (A: original -> aligned); the
    aligned scan through F (two resamplings in all) where A no longer reproduces it."""
    H, W = aligned.shape[:2]
    check = cv2.warpAffine(orig, A[:2].astype(np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if np.abs(check.astype(np.int16) - aligned.astype(np.int16)).mean() < 4:
        return warp_once(orig, F @ A, size)
    print(f"  {name}: alignment not recovered, art from the aligned scan")
    return warp_once(aligned, F, size)


GAP = 10  # px above the text box frame where a printing gap (paper between art and frame) is closed


def close_gap(art, a, layout):
    """Some prints leave a sliver of paper between the art and the text box's frame: where the art
    meets the frame there, pixels clearly lighter than the art just above them take that art,
    smeared down like bleed. Darker art detail stays; cards without a gap do not change."""
    (x0, x1, top, _), _ = final_text_box(layout)
    H, W = a.shape
    # (TEXT_BOX's top is the text's: the frame's top edge is above it) the last art row above the
    # text in each column; the frame starts below it
    y0, y1 = max(int(top) - 300, GAP + 6), min(int(top), H)
    xs = np.arange(max(int(x0), 0), min(int(x1), W))
    if y1 <= y0 or not len(xs):
        return art
    band = a[y0:y1, xs] < 0.5
    has = band.any(0)
    yb = y0 + (y1 - y0) - band[::-1].argmax(0)  # the frame's first row in each column
    ys = yb - GAP
    ok = has & (a[ys, xs] < 0.1)  # art (not template) right above the strip
    if not ok.any():
        return art
    out = art.copy()
    lum = lambda c: c @ np.float32([0.114, 0.587, 0.299])
    ref = np.stack([art[ys - k, xs] for k in range(1, 5)]).mean(0)  # the art just above the strip
    ref = cv2.GaussianBlur(ref[None], (0, 0), sigmaX=2, sigmaY=0.1)[0]  # (smooth along the edge)
    for k in range(GAP):
        y = ys + k
        px = art[y, xs]
        w = np.clip((lum(px) - lum(ref) - 12) / 25, 0, 1) * ok * (1 - a[y, xs])
        out[y, xs] = px * (1 - w[:, None]) + ref * w[:, None]
    return out


def final_text_box(layout):
    """TEXT_BOX[layout] and HERO_ICON on the finished card: the text is laid out there, in the
    letters' own shapes (moving or narrowing set text would resample it)."""
    F = final_matrix(layout)
    fx = lambda x, y: F[0, 0] * x + F[0, 1] * y + F[0, 2]
    fy = lambda x, y: F[1, 0] * x + F[1, 1] * y + F[1, 2]
    x0, x1, top, bottom = TEXT_BOX[layout]
    xm, ym = (x0 + x1) / 2, (top + bottom) / 2
    return (fx(x0, ym), fx(x1, ym), fy(xm, top), fy(xm, bottom)), (fx(*HERO_ICON), fy(*HERO_ICON))


# ---------- the card ----------

def template_path(layout, sphere):
    """The frame template (build_encounter.py points this at out/encounter/templates)."""
    return OUT / "templates" / f"{layout}_{sphere}.png"


def build(card, scan_path):
    layout, sphere = layout_of(card), sphere_of(card)
    scan = read(scan_path)[..., :3]  # the aligned scan, in the layout's own coordinates
    # everything is put together on the master's frame position (layout_align.py), each layer
    # resampled once: the art from the original scan, the template, the digits; the text not at all
    tpl, a = template_in_master(template_path(layout, sphere), layout)
    if ART_OVERLAP:  # let the art reach a few pixels over the template's edge
        a = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ART_OVERLAP + 1,) * 2))
    a = cv2.GaussianBlur(a, (0, 0), ART_FADE)[..., None]
    img = tpl * a + close_gap(art_in_master(scan_path, layout, scan), a[..., 0], layout) * (1 - a)

    # numbers (and the scan's own patches): drawn in the layout's coordinates as a layer
    col, na = layer_in_master(lambda canvas: numbers(canvas, card, layout, scan), scan.shape, layout)
    img = img * (1 - na[..., None]) + col

    mask = Image.new("L", (img.shape[1], img.shape[0]), 0)  # all dark text, on the finished card
    F = final_matrix(layout)

    # title (not where the title bar is the scan's own: SCAN_TITLE): its anchor (centre, baseline)
    # taken onto the finished card, the letters set there in their own shape
    if layout not in SCAN_TITLE:
        lm = TITLE_M["layouts"][layout]
        cap = lm["cap_px"]
        title, base = titletype.render(card["name"], cap, FONT_DIR)
        if card["is_unique"]:
            u = cv2.imread(str(FONT_DIR / "unique.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
            um = TITLE_M["unique"]
            s = cap / TITLE_M["cap"]
            u = cv2.resize(u, (round(um["width"] * s), round(um["height"] * s)), interpolation=cv2.INTER_AREA)
            gap = int(round(um["gap"] * s))
            H = max(title.shape[0], base + int(um["top"] * s) + u.shape[0])
            canvas = np.zeros((H, u.shape[1] + gap + title.shape[1]), np.float32)
            uy = base + int(round(um["top"] * s))
            canvas[uy:uy + u.shape[0], :u.shape[1]] = u
            canvas[:title.shape[0], u.shape[1] + gap:] = title
            title = canvas
        vertical = layout in VERTICAL_TITLE
        x0, y0, x1, y1 = TITLE_AREA[layout]
        # the widest the scans print, on the finished card (along y for a sideways title)
        lim = int(round(TITLE_MAX_W[layout] * (np.hypot(F[0, 1], F[1, 1]) if vertical else np.hypot(F[0, 0], F[1, 0]))))
        if title.shape[1] > lim and layout in TITLE_SHRINK:  # smaller all round, on the same baseline
            f = lim / title.shape[1]
            title = cv2.resize(title, (lim, max(1, round(title.shape[0] * f))), interpolation=cv2.INTER_AREA)
            base = base * f
        elif title.shape[1] > lim:  # long titles get narrower, not smaller
            title = cv2.resize(title, (lim, title.shape[0]), interpolation=cv2.INTER_AREA)
        h, w = title.shape
        if vertical:  # upright strip (height = column width) turned to read upward
            sw = y1 - y0
            ax, ay = x0 + lm["baseline"], y0 + sw - 1 - lm["centre"]
            title = cv2.rotate(title, cv2.ROTATE_90_COUNTERCLOCKWISE)
            fx_, fy_ = F[0] @ [ax, ay, 1], F[1] @ [ax, ay, 1]
            left, top = int(round(fx_ - base)), int(round(fy_ - (w - 1 - w / 2)))
        else:
            ax, ay = x0 + lm["centre"], y0 + lm["baseline"]
            fx_, fy_ = F[0] @ [ax, ay, 1], F[1] @ [ax, ay, 1]
            left, top = int(round(fx_ - w / 2)), int(round(fy_ - base))
        m = np.array(mask, np.float32) / 255
        H_, W_ = m.shape
        th, tw = title.shape
        sx0, sy0 = max(0, -left), max(0, -top)
        sx1, sy1 = min(tw, W_ - left), min(th, H_ - top)
        if sx1 > sx0 and sy1 > sy0:
            o = m[top + sy0:top + sy1, left + sx0:left + sx1]
            np.maximum(o, title[sy0:sy1, sx0:sx1], out=o)
        mask = Image.fromarray((m * 255).astype(np.uint8))

    # text box: the largest size at which everything fits, laid out on the finished card
    global HERO_ICON
    saved = TEXT_BOX[layout], HERO_ICON
    TEXT_BOX[layout], HERO_ICON = final_text_box(layout)
    try:
        bottom = TEXT_BOX[layout][3]
        for size in range(SIZE_MAX, SIZE_MIN - 1, -1):
            blocks, end = layout_text(card, layout, size)
            if end <= bottom:
                break
        for lines, sz in blocks:
            draw_tokens(mask, lines, sz)
    finally:
        TEXT_BOX[layout], HERO_ICON = saved

    ink = np.array(mask, np.float32)[..., None] / 255
    img = img * (1 - ink) + np.array(INK[::-1], np.float32) * ink
    img = rebleed(img)
    footer(img, card)
    return img.clip(0, 255).astype(np.uint8), size


def master_xy(layout, x, y):
    """A point of the layout's own coordinates where it lands on the finished card (to_master)."""
    F = final_matrix(layout)
    return (F[0, 0] * x + F[0, 1] * y + F[0, 2], F[1, 0] * x + F[1, 1] * y + F[1, 2])


def to_master(img, layout, _cache={}):
    """The layouts' frames onto one another (layout_align.py): each layout's templates came from its
    own reference scan, a few tenths of a percent apart in scale. Frame, art, text and digits move together."""
    if "t" not in _cache:
        p = OUT / "layout_align.json"
        _cache["t"] = json.loads(p.read_text()) if p.exists() else {}
    if img is None:
        return img
    src = np.asarray(img, np.float32)  # (to the finished card: master transform and width correction)
    return cv2.warpAffine(src, final_matrix(layout)[:2].astype(np.float32), (final_w(src.shape[1]), src.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def set_icon(pack, _cache={}):
    """The pack's set icon, averaged from its scans by seticons.py: white alpha."""
    if pack not in _cache:
        _cache[pack] = cv2.imread(str(OUT / "seticons" / f"{pack}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    return _cache[pack]


FOOTER_ICON_W = 1.25
BOTTOM = None  # fill(img, card) -> True: paints the band under the frame (bottoms.py) instead of black


def footer(img, card):
    """Black band under the frame: illustrator left, copyright centred, set icon and number right."""
    if BOTTOM is None or not BOTTOM(img, card):
        img[FOOTER_TOP:] = 0
    W = img.shape[1]
    foot = Image.new("L", (W, img.shape[0]), 0)
    d = ImageDraw.Draw(foot)
    f = font("r", FOOTER_SIZE)
    X = lambda x: final_x(W, x)  # the finished card is narrower: positions move, letters keep their shape
    x0, _, x1, _ = CARD_EDGE
    if card.get("illustrator"):
        d.text((X(FOOTER_LEFT), FOOTER_BASELINE), "Illus. " + card["illustrator"], font=f, fill=255, anchor="ls")
    d.text(((X(x0) + X(x1)) / 2, FOOTER_BASELINE), copyright_line(card["pack_code"]), font=f, fill=255, anchor="ms")
    num = str(card["position"])
    nx0 = X(FOOTER_NUMBER_X) if FOOTER_NUMBER_X is not None else X(FOOTER_RIGHT) - f.getlength(num)
    d.text((nx0, FOOTER_BASELINE), num, font=f, fill=255, anchor="ls")
    fw = np.array(foot, np.float32)
    # the set icon left of the number, its bottom on the baseline
    a = set_icon(card["pack_code"])
    # the set icon (user: this size, 31 px at 28 px text), wide ones no wider than FOOTER_ICON_W x the text
    k = min(FOOTER_SIZE * 1.1 / a.shape[0], FOOTER_SIZE * FOOTER_ICON_W / a.shape[1])
    h = max(1, int(round(a.shape[0] * k)))
    a = cv2.resize(a, (max(1, round(a.shape[1] * k)), h), interpolation=cv2.INTER_AREA)
    ix1 = int(nx0 - FOOTER_SIZE * 0.3)
    iy1 = FOOTER_BASELINE + 5 - (int(round(FOOTER_SIZE * 1.1)) - h) // 2  # the icon centred on the capitals
    fw[iy1 - a.shape[0]:iy1, ix1 - a.shape[1]:ix1] = np.maximum(fw[iy1 - a.shape[0]:iy1, ix1 - a.shape[1]:ix1], a * 255)
    fw = fw[..., None] / 255
    img[:] = img * (1 - fw) + FOOTER_WHITE * fw


def blur_by_distance(img, dist, axis):
    """Blur along one axis (1: x, 0: y), stronger the further a pixel is from the card edge."""
    out = img.copy()
    prev_s, prev = 0.0, img
    for sg in BLEED_SIGMAS:
        b = cv2.GaussianBlur(img, (0, 0), sigmaX=sg if axis == 1 else 0.1, sigmaY=sg if axis == 0 else 0.1)
        # sigma wanted at this distance: BLEED_GROWTH px of blur per px out
        want = dist * BLEED_GROWTH
        t = np.clip((want - prev_s) / (sg - prev_s), 0, 1)[..., None]
        sel = (want > prev_s)[..., None]
        out = np.where(sel, prev * (1 - t) + b * t, out)
        prev_s, prev = sg, b
    return out


def rebleed(img):
    """New bleed: the card's edge pixels smeared outwards, blurred along the edge (more the further
    out) so the smear becomes smooth colour, not streaks."""
    x0, y0, x1, y1 = CARD_EDGE
    H, W = img.shape[:2]
    x0, x1 = int(round(final_x(W, x0))), int(round(final_x(W, x1)))
    x0, y0, x1, y1 = x0 + 2, y0 + 2, x1 - 2, y1 - 2  # 2 px in: the scans' edge itself is often rough
    card = img[y0:y1, x0:x1]
    out = cv2.copyMakeBorder(card, y0, H - y1, x0, W - x1, cv2.BORDER_REPLICATE).astype(np.float32)
    # only the bleed strips change: each row of the top and bottom strips is blurred along x on its
    # own, each column of the side strips along y, so the strips can be done separately
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    for ys in (slice(0, y0), slice(y1, H)):
        dy = np.maximum(np.maximum(y0 - yy[ys], yy[ys] - (y1 - 1)), 0) * np.ones((1, W), np.float32)
        out[ys] = blur_by_distance(out[ys], dy, 1)
    for xs in (slice(0, x0), slice(x1, W)):
        dx = np.maximum(np.maximum(x0 - xx[:, xs], xx[:, xs] - (x1 - 1)), 0) * np.ones((H, 1), np.float32)
        out[:, xs] = blur_by_distance(np.ascontiguousarray(out[:, xs]), dx, 0)
    return out


FIXES = {  # typos in the RingsDB text: code -> [(field, wrong, right)]
    "01029": [("flavor", "sprining", "springing")],
    "01033": [("flavor", "on th estones", "on the stones")],
    "21072": [("text", " <b>Setup:</b>", "\n<b>Setup:</b>"), ("text", " <b>Response:</b>", "\n<b>Response:</b>")],  # the scan's paragraphs
    "01048": [("flavor", "hasy", "hasty")],
    "01054": [("flavor", "heped", "helped")],
    "01056": [("flavor", "shuch", "such")],
    "02028": [("flavor", "th eedge", "the edge")],
    "02033": [("flavor", "th elonger", "the longer")],
    "02034": [("flavor", "It sit beside", "I sit beside")],
    "04107": [("flavor", "blassed", "blessed")],
    "04131": [("flavor", "upon thr bowstring", "upon the bowstring")],
    "05001": [("flavor", "besiged", "besieged")],
    "06115": [("text", "eligble", "eligible")],
    "06137": [("flavor", "thier chieftan", "their chieftain")],
    "06143": [("flavor", "carlessly", "carelessly")],
    "08064": [("flavor", "strengthing", "strengthening")],
    "10148": [("text", "commited", "committed")],
    "12007": [("flavor", "fate hd turned", "fate had turned")],
    "12091": [("flavor", "seldom tridden", "seldom trodden")],
    "12115": [("text", "resouce", "resource")],
    "141011": [("text", "Lower the cost play", "Lower the cost to play"),
               ("flavor", "Event the wild", "Even the wild")],
    "143013": [("flavor", "We shall makes such a chase", "We will make such a chase")],
    "145013": [("text", "commited", "committed")],
    "146009": [("text", "enagement", "engagement")],
    "17060": [("text", "exaust", "exhaust")],
    "17062": [("flavor", "countrymen gives us", "countrymen give us")],
    "17137": [("flavor", "the lads behind", "the lands behind")],
    # "Restricted." twice: the scans print it once, on a line of its own
    "22006": [("text", "Restricted.\nGuarded (enemy). Restricted. Attach", "Restricted.\nAttach")],
    "22008": [("text", "Restricted.\nAttach to a <b><i>[spirit]</i></b> hero. Limit 1 per hero. Restricted. Attached",
               "Attach to a <b><i>[spirit]</i></b> hero. Limit 1 per hero.\nRestricted.\nAttached")],
    "22083": [("text", "Restricted.\nAttach to a <b><i>Noble</i></b> hero. Limit 1 per hero. Restricted. Attached",
               "Attach to a <b><i>Noble</i></b> hero. Limit 1 per hero.\nRestricted.\nAttached")],
    "22112": [("flavor", "she held a hard,", "she held a harp,")],
    "22138": [("flavor", "his shinning shield was scored with runs", "his shining shield was scored with runes")],
    "22139": [("flavor", "-Aragorm,", "-Aragorn,")],
    "22143": [("flavor", "the north wine", "the north wind"),
              ("text", "Restricted.\r\nAttach to a <b><i>Warrior</i></b> character. Restricted. Attached",
               "Attach to a <b><i>Warrior</i></b> character.\nRestricted.\nAttached")],
}

WORKS = ("The Hobbit", "The Fellowship of the Ring", "The Two Towers", "The Return of the King",
         "The Silmarillion", "The Lord of the Rings", "Unfinished Tales", "The Adventures of Tom Bombadil")
_WORK = "(?:" + "|".join(WORKS) + ")"
# a source at the end without <cite>: "... -The Hobbit", "...\n- Gandalf, The Two Towers", "...\u201d Treebeard, The Two Towers"
_SOURCE = [re.compile(r"(?:^|\s)[-\u2013\u2014]\s*([^\n\-\u2013\u2014\"\u201c\u201d]{0,60}?" + _WORK + r")\s*\.?\s*$"),
           re.compile(r"(?<=[\"\u201d\u2026])\s+([A-Z][^\n\"\u201c\u201d]{0,40}?, " + _WORK + r")\s*\.?\s*$")]


def split_source(flavor):
    """(source or None, quote): the <cite> part, else a trailing "-Source" the way some packs write it."""
    m = re.search(r"<cite>(.*?)</cite>", flavor, re.S)
    if m:
        return m.group(1).strip(), re.sub(r"<cite>.*?</cite>", "", flavor, flags=re.S).strip()
    for rx in _SOURCE:
        m = rx.search(flavor)
        if m:
            return m.group(1).strip(), flavor[:m.start()].strip()
    return None, flavor.strip()


# each card goes where its scan sits in the original collection, under the scan's own file name
import cards as _cards
MANIFEST = _cards.MANIFEST  # (with data/extra_cards.json under EXTRA_CARDS=1)
ROOT = Path(os.path.commonpath([m["path"] for m in MANIFEST]))  # the collection's top folder
ORIGINAL = {}
for m in MANIFEST:  # a card scanned more than once (Erebor Battle Master errata 1, 2): the plain name
    key = (m["code"], m["errata"])
    if key not in ORIGINAL or "(errata" not in Path(m["path"]).name:
        ORIGINAL[key] = Path(m["path"]).relative_to(ROOT).with_suffix("")

BLEED_X, BLEED_Y = 70, 90  # left out of the deviation score (bleed, plus a little for the cut)
DEVIATION = []   # (layout, sphere, file, mean, local): how far each built card is from its scan
_dev_alpha = {}


def deviation(img, scan_path, layout, sphere, name, number_box=None):
    """How much the rebuilt frame differs from the card's own scan, outside the text areas.
    mean: average difference over the template area (a wrong tint, a ghost, a shifted frame);
    local: the worst 41x41 patch (one bad spot: a misplaced icon, a mark gone wrong, misalignment).
    Both on lightly blurred images, so print grain and scan noise count for little."""
    key = (str(template_path(layout, sphere)))
    if key not in _dev_alpha:
        t = read(template_path(layout, sphere))
        m = (t[..., 3] > 200).astype(np.uint8)
        m = cv2.erode(m, np.ones((9, 9), np.uint8))
        boxes = []
        if layout in TITLE_AREA:
            boxes.append(TITLE_AREA[layout])
        if layout in TEXT_BOX:
            x0, x1, y0, y1 = TEXT_BOX[layout]
            boxes.append([x0, y0, x1, y1])
        if layout.startswith("objective"):
            boxes.append([300, 310, 1262, 358])  # the scenario's name
        for x0, y0, x1, y1 in boxes:
            m[max(y0 - 10, 0):y1 + 10, max(x0 - 10, 0):x1 + 10] = 0
        m[FOOTER_TOP - 6:] = 0
        # the bleed: the card itself is about 1460 x 1990 in the middle of 1568 x 2140
        m[:BLEED_Y], m[:, :BLEED_X], m[:, -BLEED_X:] = 0, 0, 0
        _dev_alpha[key] = to_master(m.astype(np.float32), layout) > 0.5
    m = _dev_alpha[key]
    scan = to_master(read(scan_path)[..., :3].astype(np.float32), layout)  # where the card's frame now is
    a = cv2.GaussianBlur(np.asarray(img, np.float32)[..., :3], (0, 0), 2)
    b = cv2.GaussianBlur(scan, (0, 0), 2)
    d = np.abs(a - b).mean(2)
    if not m.any():
        return
    mean = float(d[m].mean())
    w = m.astype(np.float32)
    num = cv2.boxFilter(d * w, -1, (41, 41), normalize=False)
    den = cv2.boxFilter(w, -1, (41, 41), normalize=False)
    local = float((num / np.maximum(den, 1))[den > 41 * 41 * 0.5].max(initial=0))
    number = ""
    if number_box is not None:  # encounter cards: the set number "n/total" alone
        x0, y0, x1, y1 = number_box
        number = round(float(d[y0:y1, x0:x1].mean()), 1)
    DEVIATION.append((layout, sphere, name, round(mean, 1), round(local, 1), number))


def write_deviation(path):
    """out/deviation_*.csv, the worst first (by the worst patch, then the average)."""
    import csv
    rows = sorted(DEVIATION, key=lambda r: (-r[4], -r[3]))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["layout", "sphere", "card", "mean", "worst_patch", "set_number"])
        w.writerows(rows)
    print(f"deviation scores: {path} ({len(rows)} cards)")


def side_a(s):
    """Two-sided cards whose scan is side A (Sméagol: side B is the Gollum enemy, a scan of its own):
    RingsDB has both sides in one text."""
    if not s or "<b>Side B</b>" not in s:
        return s
    return re.sub(r"^\s*<b>Side A</b>\s*", "", s.split("<b>Side B</b>")[0]).strip()


def main():  # contracts.py imports this module for its functions
    built, skipped = [], []
    SCANS = sorted((OUT / "aligned").glob("*/*.png"))
    PLAIN = {f.name.split(" - ")[0] for f in SCANS if "(errata)" not in f.name}
    for f in SCANS:
        if "(errata)" in f.name and f.name.split(" - ")[0] in PLAIN:
            continue  # the text comes from RingsDB (with the errata) anyway; keep the plain scan's art
        card = prepared(code_of(f), FIXES.get(code_of(f), []))
        card["text"] = side_a(card.get("text"))
        if ONLY and not card["code"].startswith(ONLY):
            continue
        if not template_path(layout_of(card), sphere_of(card)).exists():
            skipped.append(f.stem)  # no template for this sphere yet (fellowship, baggins)
            continue
        if (card["code"], "(errata)" in f.name) not in ORIGINAL:
            continue  # an extra card's scan (data/extra_cards.json) on a run without EXTRA_CARDS=1
        img, size = build(card, f)
        deviation(img, f, layout_of(card), sphere_of(card), f.stem)
        rel = ORIGINAL[(card["code"], "(errata)" in f.name)]
        if TYPE_PREFIX:  # review runs: the type in front, so the files sort by type for comparing
            rel = rel.with_name(f"{layout_of(card)} - {rel.name}")
        for sub, opts in FORMATS.items():
            out = card_path(rel, sub)
            out.parent.mkdir(parents=True, exist_ok=True)
            save(out, img, **opts)
        built.append(card_path(rel, "jpg"))
        print(f"{f.stem:40} text {size}px", flush=True)
    if skipped:
        print("no template, skipped:", ", ".join(skipped))
    write_deviation(OUT / "deviation_player.csv")

    if not ONLY:
        tw, cols = 196, 10
        th = int(tw * 2140 / 1568)
        rows = (len(built) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, rows * th), "white")
        for i, p in enumerate(sorted(built)):
            im = Image.open(p).convert("RGB").resize((tw, th), Image.LANCZOS)
            sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
        sheet.save(OUT / "cards_sheet.jpg", quality=90)



if __name__ == "__main__":
    main()
