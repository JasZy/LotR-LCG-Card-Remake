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
from cards import alias, card_of, geometry, layout_of, sphere_of

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
# optional: card code prefixes, comma separated ("01" = the core set, "01001" = Aragorn)
ONLY = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
# the built cards: CARDS_OUT (run_all.sh sets it next to the scans), else OUT/cards; the folders and
# file names of the collection, one file per format (the extension tells them apart)
CARDS = Path(os.environ.get("CARDS_OUT") or OUT / "cards")
# (user 2026-12-18: no PNG any more; add "png": {"format": "PNG", "compress_level": 6} for a lossless master)
FORMATS = {"jpg": {"format": "JPEG", "quality": 95, "subsampling": 0}}  # q95, 4:4:4
DPI = (300, 300)  # as the scans are tagged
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
ART_OVERLAP, ART_FADE = 4, 2.5  # px the art reaches over the template edge; softness of that fade

TITLE_AREA = {"hero": [335, 1243, 1190, 1326], "ally": [335, 1243, 1190, 1326],
              "attachment": [420, 165, 1260, 250], "event": [188, 320, 292, 990]}
TITLE_MAX_W = {"hero": 820, "ally": 820, "attachment": 800, "event": 640}
# text box: x0, x1, y_top, y_bottom; heroes keep clear of the sphere icon bottom left
TEXT_BOX = {"hero": (205, 1300, 1378, 1878), "ally": (205, 1300, 1378, 1878),
            "event": (205, 1300, 1330, 1880), "attachment": (200, 1300, 1268, 1878)}
alias(TITLE_AREA, TITLE_MAX_W, TEXT_BOX, TITLE_M["layouts"])
HERO_ICON = (330, 1785)  # below y 1785, hero lines start at x 330
SIZE_MAX, SIZE_MIN = 64, 30
# footer, after the layout of the official cards: black band under the frame
FOOTER_TOP = 2004                   # below the frame's bottom line
FOOTER_BASELINE = 2033  # capitals centred in the band 2004..2044 (2044 is the cut)
FOOTER_SIZE = 28                    # Times, px
FOOTER_LEFT, FOOTER_RIGHT = 131, 1410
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

def save(path, img, **opts):
    """Write (BGR image, PIL options) via a temporary file and swap it in; retry while a viewer
    briefly holds the file."""
    tmp = path.with_suffix(".tmp" + path.suffix)
    buf = io.BytesIO()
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
        h = size * 0.78
        return ic.shape[1] * h / ic.shape[0]
    return font(a, size).getlength(text)


def wrap(toks, size, left_at, right, y0, leading):
    """Greedy wrap. left_at(y) gives the left edge for a line whose top is y."""
    lines, cur, x, y = [], [], None, y0
    space = font("r", size).getlength(" ")
    left = left_at(y)
    x = left
    for t in toks:
        w = measure(t, size)
        if cur and x + w > (right(y) if callable(right) else right):  # side quests: right edge by line
            lines.append((y, cur))
            y += leading
            left = left_at(y)
            cur, x = [], left
        cur.append((x, t, w))
        x += w + (space if t[3] else 0)
    if cur:
        lines.append((y, cur))
        y += leading
    return lines, y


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
            else:
                ic = icon(t[1])
                h = int(round(size * 0.78))
                wpx = max(1, int(round(ic.shape[1] * h / ic.shape[0])))
                im = Image.fromarray(cv2.resize(ic, (wpx, h), interpolation=cv2.INTER_AREA))
                mask.paste(Image.new("L", im.size, 255), (int(round(x)), int(round(base - h * 0.88))), im)


def layout_text(card, layout, size):
    """Lay out traits, rules text and flavour at one size; returns (blocks, bottom)."""
    x0, x1, top, bottom = TEXT_BOX[layout]

    def left_at(y):
        if layout == "hero" and y + size > HERO_ICON[1]:
            return HERO_ICON[0]
        return x0

    blocks, y = [], top
    lead = size * 1.14
    traits = (card.get("traits") or "").strip()
    if traits:
        toks = token_space_fix(traits, tokens(typographic(traits), "bi"))
        lines, _ = wrap(toks, size, left_at, x1, y, lead)
        # centre every trait line
        centred = []
        for ly, items in lines:
            width = items[-1][0] + items[-1][2] - items[0][0]
            shift = (x0 + x1) / 2 - width / 2 - items[0][0]
            centred.append((ly, [(x + shift, t, w) for x, t, w in items]))
        blocks.append((centred, size))
        y += lead * len(lines) + size * 0.25
    text = card.get("text") or ""
    for pi, para in enumerate(p for p in text.split("\n") if p.strip()):
        if pi:
            y += size * 0.35
        toks = token_space_fix(typographic(para), tokens(typographic(para), "r"))
        lines, y = wrap(toks, size, left_at, x1, y, lead)
        blocks.append((lines, size))
    flavor = card.get("flavor") or ""
    if flavor.strip():
        fsize = int(round(size * 0.82))
        flead = fsize * 1.1
        y += size * 0.5
        cite, quote = split_source(flavor)
        for para in [p for p in quote.split("\n") if p.strip()]:
            toks = token_space_fix(typographic(para), tokens(typographic(para), "i"))
            lines, y = wrap(toks, fsize, left_at, x1, y, flead)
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
SHADE_GAIN = {"cost_ally": (1.9, 0.7, 11), "cost_event": (1.9, 0.7, 11), "cost_attachment": (1.5, 0.6, 11)}


def master(kind, value, _cache={}):
    """The averaged digit for this slot kind and value: colour (BGR float) and alpha."""
    key = (kind, value)
    if key not in _cache:
        m = read(DIGITS / f"{kind}_{value}.png").astype(np.float32)
        sh = DIGITS / f"{kind}_{value}_shade.png"
        shade = cv2.imread(str(sh), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255 if sh.exists() else None
        _cache[key] = (m[..., :3], m[..., 3] / 255, shade)
    return _cache[key]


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
        for f in DIGITS.glob(f"{kind}_*.png"):
            if f.stem.endswith("_shade"):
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
    return value is not None and (DIGITS / f"{kind}_{value}.png").exists()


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
        if shade is not None and kind in SHADE_GAIN:
            # the scans' shadow, darker, and a soft glow of shadow fading away from the digit
            gain, glow, sigma = SHADE_GAIN[kind]
            fade = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma)
            fade = fade / (fade.max() + 1e-6) * glow
            shade = np.clip(np.maximum(shade * gain, fade), 0, 0.95)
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


# ---------- the card ----------

def build(card, scan_path):
    layout, sphere = layout_of(card), sphere_of(card)
    scan = read(scan_path)[..., :3]
    tpl_rgba = read(OUT / "templates" / f"{layout}_{sphere}.png")
    a = tpl_rgba[..., 3].astype(np.float32) / 255
    # let the art reach a few pixels over the template's edge and fade out there
    a = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ART_OVERLAP + 1,) * 2))
    a = cv2.GaussianBlur(a, (0, 0), ART_FADE)[..., None]
    img = (tpl_rgba[..., :3].astype(np.float32) * a + scan.astype(np.float32) * (1 - a))

    # numbers
    numbers(img, card, layout, scan)

    mask = Image.new("L", (img.shape[1], img.shape[0]), 0)  # all dark text goes here

    # title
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
    if title.shape[1] > TITLE_MAX_W[layout]:  # long titles get narrower, not smaller
        title = cv2.resize(title, (TITLE_MAX_W[layout], title.shape[0]), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = TITLE_AREA[layout]
    if layout == "event":
        strip = np.zeros((x1 - x0, y1 - y0), np.float32)  # upright: height = column width
    else:
        strip = np.zeros((y1 - y0, x1 - x0), np.float32)
    tx = int(round(lm["centre"] - title.shape[1] / 2))
    ty = int(round(lm["baseline"] - base))
    h, w = title.shape
    sy0, sx0 = max(ty, 0), max(tx, 0)
    strip[sy0:ty + h, sx0:tx + w] = np.maximum(strip[sy0:ty + h, sx0:tx + w], title[sy0 - ty:, sx0 - tx:][:strip.shape[0] - sy0, :strip.shape[1] - sx0])
    if layout == "event":
        strip = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
    m = np.array(mask, np.float32) / 255
    m[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], strip)
    mask = Image.fromarray((m * 255).astype(np.uint8))

    # text box: the largest size at which everything fits
    bottom = TEXT_BOX[layout][3]
    for size in range(SIZE_MAX, SIZE_MIN - 1, -1):
        blocks, end = layout_text(card, layout, size)
        if end <= bottom:
            break
    for lines, sz in blocks:
        draw_tokens(mask, lines, sz)

    ink = np.array(mask, np.float32)[..., None] / 255
    img = img * (1 - ink) + np.array(INK[::-1], np.float32) * ink
    img = rebleed(img)
    footer(img, card)
    return img.clip(0, 255).astype(np.uint8), size


def set_icon(pack, _cache={}):
    """The pack's set icon, averaged from its scans by seticons.py: white alpha."""
    if pack not in _cache:
        _cache[pack] = cv2.imread(str(OUT / "seticons" / f"{pack}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    return _cache[pack]


def footer(img, card):
    """Black band under the frame: illustrator left, copyright centred, set icon and number right."""
    img[FOOTER_TOP:] = 0
    W = img.shape[1]
    foot = Image.new("L", (W, img.shape[0]), 0)
    d = ImageDraw.Draw(foot)
    f = font("r", FOOTER_SIZE)
    x0, _, x1, _ = CARD_EDGE
    if card.get("illustrator"):
        d.text((FOOTER_LEFT, FOOTER_BASELINE), "Illus. " + card["illustrator"], font=f, fill=255, anchor="ls")
    d.text(((x0 + x1) / 2, FOOTER_BASELINE), copyright_line(card["pack_code"]), font=f, fill=255, anchor="ms")
    d.text((FOOTER_RIGHT, FOOTER_BASELINE), str(card["position"]), font=f, fill=255, anchor="rs")
    fw = np.array(foot, np.float32)
    # the set icon left of the number, its bottom on the baseline
    a = set_icon(card["pack_code"])
    h = int(round(FOOTER_SIZE * 1.1))  # the set icon (user: this size, 31 px at 28 px text)
    a = cv2.resize(a, (round(a.shape[1] * h / a.shape[0]), h), interpolation=cv2.INTER_AREA)
    ix1 = int(FOOTER_RIGHT - f.getlength(str(card["position"])) - FOOTER_SIZE * 0.3)
    iy1 = FOOTER_BASELINE + 5  # the icon centred on the capitals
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
    x0, y0, x1, y1 = x0 + 2, y0 + 2, x1 - 2, y1 - 2  # 2 px in: the scans' edge itself is often rough
    H, W = img.shape[:2]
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
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
ROOT = Path(os.path.commonpath([m["path"] for m in MANIFEST]))  # the collection's top folder
ORIGINAL = {}
for m in MANIFEST:  # a card scanned more than once (Erebor Battle Master errata 1, 2): the plain name
    key = (m["code"], m["errata"])
    if key not in ORIGINAL or "(errata" not in Path(m["path"]).name:
        ORIGINAL[key] = Path(m["path"]).relative_to(ROOT).with_suffix("")

def main():  # contracts.py imports this module for its functions
    built, skipped = [], []
    SCANS = sorted((OUT / "aligned").glob("*/*.png"))
    PLAIN = {f.name.split(" - ")[0] for f in SCANS if "(errata)" not in f.name}
    for f in SCANS:
        if "(errata)" in f.name and f.name.split(" - ")[0] in PLAIN:
            continue  # the text comes from RingsDB (with the errata) anyway; keep the plain scan's art
        card = dict(card_of(f))
        if ONLY and not card["code"].startswith(ONLY):
            continue
        if not (OUT / "templates" / f"{layout_of(card)}_{sphere_of(card)}.png").exists():
            skipped.append(f.stem)  # no template for this sphere yet (fellowship, baggins)
            continue
        for field, bad, good in FIXES.get(card["code"], []):
            assert bad in card[field], f"{card['code']}: fix no longer matches: {bad}"
            card[field] = card[field].replace(bad, good)
        img, size = build(card, f)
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
