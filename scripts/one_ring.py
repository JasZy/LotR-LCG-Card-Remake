"""The One Ring (A Shadow in the East 001): an attachment in a layout of its own (art to the edges,
a title banner on top, a gold text box) and the only scan of it. Its own scan is the template:
the title and the text are painted out with LaMa, then set again like every other card.
Run: one_ring.py OUT DATA [--templates]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import contracts as ct  # helpers, and build_cards as ct.bc
import lama
from cards import prepared

bc = ct.bc
OUT = Path(sys.argv[1])
WORK = OUT / "one_ring"
CODE = "21001"

BANNER_IN = (215, 172, 1352, 292)   # inside of the title banner: the title is painted out here
BOX_IN = (222, 1262, 1350, 1878)    # inside of the gold text box: the text is painted out here
TITLE_CX, TITLE_BASE, TITLE_CAP, TITLE_MAX_W = 784, 262, 50, 1050
TEXT = (250, 1325, 1290, 1872)      # x0, x1, top, bottom
# RingsDB runs the text together; the scan sets it so (and bolds the last sentence)
TEXT_FIX = ("Restricted. Immune to non-<b><i>Master</i></b> card effects.\n"
            "<b>Setup</b>: Attach to a hero you control and search your deck for a <b><i>Master</i></b> card. "
            "Add it to your hand and shuffle your deck. Your threat elimination level is reduced by 5.\n"
            "<b>If The One Ring leaves play, the players lose the game.</b>")


def scan_path():
    return next(e["path"] for e in bc.MANIFEST if e["code"] == CODE)


def make_template():
    img = ct.read(scan_path())[..., :3]
    H, W = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(g, 41).astype(np.float32)
    ink = (g.astype(np.float32) < bg - 22) & ct.zone((H, W), BANNER_IN, BOX_IN)
    ink = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    out = lama.fill(img, ink * 255)
    ct.write(WORK / "template.png", out)
    ct.write(WORK / "painted_out.png", ink * 255)
    print("template The One Ring from its own scan,", int(ink.sum()), "px painted out")


def title_mask(card, shape):
    cap = TITLE_CAP
    title, base = ct.titletype.render(card["name"], cap, bc.FONT_DIR)
    if card["is_unique"]:  # the unique symbol in front, as build_cards does it
        u = cv2.imread(str(bc.FONT_DIR / "unique.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        um = bc.TITLE_M["unique"]
        s = cap / bc.TITLE_M["cap"]
        u = cv2.resize(u, (round(um["width"] * s), round(um["height"] * s)), interpolation=cv2.INTER_AREA)
        gap = int(round(um["gap"] * s))
        Hh = max(title.shape[0], base + int(um["top"] * s) + u.shape[0])
        canvas = np.zeros((Hh, u.shape[1] + gap + title.shape[1]), np.float32)
        uy = base + int(round(um["top"] * s))
        canvas[uy:uy + u.shape[0], :u.shape[1]] = u
        canvas[:title.shape[0], u.shape[1] + gap:] = title
        title = canvas
    if title.shape[1] > TITLE_MAX_W:
        title = cv2.resize(title, (TITLE_MAX_W, title.shape[0]), interpolation=cv2.INTER_AREA)
    m = np.zeros(shape, np.float32)
    ty, tx = TITLE_BASE - base, int(round(TITLE_CX - title.shape[1] / 2))
    h, w = title.shape
    m[ty:ty + h, tx:tx + w] = title
    return m


def main():
    if ct.REDO or not (WORK / "template.png").exists():
        make_template()
    e = next(e for e in bc.MANIFEST if e["code"] == CODE)
    card = prepared(CODE, extra={"text": TEXT_FIX})
    img = ct.read(WORK / "template.png")[..., :3].astype(np.float32)
    mask = title_mask(card, img.shape[:2])
    bc.TEXT_BOX["one-ring"] = TEXT
    for size in range(bc.SIZE_MAX, bc.SIZE_MIN - 1, -1):
        blocks, end = bc.layout_text(card, "one-ring", size)
        if end <= TEXT[3]:
            break
    pm = Image.fromarray((mask * 255).astype(np.uint8))
    for lines, sz in blocks:
        bc.draw_tokens(pm, lines, sz)
    ink = np.array(pm, np.float32)[..., None] / 255
    img = img * (1 - ink) + np.array(bc.INK[::-1], np.float32) * ink
    img = bc.rebleed(img)
    bc.footer(img, card)
    img = img.clip(0, 255).astype(np.uint8)
    rel = Path(e["path"]).relative_to(bc.ROOT).with_suffix("")
    for sub, opts in bc.FORMATS.items():
        out = bc.card_path(rel, sub)
        out.parent.mkdir(parents=True, exist_ok=True)
        bc.save(out, img, **opts)
    print(f"{CODE} - {card['name']:30} text {size}px")


if __name__ == "__main__":
    main()
