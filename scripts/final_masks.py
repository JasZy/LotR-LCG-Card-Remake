"""final_masks.py - the hand-finished template masks: what you draw is exactly what is used.

Every template group has ONE mask, data/final_masks/<name>.png (white = template, black = the
card's own art, grey = a blend). Once it exists it is the template's alpha, as it is: the automatic
rules of the template scripts (fades, hard edges, vine detection, marks) no longer count there.

Usage (from scripts/):
  python final_masks.py init     masks that do not exist yet, from the templates' current alpha;
                                 then the drawing images for all groups
  python final_masks.py read     your strokes in the drawing images into the masks, then apply,
                                 then new drawing images for the groups you drew on (only those)
  python final_masks.py apply    the masks onto the template files (the template scripts call this
                                 after they write their templates)

Drawing images: D:/LotR LCG/_final_masks/<name>.png, as on the finished card (moved onto its master
card and narrowed, as build_cards.py does: the groups line up when you flip between them; your
strokes go back onto the template's own mask). The template over an example scan, tinted red
where the template is used and green where the card's art shows. Draw in solid red (template),
solid green (art) or solid blue (a smooth fade across the painted strip, from the art next to it to
the template next to it); a closed outline is filled. The unmarked image is kept in _final_masks/.clean/.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT, DATA = ROOT / "out", ROOT / "data"
MASKS = DATA / "final_masks"
DRAW = Path("D:/LotR LCG/_final_masks")
CLEAN = DRAW / ".clean"
TINT = 0.28
RED, GREEN = np.array([40, 40, 230], np.float32), np.array([40, 200, 40], np.float32)  # BGR
EDGE = 1.0  # px: the soft edge given to new strokes (nothing else is softened)

T, E = OUT / "templates", OUT / "encounter" / "templates"
COLOURED = ("leadership", "lore", "spirit", "tactics")


def groups():
    """name -> (template files that take this mask, the one shown, example scans folder, scan filter)."""
    g = {}
    for layout in ("ally", "attachment", "event", "hero"):
        g[layout] = ([T / f"{layout}_{s}.png" for s in COLOURED], OUT / "aligned" / layout, "leadership")
        for s in ("neutral", "baggins", "fellowship"):
            if (T / f"{layout}_{s}.png").exists():
                g[f"{layout} {s}"] = ([T / f"{layout}_{s}.png"], OUT / "aligned" / layout, s)
    # hero baggins and fellowship take the hero neutral mask
    g["hero neutral"] = ([T / f"hero_{s}.png" for s in ("neutral", "baggins", "fellowship")], OUT / "aligned" / "hero", "neutral")
    g.pop("hero baggins", None), g.pop("hero fellowship", None)
    g["treasure"] = ([T / "treasure_boon.png"], OUT / "aligned" / "treasure", None)
    g["treasure-hobbit"] = ([T / "treasure-hobbit_treasure.png"], OUT / "aligned" / "treasure-hobbit", None)
    for p in sorted(E.glob("*_*.png")):
        layout, variant = p.stem.rsplit("_", 1)
        if variant == "objective-hero":  # an old file; objective-hero cards use objective-hero_encounter
            continue
        name = layout if variant == "encounter" else f"{layout} {variant}"
        g[name] = ([p], OUT / "encounter" / "aligned" / layout, variant if variant != "encounter" else "encounter")
    g["contract"] = ([OUT / "contracts" / f"contract_{s}.png" for s in ("A", "B")], OUT / "contracts" / "aligned", "Side A")
    g["contract none"] = ([OUT / "contracts" / "contract_none.png"], OUT / "contracts" / "aligned", "none")
    g["psq"] = ([OUT / "side_quests" / f"psq_{s}.png" for s in COLOURED], OUT / "side_quests" / "aligned", "leadership")
    g["psq neutral"] = ([OUT / "side_quests" / "psq_neutral.png"], OUT / "side_quests" / "aligned", "neutral")
    g["esq"] = ([OUT / "encounter" / "side_quests" / "esq.png"], OUT / "encounter" / "side_quests" / "aligned", None)
    g["burden"] = ([OUT / "treasures" / "burden.png"], OUT / "treasures" / "aligned" / "burden", None)
    g["campaign"] = ([OUT / "campaign" / "front.png"], OUT / "campaign" / "aligned" / "A", None)
    for side in "AB":  # quest cards (quest.py), composed on their side like the side quests
        g[f"quest {side}"] = ([OUT / "quest" / f"quest_{side}.png"], OUT / "quest" / "aligned" / side, None)
    return {k: v for k, v in g.items() if all(p.exists() for p in v[0])}


PLAYER_SCALE, ENCOUNTER_SCALE = 1 / 1.0166, 1 / 1.022  # WIDTH_SCALE of build_cards.py / build_encounter.py


def _bc():
    """build_cards, imported with the arguments it expects (it reads out/ and data/ from them)."""
    if "build_cards" not in sys.modules:
        saved = sys.argv
        sys.argv = [saved[0], str(OUT), str(DATA)]
        try:
            import build_cards  # noqa: F401
        finally:
            sys.argv = saved
    return sys.modules["build_cards"]


def frame(name, files):
    """(F, (w, h)): the template's coordinates -> the finished card, as the cards are built."""
    bc = _bc()
    p = files[0]
    shape = read(p).shape
    encounter = p.parent in (E, OUT / "encounter" / "side_quests", OUT / "campaign", OUT / "quest")
    saved, bc.WIDTH_SCALE = bc.WIDTH_SCALE, ENCOUNTER_SCALE if encounter else PLAYER_SCALE
    try:
        if p.parent in (T, E):  # onto the master card, then narrowed
            return bc.final_matrix(p.stem.rsplit("_", 1)[0]), (bc.final_w(shape[1]), shape[0])
        # side quests are composed on their side: their y is the finished card's x
        return bc.narrowing(shape, axis=0 if name.startswith(("psq", "quest")) or name == "esq" else 1)
    finally:
        bc.WIDTH_SCALE = saved


def read(p, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flags)


def write(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix, img)[1].tofile(str(p))


def mask_path(name):
    return MASKS / f"{name}.png"


def example_scan(folder, want):
    files = sorted(folder.glob("*.png")) if folder.is_dir() else []
    if want and files:
        if want == "Side A":
            sel = [f for f in files if "(Side A)" in f.stem]
        elif want == "none" and folder.parent.name == "contracts":
            sel = [f for f in files if "(Side" not in f.stem]
        else:
            from cards import card_of, sphere_of
            sel = []
            for f in files:
                try:
                    if sphere_of(card_of(f)) == want:
                        sel.append(f)
                except Exception:
                    pass
        files = sel or files
    return files[len(files) // 2] if files else None


def preview(name, files, folder, want):
    """The drawing image, on the finished card."""
    t = read(files[0]).astype(np.float32)
    a = read(mask_path(name), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    scan = example_scan(folder, want)
    back = np.full(t.shape[:2] + (3,), 128, np.float32)
    if scan is not None:
        back = read(scan, cv2.IMREAD_COLOR).astype(np.float32)
        if back.shape[:2] != t.shape[:2]:
            back = cv2.resize(back, t.shape[1::-1], interpolation=cv2.INTER_AREA)
    F, size = frame(name, files)
    M = F[:2].astype(np.float32)
    t = cv2.warpAffine(t, M, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    back = cv2.warpAffine(back, M, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(a, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).clip(0, 1)[..., None]
    img = ((t[..., :3] * (1 - TINT) + RED * TINT) * a + (back * (1 - TINT) + GREEN * TINT) * (1 - a))
    img = img.clip(0, 255).astype(np.uint8)
    write(DRAW / f"{name}.png", img)
    write(CLEAN / f"{name}.png", img)


def fill(stroke):
    """Strokes -> filled areas: a closed outline by its inside, a small curl by its hull,
    a line by itself, a painted area as it is."""
    stroke = cv2.morphologyEx(stroke, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out = np.zeros_like(stroke)
    n, lab, st, _ = cv2.connectedComponentsWithStats(stroke)
    for i in range(1, n):
        if st[i, 4] < 30:
            continue
        comp = (lab == i).astype(np.uint8)
        cs, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is not None and any(h[3] >= 0 for h in hier[0]):
            cv2.drawContours(out, [c for c, h in zip(cs, hier[0]) if h[3] < 0], -1, 255, cv2.FILLED)
        elif cv2.distanceTransform(comp, cv2.DIST_L2, 5).max() < 8:
            hull = cv2.convexHull(np.vstack([c for c, h in zip(cs, hier[0]) if h[3] < 0]))
            if cv2.contourArea(hull) < 4 * comp.sum():
                cv2.fillConvexPoly(out, hull, 255)
            else:
                out[comp > 0] = 255
        else:
            out[comp > 0] = 255
    return out


# a group that is another's template, image and mask, except in its own part (white in the file):
# follower -> (leader, file in MASKS). User: quest A = all of quest B except the shield (B only)
FOLLOW = {"quest A": ("quest B", "quest A own.png")}


def follow(name, leader, own_file):
    """The follower's template and mask: the leader's outside its own part, its own inside (a 1.5 px
    soft seam). Leaves the follower's own part as it was, so running it again changes nothing."""
    g = groups()
    if name not in g or leader not in g or not (MASKS / own_file).exists():
        return
    own = read(MASKS / own_file, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    k = np.clip(cv2.GaussianBlur(own, (0, 0), 1.5), 0, 1)[..., None]
    for p, q in zip(g[name][0], g[leader][0]):
        t, s = read(p).astype(np.float32), read(q).astype(np.float32)
        t = s * (1 - k) + t * k
        write(p, t.round().clip(0, 255).astype(np.uint8))
        write(mask_path(name), t[..., 3].round().clip(0, 255).astype(np.uint8))
    print(f"  {name}: {leader}'s template and mask, except its own part ({own_file})")


def apply(names=None):
    """Each mask onto its template files' alpha; then the followers (FOLLOW) of the ones done."""
    for name, (files, _, _) in groups().items():
        if (names and name not in names) or not mask_path(name).exists():
            continue
        m = read(mask_path(name), cv2.IMREAD_GRAYSCALE)
        for p in files:
            t = read(p)
            if t.shape[:2] != m.shape:
                print(f"  {name}: {p.name} is {t.shape[1]}x{t.shape[0]}, the mask {m.shape[1]}x{m.shape[0]}: skipped")
                continue
            if t.shape[2] == 3:
                t = np.dstack([t, m])
            t[..., 3] = m
            write(p, t)
    for name, (leader, own_file) in FOLLOW.items():
        if not names or name in names or leader in names:
            follow(name, leader, own_file)


def cmd_init():
    for name, (files, folder, want) in groups().items():
        if not mask_path(name).exists():
            write(mask_path(name), read(files[0])[..., 3])
            print(f"mask {name:32} from {files[0].name}")
        preview(name, files, folder, want)
    print(f"{len(groups())} drawing images in {DRAW}")


def cmd_read():
    done = []
    for name, (files, folder, want) in groups().items():
        d, c = DRAW / f"{name}.png", CLEAN / f"{name}.png"
        if not (d.exists() and c.exists()):
            continue
        im, cl = read(d, cv2.IMREAD_COLOR), read(c, cv2.IMREAD_COLOR)
        if im.shape != cl.shape:
            print(f"{name}: size changed, skipped")
            continue
        changed = np.abs(im.astype(int) - cl.astype(int)).max(2) > 30
        b, g, r = (im[..., i].astype(int) for i in range(3))
        red = fill((changed & (r > 160) & (r - g > 90) & (r - b > 90)).astype(np.uint8) * 255) > 0
        grn = fill((changed & (g > 140) & (g - r > 80) & (g - b > 80)).astype(np.uint8) * 255) > 0
        blu = fill((changed & (b > 160) & (b - r > 90) & (b - g > 60)).astype(np.uint8) * 255) > 0
        if not red.any() and not grn.any() and not blu.any():
            continue
        m = read(mask_path(name), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        # the strokes are on the finished card: back onto the template's own coordinates
        F, _ = frame(name, files)
        back = lambda b: cv2.warpAffine(b.astype(np.uint8), F[:2].astype(np.float32), m.shape[::-1],
                                        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        red, grn, blu = back(red), back(grn), back(blu)
        new = m.copy()
        new[red], new[grn] = 255, 0
        if blu.any():  # blue: a smooth gradient across the painted strip, from its art side to its template side
            outside = ~blu
            d_art = cv2.distanceTransform(((new < 128) & outside).astype(np.uint8) ^ 1, cv2.DIST_L2, 5)
            d_tpl = cv2.distanceTransform(((new >= 128) & outside).astype(np.uint8) ^ 1, cv2.DIST_L2, 5)
            t = np.clip(d_art / (d_art + d_tpl + 1e-6), 0, 1)
            new[blu] = (255 * t * t * (3 - 2 * t))[blu]
        # a soft edge of EDGE px along the new strokes only; everything else stays as it was
        soft = cv2.GaussianBlur(new, (0, 0), EDGE)
        rim = cv2.dilate((red | grn).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rim &= ~(cv2.erode(red.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        rim &= ~(cv2.erode(grn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        new[rim] = soft[rim]
        write(mask_path(name), new.clip(0, 255).astype(np.uint8))
        print(f"{name:32} template +{int(red.sum())} px, art +{int(grn.sum())} px, fade {int(blu.sum())} px")
        done.append(name)
    if done:
        apply(set(done))
        done += [f for f, (leader, _) in FOLLOW.items() if leader in done and f not in done]
        for name in done:
            files, folder, want = groups()[name]
            preview(name, files, folder, want)
    print(f"read {len(done)} drawing image(s)")
    return done


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    {"init": cmd_init, "read": cmd_read, "apply": lambda: apply()}[sys.argv[1]]()
