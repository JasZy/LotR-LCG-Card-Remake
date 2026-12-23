"""banner_templates.py - templates for the rare encounter types that differ only in their type banner.

Usage: python banner_templates.py <out>

Ship-objectives and objective-heroes have the objective-ally frame, ship-enemies the enemy frame,
each with its own word in the bottom banner. Too few cards for a template of their own: their
template is the base layout's, with the banner's inside taken from the median of their own scans.
Writes out/encounter/templates/<base layout>_<type>.png (cards.sphere_of gives the type as sphere).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import mark_fade
from cards import CARDS, DATA, ENCOUNTER_MANIFEST, VARIANTS, file_stem

ENC = Path(sys.argv[1]) / "encounter"
FM = DATA / "frame_marks"
# number and text slots (x0, y0, x1, y1) where the variant keeps the base template: the median of
# a dozen scans keeps their digits and titles
NUMBER_AREAS = {"enemy": [(240, 420, 335, 860), (255, 190, 435, 310), (262, 1015, 418, 1197),
                          (290, 1235, 1290, 1340)],                                  # title
                "objective-ally": [(205, 400, 335, 860), (236, 1020, 440, 1188),
                                   (190, 160, 1370, 275), (290, 300, 1272, 366)]}    # title, scenario name
MARK_FADE = set()  # off: marked areas stay solid template, no fade at their edges (user, 2026-12-21)
# types whose whole frame differs from the base's (user: ship-enemies' bronze ornaments, snake vines
# and olive sides in the proxies): rects and circles (x, y, r) that keep the base template
OWN_FRAME = {"ship-enemy": {"keep": [(198, 1362, 1370, 1886),   # the ship box parchment, inside its grey border
                                     (1245, 1180, 1385, 1240)],  # set number
                            "circles": [(1313, 1095, 82)],       # set icon disc
                            "own_box": [(186, 1356, 1382, 1892)],
                            "parchment": (120, 1335, 1450, 1905)}}  # where the box's light parchment may reach  # but the parchment's tint: its own scans (user: too light)
BANNER = {"objective-ally": (505, 1912, 1060, 1982), "enemy": (505, 1903, 1005, 1987)}  # x0, y0, x1, y1


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def main():
    for variant, base in VARIANTS.items():
        scans = [ENC / "aligned" / base / f"{file_stem(e)}.png" for e in ENCOUNTER_MANIFEST
                 if CARDS[e["code"]]["type_code"] == variant and not e["errata"]]
        scans = [read(p)[..., :3] for p in scans if p.exists()]
        if not scans:
            continue
        tpl = read(ENC / "templates" / f"{base}_encounter.png")
        x0, y0, x1, y1 = BANNER[base]
        med = np.median(np.stack(scans).astype(np.float32), axis=0)
        w = np.zeros(tpl.shape[:2], np.float32)
        w[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = 1
        w = cv2.GaussianBlur(w, (0, 0), 3)[..., None]
        out = tpl.astype(np.float32)
        if variant in OWN_FRAME:  # a frame of its own: all of it from the type's median, but where that
            keep = np.zeros(tpl.shape[:2], np.float32)  # median carries text or digits (base template there)
            # (not the base's title bar: the ship's jaws reach over its ends; title_texture.py makes
            # the bar from the ship scans)
            for kx0, ky0, kx1, ky1 in OWN_FRAME[variant]["keep"] + NUMBER_AREAS.get(base, [])[:-1]:
                keep[ky0:ky1, kx0:kx1] = 1
            for cx, cy, r in OWN_FRAME[variant]["circles"]:
                cv2.circle(keep, (cx, cy), r, 1, -1)
            keep = cv2.GaussianBlur(keep, (0, 0), 3)[..., None]
            out[..., :3] = out[..., :3] * keep + med * (1 - keep)
            for bx0, by0, bx1, by1 in OWN_FRAME[variant].get("own_box", []):  # the type's own parchment:
                crops = np.stack([sc[by0:by1, bx0:bx1].astype(np.float32) for sc in scans])  # per pixel the
                lum = crops.mean(-1)                                                    # median of the
                bg = np.stack([cv2.morphologyEx(l_, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) for l_ in lum])
                ink = cv2.dilate(((bg - lum) > 18).astype(np.uint8).reshape(-1, by1 - by0, bx1 - bx0).transpose(1, 2, 0),
                                 np.ones((5, 5), np.uint8)).reshape(by1 - by0, bx1 - bx0, -1).transpose(2, 0, 1) > 0
                free = np.where(ink[..., None], np.nan, crops)                          # scans without text
                fm_ = np.nanmedian(free, 0)
                okw = ((~ink).sum(0) >= 3).astype(np.float32)  # only where 3+ scans are free of text
                fm_ = np.nan_to_num(fm_) * okw[..., None]
                base_ = out[by0:by1, bx0:bx1, :3]  # the clean base parchment, shifted to the type's tint
                # one shift for all (local marks made smudges): the scans' text-free parchment against the base's
                mid = (slice(60, -60), slice(100, -100))  # the box's middle (its edges are darker)
                per_scan = [np.median(c_[mid].reshape(-1, 3)[c_[mid].reshape(-1, 3).mean(1) > 150], 0) for c_ in crops]
                shift = np.median(per_scan, 0) - np.median(base_[mid].reshape(-1, 3), 0)
                target = np.median(per_scan, 0)
                print(f"  {variant}: parchment {np.round(target, 1)}, the base's grain only (user: its brown stains read too dark)")
                px0, py0, px1, py1 = OWN_FRAME[variant]["keep"][0]  # exactly where the base parchment is kept
                # the base's grain (the base template's own parchment, so also outside the kept
                # rectangle), over all of the ship box's parchment: only the rectangle had it, the
                # margin around it was the scans' smooth median (user: rectangular brightness jumps)
                L = cv2.cvtColor(tpl[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
                grain = (L - cv2.GaussianBlur(L, (0, 0), 4)) * 1.0 + (cv2.GaussianBlur(L, (0, 0), 4) - cv2.GaussianBlur(L, (0, 0), 40)) * 0.35
                parch = target[None, None, :] + np.clip(grain, -30, 30)[..., None]
                m8 = med.clip(0, 255).astype(np.uint8)
                light = (cv2.cvtColor(m8, cv2.COLOR_BGR2GRAY) > 150) & ((m8.max(2).astype(int) - m8.min(2)) < 45)
                area = np.zeros(tpl.shape[:2], np.uint8)
                ax0, ay0, ax1, ay1 = OWN_FRAME[variant]["parchment"]
                area[ay0:ay1, ax0:ax1] = light[ay0:ay1, ax0:ax1]
                area = cv2.morphologyEx(area, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                area = cv2.morphologyEx(area, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
                area[py0:py1, px0:px1] = 1
                w2 = cv2.GaussianBlur(area.astype(np.float32), (0, 0), 2)[..., None]
                out[..., :3] = out[..., :3] * (1 - w2) + parch * w2
        out[..., :3] = med * w + out[..., :3] * (1 - w)
        out[..., 3:] = np.maximum(out[..., 3:], w * 255)
        # hand marks for this type only (data/frame_marks/<base>_<type>.png, _art.png): marked frame
        # takes the median of the type's own scans, marked art opens the template
        fm, am = FM / f"{base}_{variant}.png", FM / f"{base}_{variant}_art.png"
        if fm.exists():
            m = cv2.imread(str(fm), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
            for x0, y0, x1, y1 in NUMBER_AREAS.get(base, []):  # the base template's cleaned slots: no ghost digits
                m[y0:y1, x0:x1] = 0
            m = cv2.GaussianBlur(m, (0, 0), 1.5)[..., None]
            out[..., :3] = med * m + out[..., :3] * (1 - m)
            out[..., 3:] = np.maximum(out[..., 3:], m * 255)
        if am.exists():
            m = cv2.GaussianBlur(cv2.imread(str(am), cv2.IMREAD_GRAYSCALE).astype(np.float32), (0, 0), 1.5)[..., None]
            out[..., 3:] = np.minimum(out[..., 3:], 255 - m)
        if fm.exists() and variant in MARK_FADE:  # the marks' straight edges against the art: soft
            out[..., 3] = mark_fade.soften(out[..., 3] / 255, cv2.imread(str(fm), cv2.IMREAD_GRAYSCALE)) * 255
        cv2.imwrite(str(ENC / "templates" / f"{base}_{variant}.png"), out.clip(0, 255).astype(np.uint8))
        print(f"{base}_{variant}: banner from {len(scans)} scans")


if __name__ == "__main__":
    import title_texture
    # the bases' title bars first: the variants take them over
    title_texture.apply(Path(sys.argv[1]), ["enemy", "treachery", "location", "objective", "objective-ally",
                                            "objective-location"])
    main()
    title_texture.apply(Path(sys.argv[1]), ["ship-enemy"])
    import final_masks; final_masks.apply()  # the hand-finished masks are the alpha, as they are
