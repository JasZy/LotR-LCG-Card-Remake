# Card Remake

Rebuilds the player cards of a scanned *Lord of the Rings: The Card Game* proxy collection as clean,
uniform cards. Each card gets the art from its own scan, a frame from a clean template, the rules
text from RingsDB, and numbers, icons and title lettering averaged from all the scans.

The scans are not part of this repository and are never modified. The cards are written to a
separate folder with the same structure and file names as the scan collection.

## How it works

The scripts in `scripts/` run in this order (`run_all.sh` runs all of them):

| Step | Script | What it does |
|---|---|---|
| 1 | `manifest.py` | Matches every scan to its RingsDB card (`data/manifest.json`). |
| 2 | `align.py` | Aligns each scan to a reference card of its layout (SIFT + RANSAC). |
| 3 | `art_masks.py` | Works out per layout which pixels are frame and which are art. |
| 4 | `templates.py` | Builds a clean frame per layout and sphere: the median of the most consistent scans, with their text removed. |
| 5 | `sparse_templates.py` | Templates for spheres with too few scans (fellowship, baggins, neutral hero). |
| 6 | `digits.py` | Averages each digit per slot (cost, threat, stats) over all scans. |
| 7 | `title_font.py` | Builds the title lettering from the scanned titles (`titletype.py` sets it). |
| 8 | `icons.py`, `seticons.py` | Averages the inline text icons and each pack's set icon. |
| 9 | `build_cards.py` | Builds every hero, ally, attachment, event and boon card. |
| 10 | `contracts.py`, `side_quests.py`, `treasures_other.py`, `one_ring.py` | Card types that have their own layout and only a few scans (The One Ring has only its own). |

Shared helpers: `cards.py` (card lookup, layouts, spheres) and `lama.py` (LaMa inpainting).

`build_cards.py` also holds a list of RingsDB typos, each checked against the scans. A build stops
with a message if RingsDB fixes one of them.

## Changing card text

`data/overrides.json` replaces any RingsDB field of a card, on top of RingsDB and the typo list:

```json
{
  "01001": {"text": "<b>Action:</b> Spend 1 resource to ready Aragorn.", "threat": 10}
}
```

Only the fields given change; the rest stay as RingsDB has them. Fields are those of
`data/all_cards.json`, and the build uses these:

| Field | On the card |
|---|---|
| `name` | title |
| `is_unique` | unique symbol before the title (`true` / `false`) |
| `cost` | cost (allies, attachments, events), a string: `"3"`, `"X"`, `"-"` |
| `threat` | threat cost (heroes), a number |
| `willpower`, `attack`, `defense` | the stats down the side (heroes, allies), numbers |
| `health` | hit points (heroes, allies), a number |
| `traits` | trait line, e.g. `"Dwarf. Warrior."` |
| `text` | rules text, `\n` between paragraphs |
| `flavor` | flavour text; the source in `<cite>` is set to the right |
| `victory` | "Victory N." under the text |
| `sphere_code` | the frame template: sphere colour and icon (`leadership`, `tactics`, `spirit`, `lore`, `neutral`) |
| `illustrator` | "Illus." in the footer |
| `pack_code`, `position` | footer: set icon, copyright year, card number |

Text fields use RingsDB's markup: `<b>`, `<i>`, `<b><i>Trait</i></b>`, and icons such as
`[willpower]`, `[attack]`, `[defense]`, `[threat]`, `[leadership]`, `[spirit]`.

Limits:

- Numbers are drawn from digit images averaged over the scans (`out/digits`). There is one per
  value seen on the scans: stats 0–5, hit points 1–6 and 10, threat 0 and 3–14, ally cost 0–6 and
  `-`, event cost 0–5 and `X`, attachment cost 0–4. A value without one is copied from the card's
  scan, so it shows the printed number (the build log says "taken from the scan").
- The art always comes from the card's own scan; a different `sphere_code` changes the frame,
  not the art.
- Text that does not fit is set smaller, down to 30 px; check the size in the build log.

Rebuild one card with `python build_cards.py ../out ../data 01001`
(set `CARDS_OUT` to the cards folder), or run everything.

`OVERRIDES` (in the environment) names further override files, separated by `;`, laid on top of
`data/overrides.json`. The Ancient Mathoms cards (`ancient_mathoms.md`) are in
`data/ancient_mathoms.json`, with the second version of the four cards that have two in
`data/ancient_mathoms_b.json`. They are built into their own folder:

```sh
OVERRIDES=../data/ancient_mathoms.json CARDS_OUT="D:/LotR LCG/Remade Proxies/Ancient Mathoms" \
  python build_cards.py ../out ../data 01002,01013,...   # the codes in the file
```

## Running

Requirements: Python 3.12 with `opencv-contrib-python` 4.11, `numpy` 1.26, `Pillow`, and `IOPaint`
(for LaMa inpainting, CPU). Rules text is set in Times New Roman (`C:/Windows/Fonts`).

```sh
cd scripts
sh run_all.sh              # every player card, about 1.5 hours
sh run_all.sh 01,02        # only cards whose code starts with 01 or 02
```

Settings, read from the environment:

- `PY`: the Python to run (default `python`)
- `SCANS`: the scan collection (default `D:/LotR LCG/Enhanced Proxies`)
- `CARDS_OUT`: where the cards go (default `D:/LotR LCG/Remade Proxies`)

Work files (aligned scans, masks, templates, digits) go to `out/`, which is not in the repository.
A scan that was aligned before is not aligned again.

## Data

`data/all_cards.json` and `data/packs.json` come from the [RingsDB](https://ringsdb.com) API.
`data/manifest.json` is made by `manifest.py`. `ancient_mathoms.md` holds the Ancient Mathoms reworked card
texts; `scripts/ancient_mathoms.py` turns it into `data/ancient_mathoms.json` (see above).
