"""hob_flavor.py - the encounter cards' flavour from Hall of Beorn's card pages.

Hall of Beorn's export lacks the flavour of most encounter cards (1423 of the 1812 scans), but its
card pages have it (<p class='flavor-text'>, user 2026-12-23). For every scanned encounter card
without flavour, its page (the export's url; cached in out/hob_pages) is read and the flavour
written to data/hob_encounter_flavor.json (code -> flavour, as the export writes it: the quote,
then "\n-Source"). cards.prepared fills an empty flavour from it.

Run: hob_flavor.py OUT DATA   (fetches only pages not cached; ~0.5 s between requests)
"""
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2])
CACHE = OUT / "hob_pages"
CACHE.mkdir(parents=True, exist_ok=True)
FLAVOR = re.compile(r"<p class='flavor-text'>(.*?)</p>", re.S)


def page(url):
    f = CACHE / (re.sub(r"[^\w.-]", "_", url.rsplit("/", 1)[-1]) + ".html")
    if not f.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (card-remake)"})
        f.write_bytes(urllib.request.urlopen(req, timeout=30).read())
        time.sleep(0.5)
    return f.read_text(encoding="utf-8", errors="replace")


def flavour(doc):
    m = FLAVOR.search(doc)
    if not m:
        return ""
    s = re.sub(r"<br\s*/?>", "\n", m.group(1))
    s = html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
    s = re.sub(r"\n\s*[\u2013\u2014-]\s*", "\n-", s)  # the source: "-The Fellowship of the Ring"
    return s


def main():
    cards = {c["code"]: c for c in json.loads((DATA / "encounter_cards.json").read_text(encoding="utf-8"))}
    manifest = json.loads((DATA / "encounter_manifest.json").read_text(encoding="utf-8"))
    dest = DATA / "hob_encounter_flavor.json"
    found = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    todo = [c for c in dict.fromkeys(e["code"] for e in manifest)
            if not cards[c].get("flavor") and c not in found and cards[c].get("url")]
    none, failed = 0, []
    for i, code in enumerate(todo):
        try:
            f = flavour(page(cards[code]["url"]))
        except Exception as ex:  # noqa: BLE001  (a page that fails is reported, the rest goes on)
            failed.append(f"{code}: {ex}")
            continue
        if f and not f.startswith("Shadow:"):  # (a page or two has the shadow text in the flavour's place)
            found[code] = f
        else:
            none += 1
        if i % 100 == 99:
            dest.write_text(json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{i + 1}/{len(todo)}", flush=True)
    dest.write_text(json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(todo)} pages read: {len(found)} flavours in {dest.name}, {none} cards without, {len(failed)} failed")
    for x in failed:
        print(" ", x)


if __name__ == "__main__":
    main()
