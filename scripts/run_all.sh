#!/bin/sh
# The whole chain, from the scans to the cards. Run from CardRemake/scripts:
#   sh run_all.sh                 every player card
#   sh run_all.sh 01,02           only cards whose code starts with these (the regular cards only)
# Settings, from the environment:
#   PY         the Python to use (default: python)
#   SCANS      the scan collection (default: D:/LotR LCG/Enhanced Proxies)
#   CARDS_OUT  where the cards go, in the collection's folders (default: D:/LotR LCG/Remade Proxies)
# Work files go to ../out (aligned scans, masks, templates, digits, font, icons); logs to ../out/_*.log.
PY=${PY:-python}
SCANS=${SCANS:-"D:/LotR LCG/Enhanced Proxies"}
export CARDS_OUT=${CARDS_OUT:-"D:/LotR LCG/Remade Proxies"}
O=../out; D=../data
set -e
mkdir -p $O
"$PY" manifest.py "$SCANS" $D > $O/_manifest.log 2>&1; head -1 $O/_manifest.log
"$PY" align.py $O > $O/_align.log 2>&1; grep -E "WEAK|CHECK" $O/_align.log || true  # scans aligned before are skipped
"$PY" art_masks.py $O > $O/_masks.log 2>&1
"$PY" templates.py $O > $O/_tpl.log 2>&1; grep -E "neutral |Traceback" $O/_tpl.log || true
"$PY" sparse_templates.py $O > $O/_sparse.log 2>&1
"$PY" digits.py $O $D > $O/_digits.log 2>&1; tail -3 $O/_digits.log
"$PY" title_font.py $O $D > $O/_font.log 2>&1; grep -v "skipped\|dropped" $O/_font.log
"$PY" icons.py $O > $O/_icons.log 2>&1
"$PY" seticons.py $O > /dev/null
"$PY" build_cards.py $O $D $1 > $O/_build.log 2>&1; tail -3 $O/_build.log
if [ -z "$1" ]; then  # the cards with a script of their own
  "$PY" contracts.py $O $D > $O/_contracts.log 2>&1; tail -1 $O/_contracts.log
  "$PY" side_quests.py $O $D > $O/_side_quests.log 2>&1; tail -1 $O/_side_quests.log
  "$PY" treasures_other.py $O $D > $O/_treasures.log 2>&1; tail -1 $O/_treasures.log
  "$PY" one_ring.py $O $D > $O/_one_ring.log 2>&1; tail -1 $O/_one_ring.log
fi
