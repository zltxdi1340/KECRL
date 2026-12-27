#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
source "$root/scripts/storage_env.sh"
style="${ICML_STYLE_DIR:-$root/tmp/icml-2027-1226}"
test -s "$style/icml2027.sty" && test -s "$style/icml2027.bst" || { echo "Set ICML_STYLE_DIR to the unpacked ICML 2027 style directory."; exit 1; }
dir="$TMPDIR/paper-1227"
mkdir -p "$dir/figures"
export KECRL_TEX_FIGURES="$dir/figures"
if [[ ${1:-} != tex-only ]]; then python -B draw.py; fi
python -B publish.py
cp main.tex references.bib "$dir/"
cd "$dir"
export TEXINPUTS="$style:" BSTINPUTS="$style:"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.out || { tail -40 build.out;exit 1; }
pdfinfo main.pdf|grep -E 'Pages|File size'
rg -n 'Warning|Overfull|Underfull .vbox' main.log | head -45 || true
pdftotext -layout main.pdf proof.txt
