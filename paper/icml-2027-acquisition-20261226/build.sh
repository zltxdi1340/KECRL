#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
source "$root/scripts/storage_env.sh"
style="$root/tmp/icml-2027-1226"
mkdir -p "$style"
if [ ! -f "$style/icml2027.zip" ]; then
    curl -fsSL https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip -o "$style/icml2027.zip"
fi
echo "c0e73471172b87e63511fb402efa7aa705fe485942c206648d670304a63d8f31  $style/icml2027.zip" | sha256sum -c -
unzip -qo "$style/icml2027.zip" -d "$style" '*.bst' '*.sty'
export TEXINPUTS="$style:" BSTINPUTS="$style:"
build="$style/build-acquisition"
mkdir -p "$build"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$build" main.tex
cp "$build/main.pdf" manuscript.pdf
