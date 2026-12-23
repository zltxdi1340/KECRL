#!/bin/bash
set -eu
base="$(dirname "$0")"
pandoc "$base/report.md" --resource-path="$base" -H "$base/style.tex" --pdf-engine=xelatex -V mainfont="DejaVu Serif" -V CJKmainfont="Noto Serif CJK SC" -V geometry:margin=23mm -V papersize=a4 -V fontsize=12pt -V colorlinks=true -V linkcolor=jade -V urlcolor=jade -o "$base/report.pdf"
