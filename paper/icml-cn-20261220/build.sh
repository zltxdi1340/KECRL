#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -f "$scratch/manuscript.md" "$scratch/word.md"; rmdir "$scratch"' EXIT
sed 's/\.png)/.pdf)/g' manuscript.md > "$scratch/manuscript.md"
pandoc "$scratch/manuscript.md" -o manuscript.pdf --pdf-engine=xelatex -H header.tex \
 -V papersize=a4 -V fontsize=11pt -V 'geometry:top=2.45cm,bottom=2.35cm,left=2.35cm,right=2.35cm,headheight=16pt' \
 -V 'CJKmainfont=Noto Serif CJK SC' -V 'mainfont=TeX Gyre Pagella' -V 'sansfont=TeX Gyre Heros' \
 -V colorlinks=true -V urlcolor=jade -V linkcolor=navy
sed 's|^\\newpage$|`<w:p><w:r><w:br w:type="page"/></w:r></w:p>`{=openxml}|' manuscript.md > "$scratch/word.md"
pandoc "$scratch/word.md" -o manuscript.docx --metadata lang=zh-CN

pandoc morning.md -o morning.pdf --pdf-engine=xelatex -H header.tex \
 -V papersize=a4 -V fontsize=11pt -V 'geometry:top=2.45cm,bottom=2.35cm,left=2.35cm,right=2.35cm,headheight=16pt' \
 -V 'CJKmainfont=Noto Serif CJK SC' -V 'mainfont=TeX Gyre Pagella' -V 'sansfont=TeX Gyre Heros'
