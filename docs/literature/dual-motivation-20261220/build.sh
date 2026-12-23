#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -B check.py
pandoc plan.md -o plan.pdf --pdf-engine=xelatex -H style.tex -V papersize=a4 -V fontsize=11pt \
-V 'geometry:top=2.35cm,bottom=2.3cm,left=2.25cm,right=2.25cm,headheight=16pt' \
-V 'CJKmainfont=Noto Serif CJK SC' -V 'mainfont=TeX Gyre Pagella' -V 'sansfont=TeX Gyre Heros' \
-V colorlinks=true -V urlcolor=jade -V linkcolor=navy
sed 's|^\\newpage$|`<w:p><w:r><w:br w:type="page"/></w:r></w:p>`{=openxml}|' plan.md | pandoc --from markdown -o plan.docx --metadata lang=zh-CN
