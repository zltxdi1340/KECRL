#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PY:-python}"
"$python_bin" -B check_decision.py
"$python_bin" -B make_tables.py
"$python_bin" -B decision_plot.py
sed 's/(decision.png)/(decision.pdf)/' assessment.md | pandoc --from markdown -o assessment.pdf --pdf-engine=xelatex -H style.tex \
  -V papersize=a4 -V fontsize=11pt -V 'geometry:top=2.4cm,bottom=2.35cm,left=2.35cm,right=2.35cm,headheight=16pt' \
  -V 'CJKmainfont=Noto Serif CJK SC' -V 'mainfont=TeX Gyre Pagella' -V 'sansfont=TeX Gyre Heros' \
  -V colorlinks=true -V urlcolor=jade -V linkcolor=navy
sed 's|^\\newpage$|`<w:p><w:r><w:br w:type="page"/></w:r></w:p>`{=openxml}|' assessment.md | pandoc --from markdown -o assessment.docx --metadata lang=zh-CN
