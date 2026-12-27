"""Bundle the anonymous LaTeX inputs from a successful local build."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
STYLE = HERE.parents[1] / "tmp/icml-2027-1226"
parts = [p for p in sorted(HERE.glob("*.tex")) if not p.name.startswith("story")]
parts.extend(HERE / name for name in ("references.bib", "effects.pdf", "readout.pdf"))
parts.extend(
    STYLE / name
    for name in (
        "algorithm.sty",
        "algorithmic.sty",
        "fancyhdr.sty",
        "icml2027.sty",
        "icml2027.bst",
    )
)
with ZipFile(HERE / "latex-source.zip", "w", compression=ZIP_DEFLATED) as out:
    for path in parts:
        out.write(path, path.name)
