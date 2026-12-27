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

stats = [line.split()[1] for line in (HERE / "SHA256SUMS").read_text().splitlines()]
assert len(stats) == len(set(stats)) == 7
with ZipFile(HERE / "supplement.zip", "w", compression=ZIP_DEFLATED) as out:
    for name in stats + [
        "SHA256SUMS",
        "analyze_acquisition.py",
        "reproduce.py",
        "figures.py",
        "SUPPLEMENT.md",
    ]:
        out.write(HERE / name, name)
