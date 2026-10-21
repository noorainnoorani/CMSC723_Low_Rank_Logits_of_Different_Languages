"""Render REPORT.md to REPORT.pdf (pandoc via pypandoc_binary + XeLaTeX)."""
from pathlib import Path
import pypandoc

root = Path(__file__).resolve().parents[2] / "report"
pypandoc.convert_file(str(root / "REPORT.md"), "pdf", outputfile=str(root / "REPORT.pdf"),
                      extra_args=["--pdf-engine=xelatex", "-V", "mainfont=DejaVu Serif", "-V", "monofont=DejaVu Sans Mono",
                                  "-V", "geometry:margin=2cm", "-V", "fontsize=10pt", "-V", "colorlinks=true",
                                  f"--resource-path={root}"])
print("wrote", root / "REPORT.pdf")
