"""Converts tools/notebook_src.py (cells separated by '# %%') into Soil_EdgeAI_MidTerm_Colab.ipynb."""
import os, re, nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "notebook_src.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "Soil_EdgeAI_MidTerm_Colab.ipynb"
src = open(os.path.join(ROOT, "tools", SRC), encoding="utf-8").read()
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, _, body = block.partition("\n")
    if "[markdown]" in head:
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
        cells.append(nbf.v4.new_markdown_cell(text))
    else:
        cells.append(nbf.v4.new_code_cell(body.strip()))
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
               "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = os.path.join(ROOT, OUT)
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
