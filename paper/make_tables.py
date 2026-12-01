"""Convert generated result tables to LaTex without hand-entering metrics."""

from pathlib import Path
import pandas as pd

source = Path("results/tables/summary.csv")
if not source.exists():
    raise SystemExit("Run src/evaluate.py first; no generated summary table exists.")
table = pd.read_csv(source)
Path("paper/results_table.tex").write_text(table.to_latex(index=False, float_format="%.4f"))
