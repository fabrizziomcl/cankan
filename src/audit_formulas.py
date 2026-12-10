"""Evaluate the expressions archived by the original five-function experiment."""
import csv
from pathlib import Path

import numpy as np
import sympy
import torch

from src.run import experiments


def main():
    root = Path(__file__).resolve().parents[1]
    rows = []
    for name, fn, dim, bounds, *_ in experiments:
        path = root / "src" / "experiments" / name / "formula.txt"
        row = dict(task=name, status="missing", n=0, rmse="", relative_rmse="")
        if path.exists():
            # These expressions are version-controlled research artifacts.
            expr = sympy.sympify(path.read_text().removeprefix("Discovered:").strip())
            evaluate = sympy.lambdify(sympy.symbols(f"x_1:{dim + 1}"), expr, "numpy")
            x = np.random.default_rng(20261210).uniform(*bounds, size=(8192, dim))
            y = fn(torch.from_numpy(x)).numpy().ravel()
            pred = evaluate(*x.T)
            rmse = np.sqrt(np.mean((y - pred)**2))
            row.update(status="finite" if np.isfinite(rmse) else "nonfinite",
                       n=len(x), rmse=rmse, relative_rmse=rmse / y.std())
        rows.append(row)
    with (root / "tex/data/formulas.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
