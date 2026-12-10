"""Rebuild the paper's figure and table from per-seed measurements."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def write_empirical_rows(root):
    data = root / "data"
    five = pd.read_csv(data / "five_tasks.csv")
    med = five.groupby(["task", "model", "optimizer"]).median(numeric_only=True)
    rows = []
    for label, task in zip(("A", "C", "P", "H", "R"), sorted(five.task.unique()), strict=True):
        cells = [med.loc[task, model, opt] for model in ("KAN", "MLP") for opt in ("Adam", "LBFGS")]
        fields = [label, f"{cells[0].parameters:.0f}/{cells[2].parameters:.0f}"]
        fields.extend(f"{cell.nrmse:.4f}".replace(".", ",") for cell in cells)
        rows.append(" & ".join(fields) + r" \\")
    (data / "cinco_filas.tex").write_text("\n".join(rows) + "\n", encoding="utf8")

    digits = pd.read_csv(data / "mnist.csv")
    rows = []
    for model, runs in digits.sort_values("seed").groupby("model"):
        fields = [model, *(f"{value * 100:.2f}" for value in runs.accuracy),
                  f"{runs.cross_entropy.median():.3f}", f"{runs.train_seconds.median():.2f}"]
        rows.append(" & ".join(fields).replace(".", ",") + r" \\")
    (data / "mnist_filas.tex").write_text("\n".join(rows) + "\n", encoding="utf8")


def main():
    root = Path(__file__).resolve().parents[1] / "tex"
    write_empirical_rows(root)
    df = pd.read_csv(root / "data/rotation.csv")
    groups = df.groupby(["model", "optimizer", "angle_deg"])
    if len(groups) != 16 or not groups.seed.apply(lambda x: sorted(x) == list(range(1, 6))).all():
        raise ValueError("Expected 5 paired seeds in each of 16 conditions")
    models = ("KAN-20", "MLP-21", "KAN-60", "MLP-61")
    colors = ("#007978", "#8b4a18", "#007978", "#8b4a18")
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.35), sharey=True)
    for ax, opt in zip(axes, ("Adam", "LBFGS")):
        for i, (model, color) in enumerate(zip(models, colors)):
            for offset, deg, marker in [(-.14, 0, "o"), (.14, 45, "s")]:
                values = groups.get_group((model, opt, deg)).sort_values("seed").rmse_id
                ax.scatter(i + offset + np.linspace(-.05, .05, len(values)), values,
                           color=color, s=13, alpha=.45, marker=marker)
                ax.plot(i + offset, values.median(), marker="_", ms=13, color="black")
        ax.axhline(1 / np.sqrt(24), ls=":", color="#595959", lw=1)
        ax.set(yscale="log", title=opt.replace("LBFGS", "L-BFGS"),
               xticks=range(4), xticklabels=models)
        ax.grid(axis="y", alpha=.15)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("RMSE en el disco")
    for marker, label in [("o", "Original"), ("s", "Rotada 45°")]:
        axes[0].scatter([], [], marker=marker, color="#626262", label=label)
    axes[0].legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(root / "figures/rotacion.pdf", bbox_inches="tight")
    plt.close(fig)
    med = groups.median(numeric_only=True)
    lines = []
    for model in models:
        for opt in ("Adam", "LBFGS"):
            a, b = [med.loc[model, opt, angle] for angle in (0, 45)]
            fields = [model, opt.replace("LBFGS", "L-BFGS")]
            fields += [f"{value:.4f}" for value in (a.rmse_id,b.rmse_id,a.rmse_ood,b.rmse_ood)]
            fields += [f"{b.gradient_calls:.0f}", f"{b.seconds:.3f}"]
            lines.append(" & ".join(fields) + r" \\")
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Disco} & \multicolumn{2}{c}{Anillo} & \multicolumn{2}{c}{Costo a $45^\circ$}\\",
             r"Modelo & Optimizador & $0^\circ$ & $45^\circ$ & $0^\circ$ & $45^\circ$ & Grad. & s\\",
             r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]
    (root / "data/table.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
