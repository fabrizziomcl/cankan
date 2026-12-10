"""Evaluate the two historical symbolic expressions along diagnostic slices."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy


ROOT = Path(__file__).resolve().parents[1]


def formula(task):
    path = ROOT / "src/experiments" / task / "formula.txt"
    expr = sympy.sympify(path.read_text().removeprefix("Discovered:").strip())
    return sympy.lambdify(sympy.symbols("x_1 x_2"), expr, "numpy")


def main():
    product = formula("3_Multiplication_Structural")
    banana = formula("5_Rosenbrock_Valley")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), constrained_layout=True)
    x = np.linspace(-2, 2, 401)
    u = np.linspace(-np.sqrt(2), np.sqrt(2), 401)
    for ax, t, true, pred, title in [
        (axes[0], x, x**2, product(x, x),
         r"Producto sobre $x_2=x_1$"),
        (axes[1], u, (1-u)**2,
         banana(u, u**2), r"Rosenbrock sobre $x_2=x_1^2$"),
    ]:
        ax.plot(t, true, color="#1d6462", label="Objetivo")
        ax.plot(t, pred, "--", color="#a64221", label="Fórmula archivada")
        ax.set(title=title, xlabel=r"$x_1$", ylabel="Salida")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(ROOT / "tex/figures/cortes.pdf")
    print("Fórmula de Rosenbrock en (1,1):", banana(1,1))
    print("RMSE sobre el valle:", np.sqrt(np.mean((banana(u,u**2)-(1-u)**2)**2)))


if __name__ == "__main__":
    main()
