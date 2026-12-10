"""Matched numerical follow-up on all five functions in the original study."""
import csv
from pathlib import Path

import torch
from kan import KAN
from src.mlp import SimpleMLP
from src.run import experiments


def evaluate(task, seed):
    name, function, dim, bounds, width, grid, order, _ = task
    generator = torch.Generator().manual_seed(1000 + seed)
    x, xt = [torch.empty(n, dim).uniform_(*bounds, generator=generator) for n in (256, 2048)]
    y, yt = function(x), function(xt)
    mean, scale = y.mean(), y.std(unbiased=False)
    target = (y - mean) / scale
    for opt in ("Adam", "LBFGS"):
        kan = KAN(width=width, grid=grid, k=order, grid_range=bounds, seed=seed,
                  symbolic_enabled=False, save_act=False, auto_save=False)
        kan.symbolic_fun.requires_grad_(False)
        p = sum(w.numel() for w in kan.parameters() if w.requires_grad)
        # A single tanh hidden layer of width h has (dim + 2)h + 1 parameters.
        h = max(1, round((p - 1) / (dim + 2)))
        torch.manual_seed(seed)
        for architecture, model in (("KAN", kan), ("MLP", SimpleMLP(dim, h, 1))):
            optimizer = (torch.optim.Adam(model.parameters(), lr=0.01) if opt == "Adam"
                         else torch.optim.LBFGS(model.parameters(), lr=1, history_size=10,
                                                max_iter=1, line_search_fn="strong_wolfe"))
            calls = 0

            def closure():
                nonlocal calls
                calls += 1
                optimizer.zero_grad()
                loss = (model(x) - target).square().mean()
                loss.backward()
                return loss

            for _ in range(80):
                optimizer.step(closure)
            with torch.no_grad():
                error = (mean + scale * model(xt) - yt).square().mean().sqrt()
            if not error.isfinite():
                raise ValueError((name, architecture, opt, seed))
            yield dict(task=name, seed=seed, model=architecture, optimizer=opt,
                       parameters=sum(w.numel() for w in model.parameters() if w.requires_grad),
                       gradients=calls, rmse=error.item(), nrmse=(error / yt.std(unbiased=False)).item())


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    rows = [row for task in experiments for seed in (1, 2, 3) for row in evaluate(task, seed)]
    out = Path(__file__).resolve().parents[1] / "tex/data/five_tasks.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
