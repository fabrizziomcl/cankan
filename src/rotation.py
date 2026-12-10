"""Paired rotation experiment. Run from the repository root with python -m src.rotation."""
import csv
import math
from pathlib import Path
from time import perf_counter

import torch

from efficient_kan import KAN
from src.mlp import SimpleMLP


OUTPUT = Path(__file__).resolve().parents[1] / "tex" / "data" / "rotation.csv"
SEEDS = range(1, 6)
STEPS = 80


def sample_annulus(n, inner, outer, generator):
    u, v = torch.rand(2, n, generator=generator)
    radius = (inner**2 + (outer**2 - inner**2) * u).sqrt()
    angle = 2 * math.pi * v
    return radius[:, None] * torch.stack((angle.cos(), angle.sin()), dim=1)


def target(x):
    return x[:, :1].square() + 0.5 * x[:, 1:2]


def paired_data(seed, rotated):
    generator = torch.Generator().manual_seed(1000 + seed)
    rotation = torch.tensor([[1., -1.], [1., 1.]]) / math.sqrt(2)
    splits = []
    for n, lo, hi in [(256, 0, 1), (2048, 0, 1), (2048, 1, 1.4)]:
        z = sample_annulus(n, lo, hi, generator)
        splits.append((z @ rotation if rotated else z, target(z)))
    return splits


def make_model(name):
    if name == "KAN-20":
        return KAN([2, 1])
    if name == "KAN-60":
        return KAN([2, 2, 1])
    return SimpleMLP(2, {"MLP-21": 5, "MLP-61": 15}[name], 1)


def trial(seed, rotated, name, optimizer_name):
    train, interior, exterior = paired_data(seed, rotated)
    torch.manual_seed(seed)
    model = make_model(name)
    if optimizer_name == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    else:
        optimizer = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=1,
                                      history_size=10, line_search_fn="strong_wolfe")
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        optimizer.zero_grad()
        loss = (model(train[0]) - train[1]).square().mean()
        loss.backward()
        return loss

    # Save the last accepted parameter state within 80 gradients, excluding
    # the diagnostic copy from timing. Strong Wolfe may cross the boundary.
    gradient_budget = STEPS
    budget_state = None
    budget_calls = 0
    seconds = 0.0
    for _ in range(STEPS):
        start = perf_counter()
        optimizer.step(closure)
        seconds += perf_counter() - start
        if calls <= gradient_budget:
            budget_state = {key: value.clone() for key, value in model.state_dict().items()}
            budget_calls = calls
    with torch.no_grad():
        errors = [(model(x) - y).square().mean().sqrt().item()
                  for x, y in (train, interior, exterior)]
    model.load_state_dict(budget_state)
    with torch.no_grad():
        budget_rmse = (model(interior[0]) - interior[1]).square().mean().sqrt().item()
    if not all(map(math.isfinite, [*errors, budget_rmse])):
        raise ValueError(f"Nonfinite result: {seed}, {rotated}, {name}, {optimizer_name}")
    return dict(seed=seed, angle_deg=45 if rotated else 0, model=name,
                parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                optimizer=optimizer_name, steps=STEPS, gradient_calls=calls,
                seconds=seconds, budget_calls=budget_calls, rmse_id_budget=budget_rmse,
                rmse_train=errors[0], rmse_id=errors[1], rmse_ood=errors[2])


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    rows = [trial(seed, rotated, model, opt)
            for seed in SEEDS for rotated in (False, True)
            for model in ("KAN-20", "MLP-21", "KAN-60", "MLP-61")
            for opt in ("Adam", "LBFGS")]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
