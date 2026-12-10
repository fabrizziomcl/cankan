"""Paired MNIST comparison with a fixed class-balanced training budget."""
import csv
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torchvision.datasets import MNIST
from efficient_kan import KAN


def main():
    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(2)
    folder = os.environ.get("MNIST_ROOT", str(root / "data"))
    train = MNIST(folder, train=True, download=True)
    test = MNIST(folder, train=False, download=True)
    rows = []
    for seed in (1, 2, 3):
        rng = torch.Generator().manual_seed(1000 + seed)
        ids = []
        for label in range(10):
            pool = torch.where(train.targets == label)[0]
            ids.append(pool[torch.randperm(len(pool), generator=rng)[:500]])
        ids = torch.cat(ids)
        orders = [ids[torch.randperm(len(ids), generator=rng)] for _ in range(3)]
        for name in ("KAN", "MLP"):
            torch.manual_seed(seed)
            model = (KAN([784, 8, 10]) if name == "KAN" else
                     nn.Sequential(nn.Linear(784, 80), nn.Tanh(), nn.Linear(80, 10)))
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.8)
            loss_fn = nn.CrossEntropyLoss()
            start = perf_counter()
            for order in orders:
                for batch in order.split(64):
                    inputs = train.data[batch].flatten(1).float().div_(127.5).sub_(1)
                    opt.zero_grad()
                    loss_fn(model(inputs), train.targets[batch]).backward()
                    opt.step()
                sched.step()
            seconds = perf_counter() - start
            correct, nll = 0, 0.
            model.eval()
            with torch.no_grad():
                for images, labels in zip(test.data.split(128), test.targets.split(128)):
                    scores = model(images.flatten(1).float().div_(127.5).sub_(1))
                    correct += (scores.argmax(1) == labels).sum().item()
                    nll += loss_fn(scores, labels).item() * len(labels)
            rows.append(dict(seed=seed, model=name, parameters=sum(p.numel() for p in model.parameters()),
                             n_train=len(ids), n_test=len(test), epochs=3, accuracy=correct/len(test),
                             cross_entropy=nll/len(test), train_seconds=seconds))
            print(rows[-1], flush=True)
    with (root / "tex/data/mnist.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
