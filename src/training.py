"""Shared training code: arguments, loop, logging, checkpoints, resume."""
import csv
import os
import random
import time

import numpy as np
import torch

from src.data import TASKS, case_names, fit_stats, fixed_graphs, load_cases, make_graph
from src.model import MODELS


def parse_args(parser):
    p = parser
    p.add_argument("--data-root", required=True)
    p.add_argument("--task", choices=TASKS, default="full")
    p.add_argument("--model", choices=MODELS, default="regdgcnn")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-points", type=int, default=8000)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--loss-weights", type=float, nargs=3, default=(1.0, 1.0, 1.0),
                   help="weights for ux, uy and p")
    p.add_argument("--max-hours", type=float, default=11.0)
    p.add_argument("--limit", type=int, default=None, help="use only N cases, for quick tests")
    return p.parse_args()


def setup(args, stats=None):
    """Seed everything, load training and validation cases, build the model."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train = load_cases(args.data_root, case_names(args.data_root, args.task, "train", limit=args.limit))
    val = load_cases(args.data_root, case_names(args.data_root, args.task, "val", limit=args.limit))
    print(f"{args.task}: {len(train)} training and {len(val)} validation cases")
    stats = {k: v.to(device) for k, v in (stats or fit_stats(train)).items()}
    val_graphs = fixed_graphs(val, stats, args.n_points, args.k)
    model = MODELS[args.model](hidden=args.hidden).to(device)
    return device, train, val_graphs, stats, model


def weighted_mse(pred, target, weights):
    return (pred.new_tensor(weights) * (pred - target) ** 2).mean()


@torch.no_grad()
def predict(model, graphs):
    model.eval()
    return [model(g["x"], g["neighbours"]) for g in graphs]


def r2_score(pred, true):
    return (1 - ((pred - true) ** 2).sum(0) / ((true - true.mean(0)) ** 2).sum(0)).tolist()


def fit(model, optimizer, scheduler, step, train, val_graphs, stats, args):
    """Run step(graph) over new node samples of the training cases every epoch.

    Writes best.pt, last.pt and log.csv to args.out. Resumes if last.pt exists.
    """
    os.makedirs(args.out, exist_ok=True)
    last, log = os.path.join(args.out, "last.pt"), os.path.join(args.out, "log.csv")
    first, best, started = 1, float("inf"), time.time()
    true = torch.cat([g["y"] for g in val_graphs])

    if os.path.exists(last):
        state = torch.load(last, map_location=stats["x_std"].device)
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first, best = state["epoch"] + 1, state["best"]
        print(f"Resuming at epoch {first}")

    for epoch in range(first, args.epochs + 1):
        t0 = time.time()
        order = torch.randperm(len(train)).tolist()
        losses = [step(make_graph(train[i], stats, args.n_points, args.k)) for i in order]
        means = np.mean(losses, axis=0)
        scheduler.step()

        pred = torch.cat(predict(model, val_graphs))
        val = weighted_mse(pred, true, args.loss_weights).item()
        r2 = r2_score(pred, true)
        improved, best = val < best, min(val, best)
        seconds = time.time() - t0
        row = [epoch, f"{seconds:.1f}", *(f"{m:.6g}" for m in means), f"{val:.6g}",
               *(f"{r:.4f}" for r in r2)]
        with open(log, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(*row, "*" if improved else "", flush=True)

        state = {"weights": model.state_dict(), "stats": stats, "epoch": epoch,
                 "args": vars(args), "val": val}
        if improved:
            torch.save(state, os.path.join(args.out, "best.pt"))
        torch.save({**state, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "best": best}, last)

        if time.time() - started + 1.5 * seconds > args.max_hours * 3600:
            print("Time limit reached. Run again to resume.")
            break
    if torch.cuda.is_available():
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
