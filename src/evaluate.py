"""Score a checkpoint on official test cases it never saw.

Writes one row per case: relative L2 error for ux, uy and p, and the three
Euler residuals. Use this once per finished model, not for tuning.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from src.data import TASKS, case_names, fixed_graphs, load_cases
from src.model import MODELS
from src.physics import physics_loss
from src.training import predict, r2_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", choices=TASKS, help="defaults to the training task")
    p.add_argument("--out", required=True, help="output path without extension")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg, stats = ckpt["args"], ckpt["stats"]
    model = MODELS[cfg["model"]](hidden=cfg["hidden"]).to(device)
    model.load_state_dict(ckpt["weights"])

    task = args.task or cfg["task"]
    cases = load_cases(args.data_root, case_names(args.data_root, task, "test", limit=cfg["limit"]))
    graphs = fixed_graphs(cases, stats, cfg["n_points"], cfg["k"])
    preds = predict(model, graphs)

    rows = []
    for case, graph, pred in zip(cases, graphs, preds):
        true = graph["y"] * stats["y_std"] + stats["y_mean"]
        error = (pred - graph["y"]) * stats["y_std"]
        with torch.no_grad():
            _, residuals = physics_loss(model, graph, stats)
        rows.append([case["name"], *(error.norm(dim=0) / true.norm(dim=0)).tolist(), *residuals.tolist()])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    header = ["case", "rel_l2_ux", "rel_l2_uy", "rel_l2_p", "continuity", "momentum_x", "momentum_y"]
    with open(args.out + ".csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])

    r2 = r2_score(torch.cat(preds), torch.cat([g["y"] for g in graphs]))
    values = np.array([r[1:] for r in rows])
    summary = {"task": task, "cases": len(rows), "seed": cfg["seed"], "model": cfg["model"],
               "epoch": ckpt["epoch"], "r2": dict(zip(("ux", "uy", "p"), r2)),
               "mean_over_cases": dict(zip(header[1:], values.mean(0).tolist()))}
    with open(args.out + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
