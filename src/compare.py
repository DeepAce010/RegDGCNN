"""Score every trained model on unseen test cases with the same code. Makes the tables of the paper.

    python -m src.compare --data data/flow_cases --runs checkpoints --out results/comparison

Each folder in --runs with a best.pt is one run. Potential flow and the CFD field itself are added
as references. Runs that differ only in the seed are averaged.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

from src.flow_data import case_names, inputs, lift_scores, load, mesh_residual, save_scores, score
from src.prepare import NU

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Geo-FNO"))


class PotentialFlow(torch.nn.Module):
    """No training at all."""

    def predict(self, case):
        nodes = torch.arange(len(case["xy"]), device=case["xy"].device)
        return torch.cat([inputs(case, idx)[1] for idx in nodes.split(32768)])


class Earlier(torch.nn.Module):
    """RegDGCNN and its MLP baseline, trained on physical units."""

    def __init__(self, path, device):
        super().__init__()
        from src.predict import load_model
        self.model, self.stats, self.cfg = load_model(path, device)

    def predict(self, case):
        from src.predict import predict_nodes
        speed = case["speed"].item()
        inlet = (case["inlet"] * speed).expand(len(case["xy"]), 2)
        x = torch.cat([case["xy"], inlet, case["sdf"]], dim=1).cpu().numpy()
        out = predict_nodes(self.model, x, self.stats, self.cfg["n_points"], self.cfg["k"])
        return torch.tensor(out / [speed, speed, speed ** 2], dtype=torch.float32, device=case["xy"].device)


def neuralfoil_lift(case, trip):
    """Lift from NeuralFoil, a network trained on XFOIL. The CFD is turbulent from the nose, like trip = 0.05."""
    import neuralfoil
    aoa = np.degrees(np.arctan2(*case["inlet"].tolist()[::-1]))
    outline = case["outline"].cpu().numpy()[::20].astype(float)
    result = neuralfoil.get_aero_from_coordinates(outline, alpha=aoa, Re=case["speed"].item() / NU,
                                                  model_size="xlarge", xtr_upper=trip, xtr_lower=trip)
    return float(np.ravel(result["CL"])[0])


def build(path, device):
    """Model, task and settings of a checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["args"]
    if cfg["model"] in ("regdgcnn", "mlp"):
        return Earlier(path, device), cfg
    if cfg["model"] == "pinn":
        from src.pinn import PINN as Net
    else:
        from model import GeoFNO as Net
    model = Net().to(device)
    model.load_state_dict(ckpt["weights"])
    return model, cfg


def label(cfg):
    if "physics_weight" not in cfg and cfg["model"] in ("regdgcnn", "mlp"):
        return cfg["model"]
    return " ".join([cfg["model"], "physics" if cfg.get("physics_weight") else "data only",
                     "no potential flow" if cfg.get("no_potential_flow") else ""]).strip()


def flat(summary):
    return {**{f"rmse_{k}": v for k, v in summary["rmse_percent"].items()}, "surface_p": summary["surface_p_percent"],
            **{f"r2_{k}": v for k, v in summary["r2"].items()}, "continuity": summary["residuals"][0],
            "momentum": sum(summary["residuals"][1:]), "lift_error": summary["lift_error_percent"],
            "lift_r2": summary["lift_r2"], "lift_rank": summary["lift_rank_correlation"], "seconds": summary["seconds"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = [(os.path.relpath(folder, args.runs), *build(os.path.join(folder, "best.pt"), device))
            for folder, _, files in sorted(os.walk(args.runs)) if "best.pt" in files]
    results = {}
    for task in sorted({cfg["task"] for *_, cfg in runs}):
        cases = load(args.data, case_names(args.data, task, "test", limit=args.limit, suffix=".npz"), device)
        plain = [{**c, "strength": c["strength"] * 0} for c in cases]
        reference = np.array([mesh_residual(c, c["y"]).tolist() for c in cases]).mean(0)
        results[f"{task} | CFD itself"] = [{"continuity": reference[0], "momentum": reference[1:].sum()}]
        cfd = np.array([r[-1] for r in score(PotentialFlow(), cases)[1]])
        for title, trip in (("NeuralFoil free transition", 1.0), ("NeuralFoil tripped at 5%", 0.05)):
            lift = lift_scores(np.array([neuralfoil_lift(c, trip) for c in cases]), cfd)
            results[f"{task} | {title}"] = [{"lift_error": lift["lift_error_percent"], "lift_r2": lift["lift_r2"],
                                            "lift_rank": lift["lift_rank_correlation"]}]
        for name, model, cfg in [("potential_flow", PotentialFlow(), {"model": "potential flow", "task": task}),
                                 *(r for r in runs if r[2]["task"] == task)]:
            started = time.time()
            summary, rows = score(model, plain if cfg.get("no_potential_flow") else cases)
            summary["seconds"] = (time.time() - started) / len(cases)
            title = f"{task} | {label(cfg) if len(cfg) > 2 else 'potential flow'}"
            results.setdefault(title, []).append(flat(summary))
            save_scores(os.path.join(args.out, task, name.replace(os.sep, "_")), summary, rows)
            print(title, {k: round(v, 3) for k, v in results[title][-1].items()}, flush=True)
            if cfg["model"] == "geofno":  # trained on 128 x 64, asked for finer and coarser grids
                sizes = {}
                for grid in ((64, 32), (128, 64), (192, 96), (256, 128)):
                    predict, model.predict = model.predict, lambda case, g=grid, f=model.predict: f(case, g)
                    sizes["x".join(map(str, grid))] = score(model, plain if cfg.get("no_potential_flow") else cases)[0]
                    model.predict = predict
                with open(os.path.join(args.out, task, name.replace(os.sep, "_") + "_grids.json"), "w") as f:
                    json.dump(sizes, f, indent=2)
    keys = list(dict.fromkeys(k for r in results.values() for one in r for k in one))
    with open(os.path.join(args.out, "table.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["task", "model", "seeds", *(f"{k}{s}" for k in keys for s in ("", "_sd"))])
        for title, values in results.items():
            cells = [[v[k] for v in values if k in v] for k in keys]
            out.writerow([*title.split(" | "), len(values), *(x for c in cells for x in (
                (f"{np.mean(c):.5g}", f"{np.std(c, ddof=1):.3g}" if len(c) > 1 else "") if c else ("", "")))])


if __name__ == "__main__":
    main()
