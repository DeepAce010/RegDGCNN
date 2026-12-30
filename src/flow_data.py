"""Loading, sampling, training and scoring shared by the PINN and the Geo-FNO."""
import copy
import csv
import json
import os
import time

import numpy as np
import torch

from src.data import case_names
from src.flow import node_features, potential_flow
from src.predict import surface_cp

NODES = 8000        # per case and step, the budget of the RegDGCNN baseline
WALL_NODES = 1000   # of these, on the airfoil
HEADER = ["case", "rmse_u", "rmse_v", "rmse_p", "surface_p", "continuity", "momentum_x", "momentum_y", "lift", "lift_cfd"]


def load(root, names, device, potential=True):
    """Cases as tensors. Without potential flow the networks start from the plain inflow."""
    cases = []
    for name in names:
        with np.load(os.path.join(root, name + ".npz")) as z:
            case = {k: torch.from_numpy(z[k]).to(device) for k in z.files}
        case["name"] = name
        if not potential:
            case["strength"] = case["strength"] * 0
        cases.append(case)
    return cases


def inputs(case, idx):
    """Features and potential flow at the chosen nodes."""
    xy, sdf, away = case["xy"][idx], case["sdf"][idx], case["away"][idx]
    prior = potential_flow(xy, away, sdf, case["panels"], case["strength"], case["inlet"])
    return node_features(xy, sdf, away, prior), prior


def relative_error(pred, true):
    """Error of each case and field as a share of the size of the CFD field."""
    return (pred - true).norm(dim=1) / true.norm(dim=1)


def grid_residual(xy, field, sdf, clear=0.02):
    """Mean squared Euler residuals [continuity, x, y] on a structured grid (..., I, J, channels).

    Central differences along both grid directions, turned into x and y with the metric terms.
    """
    along = lambda f: (f[..., 2:, 1:-1, :] - f[..., :-2, 1:-1, :]) / 2
    away = lambda f: (f[..., 1:-1, 2:, :] - f[..., 1:-1, :-2, :]) / 2
    (xi, yi), (xj, yj) = along(xy).unbind(-1), away(xy).unbind(-1)
    area = xi * yj - xj * yi
    # wake cells thinner than 0.001 chords only amplify rounding errors
    good = (sdf[..., 1:-1, 1:-1] > clear) & (torch.hypot(xj, yj) > 1e-3) & (area.abs() > 1e-9)
    area = torch.where(good, area, torch.ones_like(area))[..., None]
    fi, fj = along(field), away(field)
    dx = (fi * yj[..., None] - fj * yi[..., None]) / area
    dy = (fj * xi[..., None] - fi * xj[..., None]) / area
    u, v = field[..., 1:-1, 1:-1, 0], field[..., 1:-1, 1:-1, 1]
    r = torch.stack([dx[..., 0] + dy[..., 1], u * dx[..., 0] + v * dy[..., 0] + dx[..., 2],
                     u * dx[..., 1] + v * dy[..., 1] + dy[..., 2]], dim=-1)
    return (r[good] ** 2).mean(0)


def mesh_residual(case, field):
    """The same residuals on the original mesh, for any prediction or for the CFD field itself."""
    end = case["end"]
    last = torch.minimum(end, torch.minimum(end.roll(1), end.roll(-1)))  # stay inside on both neighbouring lines
    nodes = case["table"][:, :int(end.max()) + 1].long()
    inside = torch.arange(nodes.shape[1], device=end.device)[None] < last[:, None]
    return grid_residual(case["xy"][nodes].double(), field[nodes].double(), case["sdf"][nodes, 0] * inside)


@torch.no_grad()
def score(model, cases):
    """Errors on every mesh node, surface pressure, Euler residuals and lift. One row per case."""
    model.eval()
    rows, sums = [], torch.zeros(4, 3, dtype=torch.float64)
    for case in cases:
        true, speed = case["y"], case["speed"].item()
        pred = model.predict(case)
        rel = relative_error(pred[None], true[None])[0].tolist()
        t, p = (v.double() * v.new_tensor([speed, speed, speed ** 2]).double() for v in (true, pred))
        sums += torch.stack([((p - t) ** 2).sum(0), t.sum(0), (t ** 2).sum(0), torch.full_like(t[0], len(t))]).cpu()
        wall, aoa = case["wall"], np.degrees(np.arctan2(*case["inlet"].tolist()[::-1]))
        outline, points = case["outline"].cpu().numpy(), case["xy"][wall].cpu().numpy()
        lift = [surface_cp(outline, points, v[wall, 2].cpu().numpy(), 1.0, aoa)[2] for v in (pred, true)]
        surface = relative_error(pred[None][:, wall, 2:], true[None][:, wall, 2:]).item()
        rows.append([case["name"], *rel, surface, *mesh_residual(case, pred).tolist(), *lift])
    sse, s, ss, n = sums
    r2 = (1 - sse / (ss - s ** 2 / n)).tolist()
    values = np.array([r[1:] for r in rows])
    summary = {"cases": len(rows), "nodes": "all", "rmse_percent": dict(zip("uvp", (100 * values[:, :3].mean(0)).tolist())),
               "r2": dict(zip("uvp", r2)),
               "surface_p_percent": 100 * float(values[:, 3].mean()),
               "residuals": values[:, 4:7].mean(0).tolist(), **lift_scores(values[:, 7], values[:, 8])}
    return summary, rows


def lift_scores(lift, cfd):
    gap, rank = np.abs(lift - cfd), lambda v: np.argsort(np.argsort(v))
    return {"lift_error_percent": 100 * float(gap.mean() / np.abs(cfd).mean()), "lift_error_absolute": float(gap.mean()),
            "lift_r2": float(1 - (gap ** 2).sum() / ((cfd - cfd.mean()) ** 2).sum()),
            "lift_rank_correlation": float(np.corrcoef(rank(lift), rank(cfd))[0, 1])}


def save_scores(path, summary, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(path + ".csv", "w", newline="") as f:
        csv.writer(f).writerows([HEADER, *rows])


def add_arguments(p):
    p.add_argument("--data", required=True, help="folder written by src.prepare")
    p.add_argument("--task", default="full")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=4, help="airfoils per step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-hours", type=float, default=8.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--physics-weight", type=float, default=0.0)
    p.add_argument("--no-potential-flow", action="store_true", help="ablation: start from the plain inflow")
    p.add_argument("--final-test", action="store_true", help="score the test cases once, after training")


def train(model, args):
    """Same loop for both networks. model.sample picks the nodes, model(x, condition) predicts the correction."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    potential = not args.no_potential_flow
    cases = load(args.data, case_names_npz(args, "train"), device, potential)
    val = load(args.data, case_names_npz(args, "val"), device, potential)
    print(f"{len(cases)} training and {len(val)} validation cases, "
          f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    average = copy.deepcopy(model)
    steps = args.epochs * (len(cases) // args.batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.05)
    os.makedirs(args.out, exist_ok=True)
    started, best, step = time.time(), float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, losses, t0 = torch.randperm(len(cases)).tolist(), [], time.time()
        for k in range(0, len(order) - args.batch + 1, args.batch):
            batch = [cases[i] for i in order[k:k + args.batch]]
            idx = [model.sample(c, jitter=True) for c in batch]
            x, prior = (torch.stack(v) for v in zip(*(inputs(c, i) for c, i in zip(batch, idx))))
            true = torch.stack([c["y"][i] for c, i in zip(batch, idx)])
            condition = torch.stack([c["condition"] for c in batch])
            pred = prior + model(x, condition)
            field, wall = model.field_nodes, model.wall_nodes
            parts = [relative_error(pred[:, field], true[:, field]).mean(),
                     relative_error(pred[:, wall, 2:], true[:, wall, 2:]).mean()]
            loss = parts[0] + 0.5 * parts[1]
            if args.physics_weight:
                parts.append(model.physics(batch, idx, pred, condition))
                loss = loss + args.physics_weight * parts[-1]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            with torch.no_grad():
                decay = min(0.999, step / (step + 10))
                for a, b in zip(average.parameters(), model.parameters()):
                    a.lerp_(b, 1 - decay)
            losses.append(torch.stack(parts).detach())
        means = torch.stack(losses).mean(0).tolist()
        line = [epoch, round(time.time() - t0, 1), *(f"{m:.5f}" for m in means)]
        late = time.time() - started > args.max_hours * 3600
        if epoch % 10 == 0 or epoch == args.epochs or late:
            summary, _ = score(average, val)
            error = float(np.mean([*summary["rmse_percent"].values(), summary["lift_error_percent"]]))
            line += [f"{v:.2f}" for v in (*summary["rmse_percent"].values(), summary["lift_error_percent"])]
            if error < best:
                best = error
                line.append("*")
                torch.save({"weights": average.state_dict(), "args": {**vars(args), "model": model.kind},
                            "epoch": epoch, "val": error}, os.path.join(args.out, "best.pt"))
        with open(os.path.join(args.out, "log.csv"), "a", newline="") as f:
            csv.writer(f).writerow(line)
        print(*line, flush=True)
        if late:
            print("Time limit reached.")
            break
    if device == "cuda":
        print(f"Peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    average.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location=device)["weights"])
    save_scores(os.path.join(args.out, "val"), *score(average, val))
    if args.final_test:
        save_scores(os.path.join(args.out, "test"), *score(average, load(args.data, case_names_npz(args, "test"), device, potential)))
    return average


def case_names_npz(args, part):
    return case_names(args.data, args.task, part, limit=args.limit, suffix=".npz")
