"""Load AirfRANS cases, use the official splits, and build nearest-neighbour graphs."""
import json
import os
import random

import numpy as np
import torch

SEED = 42

# Official AirfRANS tasks: (training list, test list) in manifest.json
TASKS = {
    "full": ("full_train", "full_test"),          # unseen airfoils, same range of conditions
    "scarce": ("scarce_train", "full_test"),      # as above, fewer training cases
    "reynolds": ("reynolds_train", "reynolds_test"),  # Reynolds numbers outside training
    "aoa": ("aoa_train", "aoa_test"),             # angles of attack outside training
}


def case_names(root, task, part, n_val=80, limit=None, suffix=""):
    """Names of the train, val or test cases. Validation is held out of training."""
    with open(os.path.join(root, "manifest.json")) as f:
        manifest = json.load(f)
    available = {n.removesuffix(suffix) for n in os.listdir(root)}
    train_key, test_key = TASKS[task]
    if part == "test":
        names = [n for n in manifest[test_key] if n in available]
        return names[:limit]
    names = sorted(n for n in manifest[train_key] if n in available)
    random.Random(SEED).shuffle(names)
    names = names[:limit]
    n_val = min(n_val, len(names) // 5)
    return names[:n_val] if part == "val" else names[n_val:]


def load_cases(root, names):
    """Return a list of dicts with x, y (float32 tensors) and name.

    x: [x, y, inlet_ux, inlet_uy, sdf, dsdf/dx, dsdf/dy]    y: [ux, uy, p]
    The last two columns are used by the physics loss only, not by the network.
    """
    import airfrans as af
    from scipy.spatial import cKDTree

    cases = []
    for i, name in enumerate(names):
        sim = af.Simulation(root=root, name=name)
        # The gradient of a distance field points away from the nearest wall point.
        _, nearest = cKDTree(sim.airfoil_position).query(sim.position)
        away = sim.position - sim.airfoil_position[nearest]
        away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
        x = np.concatenate([sim.position, sim.input_velocity, sim.sdf, away], axis=1)
        y = np.concatenate([sim.velocity, sim.pressure], axis=1)
        cases.append({"x": torch.tensor(x, dtype=torch.float32),
                      "y": torch.tensor(y, dtype=torch.float32), "name": name})
        if (i + 1) % 100 == 0:
            print(f"loaded {i + 1}/{len(names)}", flush=True)
    return cases


def fit_stats(cases):
    """Mean and standard deviation from the training cases only."""
    stats = {}
    for key, columns in (("x", 5), ("y", 3)):
        values = [c[key][:, :columns].double() for c in cases]
        n = sum(len(v) for v in values)
        mean = sum(v.sum(0) for v in values) / n
        std = (sum(((v - mean) ** 2).sum(0) for v in values) / n).sqrt()
        std[std < 1e-6] = 1.0
        stats[f"{key}_mean"], stats[f"{key}_std"] = mean.float(), std.float()
    return stats


def nearest_neighbours(pos, k):
    """Indices of the k nearest nodes, shape (N, k). A node is its own first neighbour."""
    return torch.topk(torch.cdist(pos, pos), k=k, dim=1, largest=False).indices


def make_graph(case, stats, n_points=8000, k=16, generator=None):
    """Sample nodes, normalise them, and find their neighbours."""
    device = stats["x_std"].device
    n = len(case["x"])
    idx = torch.randperm(n, generator=generator)[:n_points]
    x, y = case["x"][idx].to(device), case["y"][idx].to(device)
    return {
        "x": (x[:, :5] - stats["x_mean"]) / stats["x_std"],
        "y": (y - stats["y_mean"]) / stats["y_std"],
        "neighbours": nearest_neighbours(x[:, :2], k),
        "sdf_grad": x[:, 5:7],
    }


def fixed_graphs(cases, stats, n_points=8000, k=16):
    """The same node sample every time, for validation and testing."""
    generator = torch.Generator().manual_seed(SEED)
    return [make_graph(c, stats, n_points, k, generator) for c in cases]
