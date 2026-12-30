"""Turn AirfRANS cases into the compact form used by the PINN and the Geo-FNO.

    python -m src.prepare --data-root data/Dataset --out data/flow_cases
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import torch
from airfrans.naca_generator import naca_generator
from scipy.spatial import cKDTree

from src.flow import shape_vector, solve_panels, wall_geometry
from src.mesh import c_grid

NU = 1.56e-5
PARTS = (0, 0.125, 0.5, 0.875, 1)  # share of the grid: lower wake, lower side, upper side, upper wake


def geometry(outline, speed, aoa):
    """Everything a network needs to know about a case, without any CFD result."""
    panels, strength = solve_panels(outline)
    angle = np.radians(aoa)
    return {"outline": outline, "panels": panels, "strength": strength,
            "inlet": np.array([np.cos(angle), np.sin(angle)]), "speed": np.array(speed),
            "condition": np.r_[shape_vector(outline) * 5, aoa / 10, np.log(speed / 60)]}


def grid_index(outline, aoa, nodes):
    """Node number at every place (i, j) of the C-grid, and grid coordinates (0..1) of every node."""
    grid, first, last = c_grid(outline, aoa)
    x, y = grid[..., 0], grid[..., 1]
    inside = (x > -1.99) & (x < 3.99) & (np.abs(y) < 1.49)
    keep = np.where(inside[:, 0])[0]
    grid, inside = grid[keep[0]:keep[-1] + 1], inside[keep[0]:keep[-1] + 1]
    first, last = first - keep[0], last - keep[0]
    end = np.where(inside.all(1), inside.shape[1] - 1, inside.argmin(1) - 1)  # last node before leaving the box
    table = cKDTree(nodes).query(grid)[1].astype(np.int32)
    nose = first + np.hypot(*grid[first:last + 1, 0].T).argmin()
    marks = np.array([0, first, nose, last, len(grid) - 1])
    i, j = np.unravel_index(cKDTree(grid.reshape(-1, 2)).query(nodes)[1], grid.shape[:2])
    ab = np.stack([np.interp(i, marks, PARTS), np.minimum(j / end[i], 1)], axis=1)
    return {"table": table, "end": end, "marks": marks, "ab": ab}


def pack(arrays):
    return {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in arrays.items()}


def convert(job):
    root, out, name = job
    import airfrans as af

    torch.set_num_threads(1)
    sim = af.Simulation(root=root, name=name)
    speed, aoa, *digits = [float(v) for v in name.split("_")[2:]]
    outline = naca_generator(tuple(digits), nb_samples=2000, verbose=False)
    near = cKDTree(outline).query(sim.position)[1]
    _, away = wall_geometry(torch.tensor(sim.position), torch.tensor(outline), torch.tensor(near))
    y = np.concatenate([sim.velocity / speed, sim.pressure / speed ** 2], axis=1)
    np.savez(os.path.join(out, name + ".npz"),
             **pack({"xy": sim.position, "sdf": sim.sdf, "away": away.numpy(), "y": y, "wall": sim.surface,
                     **geometry(outline, speed, aoa), **grid_index(outline, aoa, sim.position)}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with open(os.path.join(args.data_root, "manifest.json")) as f:
        manifest = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    names = sorted({n for part in manifest.values() for n in part
                    if os.path.isdir(os.path.join(args.data_root, n))})
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(convert, [(args.data_root, args.out, n) for n in names]), 1):
            if i % 100 == 0:
                print(f"{i} of {len(names)}", flush=True)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({k: [n for n in v if n in set(names)] for k, v in manifest.items()}, f)
    print(f"{len(names)} cases ready")


if __name__ == "__main__":
    main()
