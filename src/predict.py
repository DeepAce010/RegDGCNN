"""Predict the flow around a new airfoil from its shape, the airspeed and the angle of attack.

    python -m src.predict --airfoil 2412 --speed 60 --aoa 5 --checkpoint best.pt --out results/naca2412
    python -m src.predict --airfoil my_airfoil.dat --speed 60 --aoa 5 --checkpoint best.pt --out results/mine

There is no CFD mesh for a new shape, so nodes are placed as in the AirfRANS
mesh generator (github.com/Extrality/NACA_simulation) with its parameters.
"""
import argparse
import os

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from src.data import nearest_neighbours
from src.model import MODELS

FAR = 200.0                                   # distance to the outer boundary, chords
WALL_CELL, WAKE_CELL, NOSE_CELL = 2e-6, 1e-4, 1e-5
BOX = (-2.0, 4.0, -1.5, 1.5)                  # AirfRANS keeps this region
SPEEDS, ANGLES = (31.0, 94.0), (-5.0, 15.0)   # training range, 1 m chord


def load_airfoil(source):
    """Closed outline from the trailing edge over the top, chord 1, leading edge at 0."""
    if source.isdigit() and len(source) == 4:
        from airfrans.naca_generator import naca_generator
        digits = (int(source[0]), int(source[1]), int(source[2:]))
        return naca_generator(digits, nb_samples=2000, verbose=False)

    rows = []
    with open(source) as f:
        for line in f:
            try:
                x, y = map(float, line.replace(",", " ").split())
            except ValueError:
                continue
            rows.append((x, y))
    xy = np.array(rows)
    if len(xy) < 20 or np.hypot(*(xy[0] - xy[-1])) > 0.05 * np.ptp(xy[:, 0]):
        raise ValueError("Use Selig format: x y pairs from the trailing edge, over the top, and back.")
    nose = xy[:, 0].argmin()
    if xy[:nose + 1, 1].mean() < xy[nose:, 1].mean():
        xy, nose = xy[::-1], len(xy) - 1 - nose
    tail = (xy[0] + xy[-1]) / 2
    chord = tail - xy[nose]
    c, s = chord / np.hypot(*chord) ** 2
    xy = (xy - xy[nose]) @ np.array([[c, -s], [s, c]])
    xy[0] = xy[-1] = (1.0, 0.0)
    xy = xy[np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 1e-9]]
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    nose = xy[:, 0].argmin()
    half = (1 - np.cos(np.linspace(0, np.pi, 2001))) / 2
    fine = np.r_[t[nose] * half, t[nose] + (t[-1] - t[nose]) * half[1:]]
    return CubicSpline(t, xy)(fine)


def stretch(length, first, ratio):
    """Fractions 0..1 of a line whose cells start at `first` and grow by `ratio`."""
    n = int(np.log(1 + (ratio - 1) * length / first) / np.log(ratio))
    return (ratio ** np.arange(n + 1) - 1) / (ratio ** n - 1)


def stretch_n(length, first, n):
    """The same with the number of cells fixed."""
    if abs(first * n / length - 1) < 1e-6:
        return np.linspace(0, 1, n + 1)
    f = lambda r: first * (r ** n - 1) / (r - 1) - length
    r = brentq(f, 1 + 1e-9, 3) if first * n < length else brentq(f, 1e-3, 1 - 1e-9)
    return (r ** np.arange(n + 1) - 1) / (r ** n - 1)


def along(points, fractions):
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    return np.stack([np.interp(fractions * t[-1], t, points[:, i]) for i in (0, 1)], axis=1)


def block(wall, far, left, right, across):
    """Transfinite grid between four edges. left and right run from wall to far."""
    u = np.linspace(0, 1, len(wall))[:, None, None]
    v = across[None, :, None]
    return ((1 - v) * wall[:, None] + v * far[:, None] + (1 - u) * left[None] + u * right[None]
            - (1 - u) * (1 - v) * wall[0] - u * (1 - v) * wall[-1]
            - (1 - u) * v * far[0] - u * v * far[-1])


def mesh_nodes(outline, aoa):
    """Node positions inside BOX. The first `n_wall` of them lie on the airfoil."""
    top, nose = outline[:, 1].argmax(), outline[:, 0].argmin()
    near = np.where(np.abs(outline[:, 0] - outline[top, 0]) < 1e-2)[0]
    low = near[outline[near, 1].argmin()]
    x_top, tail = outline[top, 0], np.array([1.0, 0.0])
    across = stretch(FAR, WALL_CELL, 1.075)
    x_mid, line = FAR / 6, lambda a, b: a + across[:, None] * (np.asarray(b) - a)

    def arc(end):  # 20 degree arc from the trailing edge to the outer boundary
        end = np.asarray(end, float)
        d, mid = end - tail, (tail + end) / 2
        normal = np.array([-d[1], d[0]]) / np.hypot(*d) * np.sign(end[1])
        centre = mid + normal * np.hypot(*d) / (2 * np.tan(np.radians(10)))
        a0, a1 = (np.arctan2(*(p - centre)[::-1]) for p in (tail, end))
        a = a0 + across * (a1 - a0)
        return centre + np.hypot(*(tail - centre)) * np.stack([np.cos(a), np.sin(a)], axis=1)

    blocks, walls = [], []
    for side, front, back in ((1, outline[top:nose + 1][::-1], outline[:top + 1][::-1]),
                              (-1, outline[nose:low + 1], outline[low:])):
        length = np.hypot(*np.diff(front, axis=0).T).sum()
        s_front = stretch(length, NOSE_CELL, 1.025)
        last = (s_front[-1] - s_front[-2]) * length
        length = np.hypot(*np.diff(back, axis=0).T).sum()
        if side == 1:
            s_back = stretch(length, last, 1.001 * (1 - last / length))
            tail_cell = (s_back[-1] - s_back[-2]) * length
        else:
            ratio = (length - tail_cell) / (length - last)
            n = int(np.log(1 + (ratio - 1) * length / tail_cell) / np.log(ratio))
            s_back = stretch_n(length, last, n)
        wall_front, wall_back = along(front, s_front), along(back, s_back)

        far_cell = (x_mid - x_top) / (len(s_back) - 1)
        angle = np.pi - (1 - stretch_n(np.pi / 2 * FAR, far_cell, len(s_front) - 1)[::-1]) * np.pi / 2
        far_front = np.stack([x_top + (FAR + x_top) * np.cos(angle), side * FAR * np.sin(angle)], axis=1)
        far_back = np.stack([np.linspace(x_top, x_mid, len(s_back)), np.full(len(s_back), side * FAR)], axis=1)
        edge = line(wall_back[0], far_back[0])
        blocks.append(block(wall_front, far_front, line(wall_front[0], far_front[0]), edge, across))
        blocks.append(block(wall_back, far_back, edge, arc((x_mid, side * FAR)), across))
        walls += [wall_front, wall_back]

        rise = (FAR - 1) * np.sin(np.radians(aoa))
        s_wake = stretch(FAR - 1, tail_cell, 1.075)
        wake = tail + s_wake[:, None] * (np.array([FAR, rise]) - tail)
        s_far = stretch_n(FAR - x_mid, far_cell, len(s_wake) - 1)
        far_wake = np.stack([x_mid + s_far * (FAR - x_mid), np.full(len(s_far), side * FAR)], axis=1)
        s_out = stretch_n(FAR - side * rise, WAKE_CELL, len(across) - 1)
        out = np.stack([np.full(len(s_out), FAR), rise + s_out * (side * FAR - rise)], axis=1)
        u, v = s_wake[:, None, None], across[None, :, None]
        inner, outer = arc((x_mid, side * FAR)), out
        blocks.append((1 - v) * wake[:, None] + v * far_wake[:, None] + (1 - u) * inner[None] + u * outer[None]
                      - (1 - u) * (1 - v) * wake[0] - u * (1 - v) * wake[-1]
                      - (1 - u) * v * far_wake[0] - u * v * far_wake[-1])

    wall = np.unique(np.concatenate(walls).round(12), axis=0)
    nodes = np.unique(np.concatenate([b.reshape(-1, 2) for b in blocks]).round(12), axis=0)
    x0, x1, y0, y1 = BOX
    nodes = nodes[(nodes[:, 0] >= x0) & (nodes[:, 0] <= x1) & (nodes[:, 1] >= y0) & (nodes[:, 1] <= y1)]
    nodes = nodes[cKDTree(wall).query(nodes)[0] > WALL_CELL / 10]
    return np.concatenate([wall, nodes]), len(wall)


def wall_distance(nodes, outline):
    """Distance to the closed outline, exact to its straight segments."""
    a, b = outline[:-1], outline[1:]
    _, near = cKDTree(outline).query(nodes, k=1)
    best = np.full(len(nodes), np.inf)
    for shift in (-1, 0):
        i = (near + shift) % len(a)
        ab = b[i] - a[i]
        t = np.clip(((nodes - a[i]) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-30), 0, 1)
        best = np.minimum(best, np.hypot(*(nodes - a[i] - t[:, None] * ab).T))
    return best


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["args"]
    model = MODELS[cfg["model"]](hidden=cfg["hidden"]).to(device)
    model.load_state_dict(ckpt["weights"])
    return model.eval(), ckpt["stats"], {**cfg, "epoch": ckpt["epoch"]}


def node_inputs(nodes, outline, speed, aoa):
    """Network input [x, y, inlet_ux, inlet_uy, sdf] at every node."""
    angle = np.radians(aoa)
    inlet = np.tile([speed * np.cos(angle), speed * np.sin(angle)], (len(nodes), 1))
    return np.column_stack([nodes, inlet, wall_distance(nodes, outline)])


@torch.no_grad()
def predict_nodes(model, x, stats, n_points, k, seed=0):
    """Every node once, in random groups with the node density used in training."""
    device = stats["x_std"].device
    x = (torch.tensor(x, dtype=torch.float32, device=device) - stats["x_mean"]) / stats["x_std"]
    pos_scale = stats["x_std"][:2]
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).to(device)
    out = x.new_zeros(len(x), 3)
    for i in range(0, len(x), n_points):
        group = order[i:i + n_points]
        if len(group) < n_points:  # fill the last group with nodes already seen
            group = torch.cat([group, order[:n_points - len(group)]])
        out[group] = model(x[group], nearest_neighbours(x[group][:, :2] * pos_scale, k))
    return (out * stats["y_std"] + stats["y_mean"]).cpu().numpy()


def surface_cp(outline, wall, pressure, speed, aoa):
    """Wall nodes in order along the outline, their Cp, and lift from pressure alone."""
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(outline, axis=0).T))]
    order = np.argsort(t[cKDTree(outline[:-1]).query(wall)[1]])
    wall, cp = wall[order], pressure[order] / (0.5 * speed ** 2)
    ring, ring_cp = np.r_[wall, wall[:1]], np.r_[cp, cp[:1]]
    (dx, dy), mean = np.diff(ring, axis=0).T, (ring_cp[1:] + ring_cp[:-1]) / 2
    angle = np.radians(aoa)
    return wall, cp, (mean * dx).sum() * np.cos(angle) + (mean * dy).sum() * np.sin(angle)


def plot(path, outline, nodes, fields, wall, cp, speed, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, value, name, cmap in ((axes[0], np.hypot(fields[:, 0], fields[:, 1]) / speed, "Speed / inlet speed", "viridis"),
                                  (axes[1], fields[:, 2] / (0.5 * speed ** 2), "Pressure coefficient", "RdBu_r")):
        levels = np.linspace(0, 1.6, 65) if cmap == "viridis" else np.linspace(-1.5, 1.5, 61)
        im = ax.tricontourf(nodes[:, 0], nodes[:, 1], value, levels, cmap=cmap, extend="both")
        ax.fill(*outline.T, color="white", ec="black", lw=0.8)
        ax.set(xlim=(-0.5, 1.7), ylim=(-0.75, 0.75), aspect="equal", xlabel="x / chord", title=name)
        fig.colorbar(im, ax=ax, shrink=0.8, ticks=levels[::16] if cmap == "viridis" else levels[::20])
    axes[2].plot(wall[:, 0], cp, lw=1.2)
    axes[2].invert_yaxis()
    axes[2].set(xlabel="x / chord", title="Surface pressure coefficient")
    fig.suptitle(title)
    fig.savefig(path, dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--airfoil", required=True, help="four NACA digits, or a Selig .dat file")
    p.add_argument("--speed", type=float, required=True, help="m/s for a 1 m chord (Re = speed / 1.56e-5)")
    p.add_argument("--aoa", type=float, required=True, help="angle of attack in degrees")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True, help="output path without extension")
    args = p.parse_args()
    for value, (low, high), name in ((args.speed, SPEEDS, "speed"), (args.aoa, ANGLES, "aoa")):
        if not low <= value <= high:
            print(f"Warning: {name} {value} is outside the training range {low} to {high}.")

    model, stats, cfg = load_model(args.checkpoint)
    outline = load_airfoil(args.airfoil)
    nodes, n_wall = mesh_nodes(outline, args.aoa)
    x = node_inputs(nodes, outline, args.speed, args.aoa)
    fields = predict_nodes(model, x, stats, cfg["n_points"], cfg["k"])
    wall, cp, lift = surface_cp(outline, nodes[:n_wall], fields[:n_wall, 2], args.speed, args.aoa)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savetxt(args.out + ".csv", np.column_stack([nodes, x[:, 4], fields]), delimiter=",",
               header="x,y,wall_distance,ux,uy,p", comments="", fmt="%.6g")
    plot(args.out + ".png", outline, nodes, fields, wall, cp, args.speed,
         f"{os.path.basename(args.airfoil)}, {args.speed:g} m/s, {args.aoa:g} degrees")
    print(f"{len(nodes)} nodes, {n_wall} on the airfoil. Lift coefficient from pressure: {lift:.3f}")


if __name__ == "__main__":
    main()
