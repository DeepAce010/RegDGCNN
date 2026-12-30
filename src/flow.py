"""Inputs shared by the PINN and the Geo-FNO.

The potential flow around the airfoil comes from a linear vortex panel method.
Both networks receive it and only learn the correction that viscosity adds.
Lengths are in chords, velocities in units of the inlet speed U, pressure is p / U^2.
"""
import numpy as np
import torch

STATIONS = (1 - np.cos(np.linspace(0, np.pi, 34)[1:-1])) / 2  # where the shape is measured
FEATURES = 12


def panel_velocity(xy, a, b, first, second):
    """Velocity at xy (..., N, 2) of vortex panels a -> b (..., P, 2) with linear strength."""
    d = b - a
    length = d.norm(dim=-1).clamp_min(1e-12)
    t = d / length[..., None]
    r = xy[..., :, None, :] - a[..., None, :, :]
    t_, length_ = t[..., None, :, :], length[..., None, :]
    x = (r * t_).sum(-1)
    z = r[..., 1] * t_[..., 0] - r[..., 0] * t_[..., 1]
    beta = torch.atan2(z, x - length_) - torch.atan2(z, x)
    log = 0.5 * torch.log((x ** 2 + z ** 2).clamp_min(1e-20) / ((x - length_) ** 2 + z ** 2).clamp_min(1e-20))
    slope = (x * beta - z * log) / length_, (x * log - length_ + z * beta) / length_
    s1, s2 = first[..., None, :], second[..., None, :]
    along = -(s1 * (beta - slope[0]) + s2 * slope[0]) / (2 * np.pi)
    across = (s1 * (log - slope[1]) + s2 * slope[1]) / (2 * np.pi)
    return torch.stack([(along * t_[..., 0] - across * t_[..., 1]).sum(-1),
                        (along * t_[..., 1] + across * t_[..., 0]).sum(-1)], dim=-1)


def solve_panels(outline):
    """Panel nodes (201, 2) and their strength (2, 201) for unit inflow along x and along y."""
    nodes = torch.tensor(outline[:: (len(outline) - 1) // 200], dtype=torch.float64)
    n = len(nodes) - 1
    a, b = nodes[:-1], nodes[1:]
    t = (b - a) / (b - a).norm(dim=-1, keepdim=True)
    normal = torch.stack([t[:, 1], -t[:, 0]], dim=-1)   # points out of the airfoil
    middle = (a + b) / 2 + 1e-9 * normal
    matrix = torch.zeros(n + 1, n + 1, dtype=torch.float64)
    one = torch.eye(n + 1, dtype=torch.float64)
    velocity = panel_velocity(middle.expand(n + 1, -1, -1), a.expand(n + 1, -1, -1), b.expand(n + 1, -1, -1),
                              one[:, :-1], one[:, 1:])
    matrix[:n] = (velocity * normal).sum(-1).T
    matrix[n, 0] = matrix[n, n] = 1                       # Kutta condition
    right = torch.zeros(n + 1, 2, dtype=torch.float64)
    right[:n] = -normal
    return nodes.numpy(), torch.linalg.solve(matrix, right).T.numpy()


def shape_vector(outline):
    """Upper and lower surface height at fixed stations: 64 numbers that describe the airfoil."""
    nose = outline[:, 0].argmin()
    top, bottom = outline[:nose + 1][::-1], outline[nose:]
    return np.concatenate([np.interp(STATIONS, side[:, 0], side[:, 1]) for side in (top, bottom)])


def potential_flow(xy, wall_dir, sdf, panels, strength, inlet):
    """[u, v, p] / [U, U, U^2] of the potential flow, evaluated just outside the wall."""
    xy = xy + wall_dir * (2e-4 - sdf).clamp_min(0)
    gamma = (strength * inlet[..., None]).sum(-2)
    v = panel_velocity(xy, panels[..., :-1, :], panels[..., 1:, :], gamma[..., :-1], gamma[..., 1:])
    v = v + inlet[..., None, :]
    speed2 = (v ** 2).sum(-1, keepdim=True)
    limit = (16 / speed2.clamp_min(1e-9)).sqrt().clamp_max(1)  # the sharp tail has a singular point
    return torch.cat([v * limit, 0.5 * (1 - speed2 * limit ** 2)], dim=-1)


def node_features(xy, sdf, wall_dir, prior):
    """What a network sees at a node."""
    tail = xy - xy.new_tensor([1.0, 0.0])
    return torch.cat([xy, sdf, torch.log10(sdf + 1e-6) / 3 + 1, wall_dir * torch.exp(-sdf), prior,
                      torch.exp(-20 * xy.norm(dim=-1, keepdim=True)), torch.exp(-20 * tail.norm(dim=-1, keepdim=True)),
                      torch.tanh(5 * tail[..., :1])], dim=-1)


def wall_geometry(xy, outline, near=None):
    """Distance to the airfoil (N, 1) and the unit direction away from it (N, 2)."""
    if near is None:
        near = torch.cdist(xy, outline).argmin(-1)
    best, foot = None, None
    for shift in (-1, 0):
        i = (near + shift) % (len(outline) - 1)
        a, ab = outline[i], outline[i + 1] - outline[i]
        t = (((xy - a) * ab).sum(-1) / (ab ** 2).sum(-1).clamp_min(1e-30)).clamp(0, 1)
        point = a + t[:, None] * ab
        d = (xy - point).norm(dim=-1)
        closer = d < best if best is not None else torch.ones_like(d, dtype=torch.bool)
        foot = point if foot is None else torch.where(closer[:, None], point, foot)
        best = d if best is None else torch.minimum(d, best)
    tangent = outline[(near + 1) % (len(outline) - 1)] - outline[(near - 1) % (len(outline) - 1)]
    normal = torch.stack([tangent[:, 1], -tangent[:, 0]], dim=-1)
    normal = normal / normal.norm(dim=-1, keepdim=True)
    away = torch.where(best[:, None] < 1e-4, normal, (xy - foot) / best[:, None].clamp_min(1e-12))
    return best[:, None], away
