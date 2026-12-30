"""PINN: potential flow plus a learned viscous correction, with the flow equations in the loss.

    python -m src.pinn --data data/flow_cases --out checkpoints/pinn

With --physics-weight 0 the same network trains on data alone.
"""
import argparse

import torch
import torch.nn as nn

from src.flow import FEATURES, node_features, potential_flow, wall_geometry
from src.flow_data import NODES, WALL_NODES, add_arguments, inputs, train

SCALE = (0.3, 0.15, 0.1)  # rough size of the correction to u, v and p


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, h):
        return h + self.net(h)


class PINN(nn.Module):
    """Each node is predicted on its own, but knows the whole airfoil shape and the flow condition."""
    kind = "pinn"
    field_nodes, wall_nodes = slice(0, NODES - WALL_NODES), slice(NODES - WALL_NODES, NODES)

    def __init__(self, width=384, blocks=6, condition=66):
        super().__init__()
        self.shape = nn.Sequential(nn.Linear(condition, 128), nn.SiLU(), nn.Linear(128, 64))
        self.first = nn.Linear(FEATURES + 64, width)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.last = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        self.register_buffer("scale", torch.tensor(SCALE))

    def forward(self, x, condition):
        code = self.shape(condition)[:, None].expand(-1, x.shape[1], -1)
        return self.last(self.blocks(self.first(torch.cat([x, code], dim=-1)))) * self.scale

    def sample(self, case, jitter=True):
        device, wall = case["xy"].device, case["wall"].nonzero()[:, 0]
        anywhere = torch.randint(len(case["xy"]), (NODES - WALL_NODES,), device=device)
        return torch.cat([anywhere, wall[torch.randint(len(wall), (WALL_NODES,), device=device)]])

    def predict(self, case, chunk=32768):
        out = []
        for idx in torch.arange(len(case["xy"]), device=case["xy"].device).split(chunk):
            x, prior = inputs(case, idx)
            out.append(prior + self(x[None], case["condition"][None])[0])
        return torch.cat(out)

    def physics(self, batch, idx, pred, condition):
        return euler_loss(self, batch, condition)


def euler_loss(model, batch, condition, points=500, step=2e-3, clear=0.02):
    """Mean squared continuity and momentum residuals outside the boundary layer.

    Derivatives are central differences of the full prediction.
    """
    shifts = condition.new_tensor([[0, 0], [step, 0], [-step, 0], [0, step], [0, -step]])
    xs, priors = [], []
    for case in batch:
        free = (case["sdf"][:, 0] > clear + step).nonzero()[:, 0]
        xy = case["xy"][free[torch.randint(len(free), (points,), device=free.device)]]
        xy = (xy[None] + shifts[:, None]).reshape(-1, 2)
        sdf, away = wall_geometry(xy, case["outline"])
        prior = potential_flow(xy, away, sdf, case["panels"], case["strength"], case["inlet"])
        xs.append(node_features(xy, sdf, away, prior))
        priors.append(prior)
    fields = (torch.stack(priors) + model(torch.stack(xs), condition)).reshape(len(batch), 5, points, 3)
    here = fields[:, 0]
    dx, dy = (fields[:, 1] - fields[:, 2]) / (2 * step), (fields[:, 3] - fields[:, 4]) / (2 * step)
    u, v = here[..., 0], here[..., 1]
    return ((dx[..., 0] + dy[..., 1]) ** 2 + (u * dx[..., 0] + v * dy[..., 0] + dx[..., 2]) ** 2
            + (u * dx[..., 1] + v * dy[..., 1] + dy[..., 2]) ** 2).mean()


def main():
    p = argparse.ArgumentParser()
    add_arguments(p)
    p.set_defaults(physics_weight=0.1)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    train(PINN(), args)


if __name__ == "__main__":
    main()
