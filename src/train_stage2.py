"""Stage 2: fine-tune a Stage 1 checkpoint with Euler residuals added.

Run it twice, once with --physics-weight 0. That control shows how much of
any gain comes from the physics and how much from the extra training.
"""
import argparse

import torch

from src.physics import physics_loss
from src.training import fit, parse_args, setup, weighted_mse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/stage1/best.pt")
    p.add_argument("--out", default="checkpoints/stage2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--physics-weight", type=float, default=0.001)
    p.add_argument("--sdf-min", type=float, default=0.02, help="skip nodes closer to the wall (m)")
    args = parse_args(p)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    for key in ("task", "model", "hidden", "n_points", "k", "loss_weights", "limit"):
        setattr(args, key, checkpoint["args"][key])  # same data and network as Stage 1

    device, train, val_graphs, stats, model = setup(args, checkpoint["stats"])
    model.load_state_dict(checkpoint["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    def step(graph):
        optimizer.zero_grad()
        pred, residuals = physics_loss(model, graph, stats, args.sdf_min)
        data = weighted_mse(pred, graph["y"], args.loss_weights)
        (data + args.physics_weight * residuals.sum()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return (data.item(), *residuals.tolist())

    print("epoch seconds data continuity momentum_x momentum_y val_loss r2_ux r2_uy r2_p")
    fit(model, optimizer, scheduler, step, train, val_graphs, stats, args)


if __name__ == "__main__":
    main()
