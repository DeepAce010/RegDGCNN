"""Stage 1: supervised training on ux, uy and p."""
import argparse

import torch

from src.training import fit, parse_args, setup, weighted_mse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="checkpoints/stage1")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    args = parse_args(p)

    device, train, val_graphs, stats, model = setup(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)

    def step(graph):
        model.train()
        optimizer.zero_grad()
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            pred = model(graph["x"], graph["neighbours"])
        loss = weighted_mse(pred.float(), graph["y"], args.loss_weights)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        return (loss.item(),)

    print("epoch seconds train_loss val_loss r2_ux r2_uy r2_p")
    fit(model, optimizer, scheduler, step, train, val_graphs, stats, args)


if __name__ == "__main__":
    main()
