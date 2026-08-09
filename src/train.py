"""
Training script for TrackNetV2 on a labeled table-tennis ball dataset.

Usage:
    python -m src.train --data_root /path/to/data --epochs 30 --batch_size 4 \
        --seq_len 3 --height 288 --width 512 --out weights/tracknet_tt.pth
"""

import os
import sys
import argparse

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.tracknet import TrackNetV2, weighted_binary_crossentropy
from src.dataset import TrackNetDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True, help="Root folder of labeled training data")
    p.add_argument("--seq_len", type=int, default=3)
    p.add_argument("--height", type=int, default=288)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--sigma", type=float, default=5.0)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pos_weight", type=float, default=100.0)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--out", type=str, default="weights/tracknet_tt.pth")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    full_dataset = TrackNetDataset(
        data_root=args.data_root,
        seq_len=args.seq_len,
        height=args.height,
        width=args.width,
        sigma=args.sigma,
    )
    print(f"Total training samples (sliding windows): {len(full_dataset)}")
    if len(full_dataset) == 0:
        raise RuntimeError(
            "No training samples found. Check --data_root layout: "
            "data_root/<match>/frames/*.jpg + data_root/<match>/labels.csv"
        )

    val_size = max(1, int(len(full_dataset) * args.val_split))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    device = torch.device(args.device)
    model = TrackNetV2(seq_len=args.seq_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]")
        for imgs, heatmaps in pbar:
            imgs, heatmaps = imgs.to(device), heatmaps.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss = weighted_binary_crossentropy(preds, heatmaps, pos_weight=args.pos_weight)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            pbar.set_postfix(loss=loss.item())
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, heatmaps in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]"):
                imgs, heatmaps = imgs.to(device), heatmaps.to(device)
                preds = model(imgs)
                loss = weighted_binary_crossentropy(preds, heatmaps, pos_weight=args.pos_weight)
                val_loss += loss.item() * imgs.size(0)
        val_loss /= len(val_ds)

        scheduler.step(val_loss)
        print(f"Epoch {epoch}: train_loss={train_loss:.5f}  val_loss={val_loss:.5f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "seq_len": args.seq_len,
                "height": args.height,
                "width": args.width,
            }, args.out)
            print(f"  -> saved new best checkpoint to {args.out}")

    print("Training complete. Best val loss:", best_val_loss)


if __name__ == "__main__":
    main()
