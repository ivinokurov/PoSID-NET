"""
Скрипт обучения PoSID-NET
=========================

Обучение с физическими потерями на неразмеченных и синтетических данных.
"""

import os
import sys
import argparse
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import cfg
from posid_net.model import PoSIDNet
from posid_net.losses import PoSIDLoss
from utils.dataset import create_dataloaders


def train_epoch(model, dataloader, criterion, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [train]")
    for batch in pbar:
        S0 = batch["S0"].to(device)
        Q = batch["Q"].to(device)
        U = batch["U"].to(device)

        optimizer.zero_grad()

        with autocast(enabled=cfg.train.mixed_precision):
            outputs = model(S0, Q, U)
            loss_dict = criterion(outputs, S0, Q, U)
            loss = loss_dict["loss"]

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / num_batches


def validate(model, dataloader, criterion, device, epoch):
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} [val]")
        for batch in pbar:
            S0 = batch["S0"].to(device)
            Q = batch["Q"].to(device)
            U = batch["U"].to(device)

            with autocast(enabled=cfg.train.mixed_precision):
                outputs = model(S0, Q, U)
                loss_dict = criterion(outputs, S0, Q, U)
                loss = loss_dict["loss"]

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser(description="Обучение PoSID-NET")
    parser.add_argument("--epochs", type=int, default=cfg.train.num_epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.train.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.train.learning_rate)
    parser.add_argument("--device", type=str, default=cfg.train.device)
    parser.add_argument("--seed", type=int, default=cfg.train.seed)
    parser.add_argument("--checkpoint-dir", type=str,
                        default=cfg.data.checkpoint_dir)
    parser.add_argument("--resume", type=str, default=None,
                        help="Путь к чекпоинту для продолжения обучения")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")

    model = PoSIDNet().to(device)
    print(f"Число параметров: {model.count_parameters() / 1e6:.2f} млн")

    criterion = PoSIDLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=cfg.train.weight_decay)

    if cfg.train.lr_scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
    elif cfg.train.lr_scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=0.1
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )

    scaler = GradScaler(enabled=cfg.train.mixed_precision)

    train_loader, val_loader, _, _ = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=cfg.train.num_workers,
    )

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch
        )
        val_loss = validate(model, val_loader, criterion, device, epoch)

        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

        print(f"\nЭпоха {epoch}/{args.epochs}:")
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Val loss:   {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": cfg.to_dict(),
            }, checkpoint_path)
            print(f"  → Сохранена лучшая модель: {checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= cfg.train.patience:
                print(f"  → Ранняя остановка после {epoch} эпох")
                break

    print(f"\nОбучение завершено. Лучший val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()