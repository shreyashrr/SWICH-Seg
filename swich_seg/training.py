"""Training loops for the classifier stages and the U-Net."""

import torch
import torch.nn as nn
from tqdm import tqdm

from .losses import DiceLoss


def _log(msg):
    tqdm.write(msg)


def train_classifier(model, train_loader, val_loader, optimizer, device, epochs, save_path):
    """Binary classification with BCE on logits; keeps the checkpoint with the best val accuracy."""
    criterion = nn.BCEWithLogitsLoss()
    model.to(device)
    best_acc = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in tqdm(train_loader, desc=f"train {epoch}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x).squeeze(1), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)

        model.eval()
        correct, seen = 0, 0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"val {epoch}/{epochs}", leave=False):
                x, y = x.to(device), y.to(device)
                pred = (torch.sigmoid(model(x).squeeze(1)) > 0.5).float()
                correct += (pred == y).sum().item()
                seen += len(y)
        acc = correct / max(seen, 1)
        _log(f"epoch {epoch}/{epochs}  train loss {total / max(n, 1):.4f}  val acc {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), save_path)
    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, best_acc


def train_segmenter(model, train_loader, val_loader, optimizer, device, epochs, save_path):
    """U-Net training with Dice loss; keeps the checkpoint with the lowest validation loss."""
    criterion = DiceLoss()
    model.to(device)
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in tqdm(train_loader, desc=f"train {epoch}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
            n += len(x)

        model.eval()
        val_total, val_n = 0.0, 0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"val {epoch}/{epochs}", leave=False):
                x, y = x.to(device), y.to(device)
                val_total += criterion(model(x), y).item() * len(x)
                val_n += len(x)
        val_loss = val_total / max(val_n, 1)
        _log(f"epoch {epoch}/{epochs}  train loss {total / max(n, 1):.4f}  val loss {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), save_path)
    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, best_loss
