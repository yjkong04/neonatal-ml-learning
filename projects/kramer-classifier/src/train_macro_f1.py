"""Class-weighted trainer that selects the checkpoint by validation macro-F1.

Keeps the Run 2 architecture, split, learning rate, batch size, and 5-epoch
budget. Logs validation accuracy as well so the old selection rule can be
compared. Does not score the test set.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def class_weights_from_loader(train_loader: DataLoader, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights, normalized so they average to 1. Matches notebook 02."""
    targets = getattr(train_loader.dataset, "targets", None)
    if targets is None:
        counts = np.zeros(num_classes, dtype=np.float32)
        for _, labels in train_loader:
            for label in labels.tolist():
                counts[label] += 1
    else:
        counts = np.bincount(np.asarray(targets), minlength=num_classes).astype(np.float32)
    if np.any(counts == 0):
        raise ValueError(f"Empty class in training counts: {counts.tolist()}")
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def _run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    running_loss = 0.0
    preds_all, labels_all = [], []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            running_loss += loss.item()
            preds_all.append(outputs.argmax(1).detach().cpu().numpy())
            labels_all.append(labels.detach().cpu().numpy())
    preds = np.concatenate(preds_all)
    labels = np.concatenate(labels_all)
    return {
        "loss": running_loss / max(len(loader), 1),
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def train_select_macro_f1(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    epochs: int = 5,
    lr: float = 1e-3,
    save_path: str | Path = "best_model.pt",
    log_path: str | Path | None = None,
) -> dict:
    device = torch.device("cpu")
    print(f"Training on: {device}", flush=True)

    model = model.to(device)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "selection_metric": "val_macro_f1",
        "best_epoch_by_macro_f1": None,
        "best_epoch_by_val_acc": None,
        "best_val_macro_f1": -1.0,
        "best_val_acc": -1.0,
    }
    best_f1 = -1.0
    best_acc = -1.0
    best_acc_epoch = None

    for epoch in range(epochs):
        train_metrics = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = _run_epoch(model, val_loader, criterion, device, optimizer=None)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])

        print(
            f"Epoch {epoch + 1}/{epochs} | train_loss={train_metrics['loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )

        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best_acc_epoch = epoch + 1
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            history["best_epoch_by_macro_f1"] = epoch + 1
            history["best_val_macro_f1"] = best_f1
            torch.save(model.state_dict(), save_path)
            print(f"  saved checkpoint by val macro-F1 {best_f1:.4f} -> {save_path}", flush=True)

    history["best_epoch_by_val_acc"] = best_acc_epoch
    history["best_val_acc"] = best_acc
    history["checkpoint"] = str(save_path)
    print(
        f"Best val macro-F1: {best_f1:.4f} at epoch {history['best_epoch_by_macro_f1']} "
        f"(val-acc rule would have picked epoch {best_acc_epoch} at {best_acc:.4f})",
        flush=True,
    )
    if log_path is not None:
        Path(log_path).write_text(json.dumps(history, indent=2) + "\n")
    return history
