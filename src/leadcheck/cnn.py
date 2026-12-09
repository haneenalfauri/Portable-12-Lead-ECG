"""1-D convolutional network that classifies the raw 12-lead waveform.

The network sees all 12 leads as input channels. Because electrode swaps
change the relationship *between* leads, the first layer mixes all leads;
later layers summarise the pattern over time.
"""

from __future__ import annotations

import numpy as np


def build_cnn(n_classes: int, n_leads: int = 12, width: int = 64, dropout: float = 0.2):
    import torch.nn as nn

    def block(c_in, c_out, k):
        return nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=k // 2),
            nn.BatchNorm1d(c_out),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

    return nn.Sequential(
        block(n_leads, width, 7),
        block(width, width, 5),
        block(width, 2 * width, 5),
        block(2 * width, 2 * width, 3),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(2 * width, n_classes),
    )


def standardise(X: np.ndarray) -> np.ndarray:
    """Scale each ECG by its own overall standard deviation (keeps relations between leads)."""
    return X / (X.std(axis=(1, 2), keepdims=True) + 1e-6)


def train_cnn(X_train, y_train, X_val, y_val, n_classes: int, epochs: int = 15,
              batch_size: int = 128, lr: float = 1e-3, seed: int = 0, device: str | None = None):
    """Train with Adam; keep the weights with the best validation accuracy."""
    import copy

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_cnn(n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    train = DataLoader(TensorDataset(torch.tensor(standardise(X_train)), torch.tensor(y_train)),
                       batch_size=batch_size, shuffle=True)
    best, best_acc, history = None, -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in train:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        val_acc = float((predict_cnn(model, X_val, device=device) == y_val).mean())
        history.append({"epoch": epoch, "train_loss": total / len(y_train), "val_acc": val_acc})
        print(f"epoch {epoch:2d}  train loss {total / len(y_train):.4f}  val acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best = val_acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return model, history


def predict_cnn(model, X, batch_size: int = 512, device: str | None = None) -> np.ndarray:
    import torch

    device = device or next(model.parameters()).device
    model.eval()
    preds = []
    with torch.no_grad():
        Xs = standardise(X)
        for i in range(0, len(Xs), batch_size):
            xb = torch.tensor(Xs[i:i + batch_size]).to(device)
            preds.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds)
