"""
Deep-learning models in PyTorch: 1D-CNN, LSTM and hybrid CNN-LSTM.

Each flow record is a vector of k selected features. It is treated as a
1-D sequence of length k with one channel, so that
  * the CNN learns local patterns between neighbouring features (spatial),
  * the LSTM reads the features in order and keeps a memory (temporal),
  * the CNN-LSTM first extracts local patterns with convolutions and then
    models them as a sequence with an LSTM.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class CNN(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_classes),
        )

    def forward(self, x):                      # x: (batch, features)
        return self.net(x.unsqueeze(1))        # -> (batch, 1, features)


class LSTM(nn.Module):
    def __init__(self, n_features, n_classes, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, n_classes))

    def forward(self, x):
        out, _ = self.lstm(x.unsqueeze(-1))    # (batch, features, 1)
        return self.head(out[:, -1, :])        # last time step


class CNNLSTM(nn.Module):
    def __init__(self, n_features, n_classes, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, n_classes))

    def forward(self, x):
        z = self.conv(x.unsqueeze(1))          # (batch, 64, features/2)
        out, _ = self.lstm(z.transpose(1, 2))  # (batch, steps, 64)
        return self.head(out[:, -1, :])


ARCHS = {"cnn": CNN, "lstm": LSTM, "cnnlstm": CNNLSTM}


class TorchClassifier:
    """Small scikit-learn-style wrapper so DL models work like the ML ones."""

    def __init__(self, arch, epochs=20, batch_size=512, lr=1e-3, patience=4, seed=42):
        self.arch, self.epochs, self.bs, self.lr = arch, epochs, batch_size, lr
        self.patience, self.seed = patience, seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X, y, X_val, y_val):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        n_classes = int(max(y.max(), y_val.max())) + 1
        self.model = ARCHS[self.arch](X.shape[1], n_classes).to(self.device)

        # class weights so rare attack types still count
        counts = np.bincount(y, minlength=n_classes).astype(np.float32)
        w = counts.sum() / (n_classes * np.maximum(counts, 1))
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=self.device))
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        train = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long()),
                           batch_size=self.bs, shuffle=True)
        best, best_state, wait = np.inf, None, 0
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            self.model.train()
            total = 0.0
            for xb, yb in train:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.model(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
            val_loss = self._loss(X_val, y_val, loss_fn)
            print(f"  epoch {epoch:2d}  train loss {total / len(X):.4f}  "
                  f"val loss {val_loss:.4f}  ({time.time() - t0:.1f}s)")
            if val_loss < best - 1e-4:
                best, best_state, wait = val_loss, copy.deepcopy(self.model.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    print("  early stopping")
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _logits(self, X):
        self.model.eval()
        out = []
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(X[i:i + 4096]).to(self.device)
            out.append(self.model(xb).cpu())
        return torch.cat(out)

    def _loss(self, X, y, loss_fn):
        logits = self._logits(X).to(self.device)
        return loss_fn(logits, torch.from_numpy(y).long().to(self.device)).item()

    def predict(self, X):
        return self._logits(X).argmax(1).numpy()

    def save(self, path):
        torch.save(self.model.state_dict(), path)
