"""LSTM sur sequences multi-hot (Phase 2.3) : LA punchline.

On donne au reseau la sequence des L derniers tirages (multi-hot 49-dim) et on lui
demande de predire le multi-hot du tirage suivant. Capacite elevee => il MEMORISE le
train (log-loss in-sample qui plonge sous le plancher) mais s'EFFONDRE hors-echantillon
(OOS qui stagne au plancher 0,372). La cible reste 6/49 : irreductiblement aleatoire.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # garde OpenMP AVANT torch

import numpy as np
import torch
import torch.nn as nn

from src.features.sequences import build_sequences, split_sequences
from src.models.evaluation import (
    log_loss, _cell_logloss, BERNOULLI_FLOOR, CHANCE_HIT6,
)
from scipy.stats import wilcoxon

SEED = 0


class LSTMModel(nn.Module):
    """Sequence (L, 49) -> derniere sortie LSTM -> logits (49)."""
    def __init__(self, n_numbers: int = 49, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_numbers, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_numbers)

    def forward(self, x):
        out, _ = self.lstm(x)          # (B, L, H)
        return self.head(out[:, -1, :])  # (B, 49) logits


def hit_at_6_seq(p, Y, k: int = 6) -> float:
    """Par tirage : k numeros de plus forte proba reellement tires, moyenne."""
    top = np.argsort(-p, axis=1)[:, :k]
    return float(np.take_along_axis(Y, top, axis=1).sum(axis=1).mean())


def _proba(model, X_t):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X_t)).numpy()


def train_lstm(Xtr, Ytr, Xte, Yte, hidden=64, epochs=50, batch=64, lr=1e-3, seed=SEED):
    """Entraine et JOURNALISE log-loss train/test + hit@6 test a chaque epoch."""
    torch.manual_seed(seed)
    model = LSTMModel(Xtr.shape[2], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    Xtr_t = torch.tensor(Xtr); Ytr_t = torch.tensor(Ytr)
    Xte_t = torch.tensor(Xte)
    n = len(Xtr_t)
    hist = {"train": [], "test": [], "hit": []}

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), Ytr_t[idx])
            loss.backward()
            opt.step()

        p_tr = _proba(model, Xtr_t)
        p_te = _proba(model, Xte_t)
        ll_tr = log_loss(Ytr.ravel(), p_tr.ravel())
        ll_te = log_loss(Yte.ravel(), p_te.ravel())
        hit_te = hit_at_6_seq(p_te, Yte)
        hist["train"].append(ll_tr); hist["test"].append(ll_te); hist["hit"].append(hit_te)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  epoch {ep + 1:>2}/{epochs}  train {ll_tr:.4f}  test {ll_te:.4f}  "
                  f"hit@6 {hit_te:.3f}")
    return model, hist


if __name__ == "__main__":
    np.random.seed(SEED)
    X, Y, _, year = build_sequences(L=10)
    (Xtr, Ytr), (Xte, Yte) = split_sequences(X, Y, year, cutoff_year=2020)

    print("\n=== Entrainement LSTM (le mirage) ===")
    model, hist = train_lstm(Xtr, Ytr, Xte, Yte, hidden=64, epochs=50)

    p_te = _proba(model, torch.tensor(Xte))
    print("\n=== Bilan hors-echantillon ===")
    print(f"  log-loss train (final) : {hist['train'][-1]:.4f}  (sous le plancher = memorisation)")
    print(f"  log-loss test  (final) : {hist['test'][-1]:.4f}")
    print(f"  PLANCHER               : {BERNOULLI_FLOOR:.4f}")
    print(f"  hit@6 test : {hist['hit'][-1]:.3f}  (hasard {CHANCE_HIT6:.3f})")

    # test apparie LSTM vs constante 6/49, par tirage (OOS)
    ll_lstm = _cell_logloss(Yte, p_te).mean(axis=1)
    p_const = np.full_like(Yte, 6 / 49)
    ll_const = _cell_logloss(Yte, p_const).mean(axis=1)
    stat, pval = wilcoxon(ll_lstm, ll_const)
    sign = "LSTM meilleur" if ll_lstm.mean() < ll_const.mean() else "LSTM PIRE"
    print(f"\n=== Test apparie LSTM vs constante (OOS) ===")
    print(f"  moyenne LSTM {ll_lstm.mean():.4f} vs constante {ll_const.mean():.4f}  ->  {sign}")
    print(f"  Wilcoxon p={pval:.4f}  "
          f"({'significatif' if pval < 0.05 else 'non significatif'})")