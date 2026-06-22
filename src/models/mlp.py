"""MLP (PyTorch) sur features causales + importance par permutation (Phase 2.2).

Demonstration : plus de capacite (non-linearites) ne cree pas de pouvoir predictif
quand il n'y a rien a apprendre. On compare la log-loss IN-SAMPLE vs OUT-OF-SAMPLE
(le mirage du sur-apprentissage) et on mesure l'importance par permutation (~ plat).
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # garde OpenMP AVANT torch

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.features.build import build_panel
from src.models.baselines import FEATURES, predict_constant
from src.models.evaluation import (
    temporal_split, log_loss, brier, hit_at_6,
    per_draw_logloss, paired_test, BERNOULLI_FLOOR, CHANCE_HIT6,
)

SEED = 0


class MLP(nn.Module):
    """Perceptron multicouche : n_in -> 64 -> 64 -> 1 (logit)."""
    def __init__(self, n_in: int, hidden=(64, 64)):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)          # logit brut (pas de sigmoid ici)


def train_mlp(X, y, epochs=8, batch=4096, lr=1e-3, seed=SEED):
    """Entrainement BCEWithLogits (stable). Le shuffle des LIGNES (minibatch) est ok :
    ce n'est PAS le shuffle temporel interdit (qui melangerait train/test)."""
    torch.manual_seed(seed)
    model = MLP(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(np.asarray(y), dtype=torch.float32)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"  epoch {ep + 1}/{epochs}  BCE train {tot / n:.4f}")
    return model


def predict_proba(model, X):
    """Probas predites (sigmoid du logit), sans gradient."""
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def permutation_importance(model, X_test, y_test, features, n_repeats=5, seed=SEED):
    """Pour chaque feature : melange sa colonne dans le test, mesure la HAUSSE de
    log-loss OOS (degradation). ~0 = feature inutile. Retourne (base, dict importances)."""
    base = log_loss(y_test, predict_proba(model, X_test))
    rng = np.random.default_rng(seed)
    imp = {}
    for i, f in enumerate(features):
        deltas = []
        for _ in range(n_repeats):
            Xp = X_test.copy()
            rng.shuffle(Xp[:, i])                       # casse le lien feature<->cible
            deltas.append(log_loss(y_test, predict_proba(model, Xp)) - base)
        imp[f] = float(np.mean(deltas))
    return base, imp


if __name__ == "__main__":
    np.random.seed(SEED)
    panel = build_panel()
    train, test = temporal_split(panel, cutoff_year=2020)

    scaler = StandardScaler().fit(train[list(FEATURES)])     # fit TRAIN seulement
    Xtr = scaler.transform(train[list(FEATURES)])
    Xte = scaler.transform(test[list(FEATURES)])

    print("\n=== Entrainement MLP ===")
    model = train_mlp(Xtr, train["y"].to_numpy())

    p_tr = predict_proba(model, Xtr)
    p_te = predict_proba(model, Xte)

    print("\n=== Le mirage : in-sample vs out-of-sample ===")
    print(f"  log-loss IN-SAMPLE  (train) : {log_loss(train['y'], p_tr):.4f}")
    print(f"  log-loss OUT-OF-SAMPLE(test): {log_loss(test['y'], p_te):.4f}")
    print(f"  PLANCHER theorique          : {BERNOULLI_FLOOR:.4f}")

    test_p = test.copy()
    test_p["p"] = p_te
    print(f"\n  Brier OOS : {brier(test['y'], p_te):.4f}"
          f"   hit@6 OOS : {hit_at_6(test_p):.4f}  (hasard {CHANCE_HIT6:.4f})")

    print("\n=== Importance par permutation (hausse de log-loss OOS ; attendu ~0) ===")
    base, imp = permutation_importance(model, Xte, test["y"].to_numpy(), FEATURES)
    for f, d in sorted(imp.items(), key=lambda kv: -kv[1]):
        print(f"  {f:<13} {d:+.5f}")

    print("\n=== Test apparie : MLP vs constante (Wilcoxon par tirage) ===")
    const = predict_constant(train, test)
    stat, pval = paired_test(per_draw_logloss(test_p), per_draw_logloss(const))
    print(f"  statistique={stat:.1f}  p={pval:.4f}  "
          f"-> {'ecart significatif' if pval < 0.05 else 'aucun ecart significatif'}")