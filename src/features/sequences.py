"""Sequences multi-hot pour le LSTM (Phase 2.3).

A partir de la matrice multi-hot M (T, 49), on fabrique des fenetres glissantes :
X[i] = les L derniers tirages (L, 49) -> Y[i] = le tirage suivant (49,). Le split
reste TEMPOREL (sur l'annee du tirage-cible), coherent avec 2.1/2.2.
"""

import numpy as np
from src.acquisition.loader import load_draws
from src.features.build import draws_to_multihot, N_BALLS


def build_sequences(draws=None, L: int = 10):
    """Retourne X (n, L, 49) float32, Y (n, 49) float32, target_idx, target_year."""
    if draws is None:
        draws = load_draws()
    M = draws_to_multihot(draws).astype(np.float32)     # (T, 49)
    T = len(draws)
    n = T - L
    X = np.zeros((n, L, N_BALLS), dtype=np.float32)
    Y = np.zeros((n, N_BALLS), dtype=np.float32)
    for i in range(n):
        X[i] = M[i:i + L]          # fenetre passee (strictement avant la cible)
        Y[i] = M[i + L]            # tirage a predire
    target_idx = np.arange(L, T)
    target_year = draws["date"].dt.year.to_numpy()[target_idx]
    return X, Y, target_idx, target_year


def split_sequences(X, Y, target_year, cutoff_year: int = 2020):
    """Split temporel : train = annee(cible) <= cutoff ; test = apres."""
    tr = target_year <= cutoff_year
    te = target_year > cutoff_year
    print(f"train: {tr.sum():>5} sequences | test: {te.sum():>5} sequences")
    return (X[tr], Y[tr]), (X[te], Y[te])