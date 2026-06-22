"""Harnais d'evaluation de la Phase 2 : split temporel, metriques, test apparie.

Regles de score propres (log-loss, Brier) + hit@6, toutes comparees au PLANCHER
d'entropie de Bernoulli (~0.372) et a la reference hasard de hit@6 (~0.735).
Protocole anti-triche : split temporel (pas de shuffle) et test apparie par tirage.
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# Plancher theorique : entropie binaire de p=6/49 (en nats), cf. quiz Q3.
_P = 6 / 49
BERNOULLI_FLOOR = float(-_P * np.log(_P) - (1 - _P) * np.log(1 - _P))  # ~= 0.3722
CHANCE_HIT6 = 6 * 6 / 49                                              # ~= 0.7347

_EPS = 1e-15


def temporal_split(panel: pd.DataFrame, cutoff_year: int = 2020):
    """Split temporel (PAS de shuffle, cf. Q2). train = annee <= cutoff ; test = apres."""
    train = panel[panel["year"] <= cutoff_year].reset_index(drop=True)
    test = panel[panel["year"] > cutoff_year].reset_index(drop=True)
    print(f"train: {len(train):>7} lignes | annees {train['year'].min()}-{train['year'].max()}")
    print(f"test : {len(test):>7} lignes | annees {test['year'].min()}-{test['year'].max()}")
    return train, test


def _cell_logloss(y_true, p_pred):
    """Log-loss par cellule (base e), probas clippees pour eviter log(0) (cf. Q-C1)."""
    p = np.clip(p_pred, _EPS, 1 - _EPS)
    return -(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def log_loss(y_true, p_pred) -> float:
    """Log-loss moyenne sur toutes les cellules. A comparer a BERNOULLI_FLOOR."""
    return float(np.mean(_cell_logloss(np.asarray(y_true), np.asarray(p_pred))))


def brier(y_true, p_pred) -> float:
    """Score de Brier : moyenne (p - y)^2."""
    y_true = np.asarray(y_true, dtype=float)
    p_pred = np.asarray(p_pred, dtype=float)
    return float(np.mean((p_pred - y_true) ** 2))


def hit_at_6(test_df: pd.DataFrame, p_col: str = "p", k: int = 6) -> float:
    """Par tirage : prendre les k numeros de plus forte proba, compter ceux reellement
    tires (y=1) ; moyenne sur les tirages du test. Reference hasard = CHANCE_HIT6."""
    hits = []
    for _, g in test_df.groupby("draw_index"):
        top = g.nlargest(k, p_col)
        hits.append(int(top["y"].sum()))
    return float(np.mean(hits))


def per_draw_logloss(test_df: pd.DataFrame, p_col: str = "p") -> pd.Series:
    """Log-loss MOYENNE par tirage (une valeur par draw_index) -> base du test apparie."""
    ll = _cell_logloss(test_df["y"].to_numpy(), test_df[p_col].to_numpy())
    tmp = test_df[["draw_index"]].copy()
    tmp["_ll"] = ll
    return tmp.groupby("draw_index")["_ll"].mean()


def paired_test(loss_a: pd.Series, loss_b: pd.Series):
    """Wilcoxon signed-rank sur les pertes par-tirage appariees de deux modeles (cf. Q-C2).
    Retourne (statistique, p_value). H0 : meme distribution de pertes."""
    a, b = loss_a.align(loss_b, join="inner")      # apparie sur draw_index
    stat, p = wilcoxon(a.to_numpy(), b.to_numpy())
    return float(stat), float(p)