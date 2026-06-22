"""Trois baselines de la Phase 2.1 : constant 6/49, frequences apprises, logistique.

Chaque fonction prend (train, test) et renvoie le test augmente d'une colonne 'p'
(proba predite par cellule). Garde-fous : frequences et scaler appris sur le TRAIN
seulement (cf. quiz Q4). Le coefficient logistique 'gap' doit ressortir ~ 0 (Q-B1).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.features.build import build_panel
from src.models.evaluation import (
    temporal_split, log_loss, brier, hit_at_6,
    per_draw_logloss, paired_test,
    BERNOULLI_FLOOR, CHANCE_HIT6,
)

FEATURES = ("gap", "streak", "rollfreq", "cumfreq", "number_value")


def predict_constant(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Le plancher incarne : p = 6/49 pour chaque cellule."""
    out = test.copy()
    out["p"] = 6 / 49
    return out


def predict_frequencies(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """p[j] = frequence relative de j APPRISE sur le train (par numero)."""
    freq = train.groupby("number")["y"].mean()      # ~6/49 pour chaque numero
    out = test.copy()
    out["p"] = out["number"].map(freq).to_numpy()
    return out


def predict_logistic(train: pd.DataFrame, test: pd.DataFrame, features=FEATURES):
    """Regression logistique sur features causales normalisees (scaler fit sur TRAIN).
    Retourne (test_avec_p, coefs) ou coefs est un dict feature -> coefficient."""
    scaler = StandardScaler().fit(train[list(features)])     # fit TRAIN seulement (Q4)
    X_train = scaler.transform(train[list(features)])
    X_test = scaler.transform(test[list(features)])

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, train["y"])

    out = test.copy()
    out["p"] = clf.predict_proba(X_test)[:, 1]
    coefs = dict(zip(features, clf.coef_[0]))
    return out, coefs


def _metrics_row(name: str, test_df: pd.DataFrame) -> dict:
    return {
        "modele": name,
        "log_loss": log_loss(test_df["y"], test_df["p"]),
        "brier": brier(test_df["y"], test_df["p"]),
        "hit@6": hit_at_6(test_df),
    }


if __name__ == "__main__":
    panel = build_panel()
    train, test = temporal_split(panel, cutoff_year=2020)

    const = predict_constant(train, test)
    freqs = predict_frequencies(train, test)
    logit, coefs = predict_logistic(train, test)

    rows = [
        _metrics_row("constant 6/49", const),
        _metrics_row("frequences", freqs),
        _metrics_row("logistique", logit),
        {"modele": "PLANCHER", "log_loss": BERNOULLI_FLOOR,
         "brier": np.nan, "hit@6": CHANCE_HIT6},
    ]
    table = pd.DataFrame(rows).set_index("modele")
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print("\n=== Metriques hors-echantillon (test > 2020) ===")
    print(table)

    print("\n=== Coefficients logistiques (attendu : gap ~ 0, cf. Q-B1) ===")
    for f, c in coefs.items():
        print(f"  {f:<13} {c:+.4f}")

    print("\n=== Test apparie : logistique vs constante (Wilcoxon par tirage) ===")
    stat, pval = paired_test(per_draw_logloss(logit), per_draw_logloss(const))
    print(f"  statistique={stat:.1f}  p={pval:.4f}  "
          f"-> {'ecart significatif' if pval < 0.05 else 'aucun ecart significatif'}")