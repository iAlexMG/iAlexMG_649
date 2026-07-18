"""Phase 2.6 — Synthèse : l'échelle complète de modèles converge vers le plancher OOS.

Lancer avec :  python -m src.models.run_phase2_synthesis

Évalue, sur la MÊME période hors-échantillon (tirages > 2020), toute l'échelle de
modèles de la Phase 2 (constante → fréquences → logistique → MLP → LSTM → cascade),
mesure le mirage in-sample des réseaux profonds, produit la figure 12 et imprime le
tableau récapitulatif. Le texte de la section 2.6 du rapport est mis à jour à la main
dans reports/phase2_ml_FR.md à partir de ces chiffres.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # garde OpenMP AVANT torch

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.acquisition.loader import load_draws
from src.features.build import build_panel
from src.features.sequences import build_sequences, split_sequences
from src.models.baselines import (
    FEATURES, predict_constant, predict_frequencies, predict_logistic,
)
from src.models.cascade import cascade_predict
from src.models.evaluation import temporal_split, log_loss, BERNOULLI_FLOOR
from src.models.mlp import train_mlp, predict_proba
from src.models.lstm import train_lstm
from src.models.plotting import make_synthesis_figure

SEED = 0
CUTOFF = 2020
FIGURE_PATH = "figures/fig12_phase2_synthese.png"


def main():
    np.random.seed(SEED)
    df = load_draws()

    # --- Modèles "panel" (constante, fréquences, logistique, MLP) ---
    panel = build_panel(df)
    train, test = temporal_split(panel, cutoff_year=CUTOFF)

    ll_const = log_loss(test["y"], predict_constant(train, test)["p"])
    ll_freq = log_loss(test["y"], predict_frequencies(train, test)["p"])
    logit, _ = predict_logistic(train, test)
    ll_logit = log_loss(test["y"], logit["p"])

    scaler = StandardScaler().fit(train[list(FEATURES)])
    Xtr = scaler.transform(train[list(FEATURES)])
    Xte = scaler.transform(test[list(FEATURES)])
    print("\n=== MLP ===")
    mlp = train_mlp(Xtr, train["y"].to_numpy(), seed=SEED)
    ll_mlp_in = log_loss(train["y"], predict_proba(mlp, Xtr))
    ll_mlp_out = log_loss(test["y"], predict_proba(mlp, Xte))

    # --- LSTM (séquences multi-hot, même période OOS) ---
    print("\n=== LSTM ===")
    X, Y, _, year = build_sequences(df, L=10)
    (Xs_tr, Ys_tr), (Xs_te, Ys_te) = split_sequences(X, Y, year, cutoff_year=CUTOFF)
    _, hist = train_lstm(Xs_tr, Ys_tr, Xs_te, Ys_te, hidden=64, epochs=50, seed=SEED)
    ll_lstm_in = hist["train"][-1]
    ll_lstm_out = hist["test"][-1]

    # --- Cascade (n-grammes), prédicteur "déficit => dû" à n=3 ---
    casc = cascade_predict(df, n=3, cutoff_year=CUTOFF)
    ll_casc = log_loss(casc["y"], casc["p"])

    ladder = [
        ("Constante 6/49", ll_const),
        ("Fréquences", ll_freq),
        ("Logistique", ll_logit),
        ("MLP", ll_mlp_out),
        ("LSTM", ll_lstm_out),
        ("Cascade (n=3)", ll_casc),
    ]
    mirage = [
        ("MLP", ll_mlp_in, ll_mlp_out),
        ("LSTM", ll_lstm_in, ll_lstm_out),
    ]

    make_synthesis_figure(ladder, mirage, FIGURE_PATH)

    print("\n" + "=" * 64)
    print(f"PHASE 2.6 — Synthèse | OOS > {CUTOFF} | plancher = {BERNOULLI_FLOOR:.4f}")
    print("=" * 64)
    print(f"{'modèle':<18}{'log-loss OOS':>14}{'écart plancher':>16}")
    for name, v in ladder:
        print(f"{name:<18}{v:>14.4f}{v - BERNOULLI_FLOOR:>+16.4f}")
    print("-" * 64)
    print("Mirage in-sample -> out-of-sample :")
    for name, lin, lout in mirage:
        print(f"  {name:<6} in {lin:.4f}  ->  out {lout:.4f}")
    print("-" * 64)
    print(f"Figure : {FIGURE_PATH}")


if __name__ == "__main__":
    main()
