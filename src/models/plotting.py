"""Figures 'manuel scientifique' de la Phase 2 (modeles ML/DL).

Figure 8 — MLP & importance par permutation : le reseau rejoint le plancher
in-sample comme out-of-sample, et aucune feature ne porte de signal.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # garde OpenMP AVANT torch

import textwrap
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from src.features.build import build_panel
from src.models.baselines import FEATURES, predict_constant
from src.models.evaluation import (
    temporal_split, log_loss, hit_at_6, BERNOULLI_FLOOR, CHANCE_HIT6,
)
from src.models.mlp import train_mlp, predict_proba, permutation_importance


def make_mlp_figure(df=None, save_path="figures/fig08_phase2_mlp.png",
                    cutoff_year=2020, seed=0):
    """Page 'manuel' de la Phase 2.2 : importance par permutation (8a) + log-loss
    in-sample/out-of-sample vs plancher (8b)."""

    # --- pipeline (identique a src/models/mlp.py) ---
    panel = build_panel(df)
    train, test = temporal_split(panel, cutoff_year)
    scaler = StandardScaler().fit(train[list(FEATURES)])
    Xtr = scaler.transform(train[list(FEATURES)])
    Xte = scaler.transform(test[list(FEATURES)])
    model = train_mlp(Xtr, train["y"].to_numpy(), seed=seed)

    ll_in = log_loss(train["y"], predict_proba(model, Xtr))
    p_te = predict_proba(model, Xte)
    ll_out = log_loss(test["y"], p_te)
    test_p = test.copy(); test_p["p"] = p_te
    hit = hit_at_6(test_p)
    _, imp = permutation_importance(model, Xte, test["y"].to_numpy(), FEATURES)
    ll_const = log_loss(test["y"], predict_constant(train, test)["p"])

    feats = sorted(imp, key=lambda f: imp[f])         # croissant pour le barh
    vals = [imp[f] for f in feats]
    top_imp = max(imp.values())

    sections = [
        ("Hypothèse",
         "Un perceptron multicouche est un approximateur universel : il a bien plus de capacité "
         "qu'une régression logistique. S'il existait le moindre signal exploitable dans les "
         "features causales, ce réseau non-linéaire devrait le capter et passer sous le plancher "
         f"d'entropie de Bernoulli (≈ {BERNOULLI_FLOOR:.3f} nat). Sous l'hypothèse d'un tirage "
         "aléatoire, il doit au contraire y rester collé — in-sample comme out-of-sample."),
        ("Démarche",
         "On entraîne un MLP (deux couches de 64 neurones) sur les cinq features normalisées "
         "(apprises sur le train, tirages ≤ 2020), puis on compare sa log-loss in-sample et "
         "out-of-sample au plancher (Figure 8b). On mesure enfin l'importance par permutation : "
         "on mélange chaque feature dans le jeu de test, une à la fois, et on relève la "
         "dégradation de la log-loss hors-échantillon (Figure 8a)."),
        ("Résultats",
         f"In-sample {ll_in:.4f}, out-of-sample {ll_out:.4f} : les deux sont indiscernables du "
         f"plancher {BERNOULLI_FLOOR:.4f}, et la constante 6/49 fait aussi bien ({ll_const:.4f}). "
         f"Aucune feature ne porte de signal : la plus « importante » ne dégrade la log-loss que "
         f"de {top_imp:+.4f} nat. La métrique hit@6 ({hit:.3f}) reste sous le hasard "
         f"({CHANCE_HIT6:.3f})."),
        ("Conclusion",
         "Ajouter de la capacité ne crée aucun pouvoir prédictif quand il n'y a rien à apprendre : "
         "le MLP rejoint le plancher et aucune feature — pas même le gap cher au sophisme du "
         "joueur — ne l'aide. La complexité, à elle seule, ne bat pas le hasard."),
    ]
    cap_a = ("Figure 8a — Importance par permutation : hausse de la log-loss hors-échantillon "
             "lorsqu'on mélange chaque feature. Des barres proches de zéro signifient qu'aucune "
             "feature ne porte de signal exploitable.")
    cap_b = ("Figure 8b — Log-loss in-sample et out-of-sample du MLP vs constante 6/49, comparées "
             "au plancher d'entropie de Bernoulli (axe vertical zoomé). Tout est collé au plancher.")

    def style(ax):
        ax.set_axisbelow(True); ax.grid(axis="x", color="0.9", linewidth=0.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)

    GAP_TT, GAP_SEC, LINE, CAP_GAP, chart_h = 0.018, 0.030, 0.014, 0.045, 0.165

    with plt.rc_context({"font.family": "serif"}):
        fig = plt.figure(figsize=(8.5, 12))
        fig.text(0.5, 0.985, "8.  MLP & importance par permutation", fontsize=15,
                 fontweight="bold", ha="center", va="top")

        y = 0.955
        for head, body in sections:
            fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
            y -= GAP_TT
            w = textwrap.fill(body, 96)
            fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
            y -= LINE * (w.count("\n") + 1) + GAP_SEC

        # --- 8a : importance par permutation (barh) ---
        top_a = y - 0.010
        ax_a = fig.add_axes([0.16, top_a - chart_h, 0.74, chart_h])
        ax_a.barh(feats, vals, color="#4a6f8a", edgecolor="white", height=0.6)
        ax_a.axvline(0, color="crimson", linestyle="--", linewidth=1.1)
        m = max(abs(min(vals)), abs(max(vals)), 1e-4) * 1.4
        ax_a.set_xlim(-m, m)
        ax_a.set_xlabel("Hausse de log-loss OOS (dégradation)", fontsize=10)
        style(ax_a)
        cap_a_y = top_a - chart_h - CAP_GAP
        fig.text(0.12, cap_a_y, textwrap.fill(cap_a, 100),
                 fontsize=9, color="#444444", style="italic", va="top")

        # --- 8b : log-loss in/out vs plancher (barres zoomees) ---
        top_b = cap_a_y - 0.055
        ax_b = fig.add_axes([0.16, top_b - chart_h, 0.74, chart_h])
        labels = ["MLP\nin-sample", "MLP\nout-of-sample", "Constante\n6/49"]
        bars = [ll_in, ll_out, ll_const]
        ax_b.bar(labels, bars, color="#4a6f8a", edgecolor="white", width=0.6, zorder=3)
        ax_b.axhline(BERNOULLI_FLOOR, color="crimson", linestyle="--", linewidth=1.2,
                     zorder=4, label=f"Plancher ≈ {BERNOULLI_FLOOR:.4f}")
        lo = min(bars + [BERNOULLI_FLOOR])
        hi = max(bars + [BERNOULLI_FLOOR])
        pad = (hi - lo) * 0.6 + 1e-4
        ax_b.set_ylim(lo - pad, hi + pad)               # zoom pour voir les ecarts infimes
        for i, v in enumerate(bars):
            ax_b.annotate(f"{v:.4f}", (i, v), textcoords="offset points",
                          xytext=(0, 3), ha="center", fontsize=8, color="0.3")
        ax_b.set_ylabel("Log-loss (nats)", fontsize=10)
        ax_b.legend(loc="upper right", fontsize=8, framealpha=0.95)
        ax_b.set_axisbelow(True); ax_b.grid(axis="y", color="0.9", linewidth=0.5)
        ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
        ax_b.tick_params(labelsize=8)
        cap_b_y = top_b - chart_h - CAP_GAP
        fig.text(0.12, cap_b_y, textwrap.fill(cap_b, 100),
                 fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path