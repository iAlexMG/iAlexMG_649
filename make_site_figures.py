#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_site_figures.py — Régénère les 12 figures du 6/49 en GRAPHIQUES SEULS
(sans le bloc de texte Hypothèse/Démarche/Résultats/Conclusion) pour le site
iAlexMG, dans :
    ../site-content/assets/figures/figNN_*.png

Le texte vit désormais dans la page du site (data/projets/machine-learning.json),
plus dans l'image — c'est tout le but de ce script.

USAGE (depuis n'importe où, dans l'env du projet) :
    conda run -n machine-learning python "<...>/par_iAlexMG/make_site_figures.py"
puis, pour publier vers le site, depuis le dossier qui contient iAlexMG.ca :
    python iAlexMG.ca/tools/sync-site.py machine-learning

Les figures 8 (MLP), 9 (LSTM) et 12 (synthèse) entraînent des modèles PyTorch :
si torch est absent de l'env, elles sont SAUTÉES et les 9 autres sont produites
quand même. Installe torch dans l'env pour obtenir les 12.
"""
import os
import re
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path

# On travaille depuis le dossier du projet (par_iAlexMG) : les chemins relatifs
# du projet (archive/…, via DATA_FILE) et le package `src` s'y résolvent.
os.chdir(Path(__file__).resolve().parent)

import pandas as pd

from src.acquisition.loader import load_draws
from src.stats.plotting import (
    make_validation_figure, make_test1_figure, make_test2_figure,
    make_test3_figure, make_test4_figure, make_test5_figure, make_test6_figure,
)
from src.models.plotting import (
    make_bayesian_figure, make_cascade_figure,
    make_mlp_figure, make_lstm_figure, make_synthesis_figure,
)

OUT = Path(__file__).resolve().parent.parent / "site-content" / "assets" / "figures"
KAGGLE_CSV = Path("archive/lotto_649_Kraggle.csv")


def kaggle_year_counts():
    """Nombre de tirages Kaggle par année (source de la comparaison, Figure 1a).

    Le CSV Kaggle a une VIRGULE non échappée dans la date (« June 12, 1982 ») qui
    décale les colonnes d'un read_csv naïf : on lit les lignes brutes et on extrait
    l'année (les 4 chiffres qui suivent « Mois Jour, »)."""
    if not KAGGLE_CSV.is_file():
        return None
    lignes = KAGGLE_CSV.read_text(encoding="utf-8").splitlines()[1:]  # saute l'en-tête
    annees = [int(m.group(1)) for ligne in lignes
              for m in [re.match(r"\s*[A-Za-z]+ \d+,\s*(\d{4})", ligne)] if m]
    return pd.Series(annees).value_counts().sort_index() if annees else None


def _out(name):
    return str(OUT / name)


def _ladder_mirage(df):
    """Reproduit src/models/run_phase2_synthesis.py : entraîne toute l'échelle de
    modèles et renvoie (ladder, mirage) pour la figure 12. Nécessite torch."""
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from src.features.build import build_panel
    from src.features.sequences import build_sequences, split_sequences
    from src.models.baselines import (
        FEATURES, predict_constant, predict_frequencies, predict_logistic,
    )
    from src.models.cascade import cascade_predict
    from src.models.evaluation import temporal_split, log_loss
    from src.models.mlp import train_mlp, predict_proba
    from src.models.lstm import train_lstm

    SEED, CUTOFF = 0, 2020
    np.random.seed(SEED)
    panel = build_panel(df)
    train, test = temporal_split(panel, cutoff_year=CUTOFF)
    ll_const = log_loss(test["y"], predict_constant(train, test)["p"])
    ll_freq = log_loss(test["y"], predict_frequencies(train, test)["p"])
    logit, _ = predict_logistic(train, test)
    ll_logit = log_loss(test["y"], logit["p"])
    scaler = StandardScaler().fit(train[list(FEATURES)])
    Xtr = scaler.transform(train[list(FEATURES)]); Xte = scaler.transform(test[list(FEATURES)])
    mlp = train_mlp(Xtr, train["y"].to_numpy(), seed=SEED)
    ll_mlp_in = log_loss(train["y"], predict_proba(mlp, Xtr))
    ll_mlp_out = log_loss(test["y"], predict_proba(mlp, Xte))
    X, Y, _, year = build_sequences(df, L=10)
    (Xs_tr, Ys_tr), (Xs_te, Ys_te) = split_sequences(X, Y, year, cutoff_year=CUTOFF)
    _, hist = train_lstm(Xs_tr, Ys_tr, Xs_te, Ys_te, hidden=64, epochs=50, seed=SEED)
    ll_lstm_in, ll_lstm_out = hist["train"][-1], hist["test"][-1]
    casc = cascade_predict(df, n=3, cutoff_year=CUTOFF)
    ll_casc = log_loss(casc["y"], casc["p"])
    ladder = [("Constante 6/49", ll_const), ("Fréquences", ll_freq), ("Logistique", ll_logit),
              ("MLP", ll_mlp_out), ("LSTM", ll_lstm_out), ("Cascade (n=3)", ll_casc)]
    mirage = [("MLP", ll_mlp_in, ll_mlp_out), ("LSTM", ll_lstm_in, ll_lstm_out)]
    return ladder, mirage


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_draws()
    kc = kaggle_year_counts()
    print(f"Figures « graphique seul » -> {OUT}")

    faites, sautees = [], []

    def run(label, fn):
        try:
            path = fn()
            faites.append(label)
            print(f"  OK   {label}  ->  {Path(path).name}")
        except Exception as e:           # torch absent, données manquantes, etc.
            first = (str(e).splitlines() or [""])[0]
            sautees.append((label, first or type(e).__name__))
            print(f"  SKIP {label}  ({type(e).__name__}: {first})")

    # --- Phase 0 / Phase 1 : statistiques, aucun torch ---
    run("fig01 validation", lambda: make_validation_figure(
        df, kc, save_path=_out("fig01_validation_donnees.png"), chart_only=True))
    run("fig02 test1 fréquences", lambda: make_test1_figure(
        df, save_path=_out("fig02_test1_frequences.png"), chart_only=True))
    run("fig03 test2 écarts", lambda: make_test2_figure(
        df, save_path=_out("fig03_test2_gaps.png"), chart_only=True))
    run("fig04 test3 en avance", lambda: make_test3_figure(
        df, save_path=_out("fig04_test3_mainchaude.png"), chart_only=True))
    run("fig05 test4 indépendance", lambda: make_test4_figure(
        df, save_path=_out("fig05_test4_independance.png"), chart_only=True))
    run("fig06 test5 combinaisons", lambda: make_test5_figure(
        df, save_path=_out("fig06_test5_combinaisons.png"), chart_only=True))
    run("fig07 test6 investigation", lambda: make_test6_figure(
        df, save_path=_out("fig07_test6_investigation.png"), chart_only=True))

    # --- Phase 2 numpy : bayésien, cascade (aucun torch) ---
    run("fig10 bayésien", lambda: make_bayesian_figure(
        df, save_path=_out("fig10_phase2_bayesien.png"), chart_only=True))
    run("fig11 cascade", lambda: make_cascade_figure(
        df, save_path=_out("fig11_phase2_cascade.png"), chart_only=True))

    # --- Phase 2 torch : MLP, LSTM, synthèse (nécessitent PyTorch) ---
    run("fig08 MLP", lambda: make_mlp_figure(
        df, save_path=_out("fig08_phase2_mlp.png"), chart_only=True))
    run("fig09 LSTM", lambda: make_lstm_figure(
        df, save_path=_out("fig09_phase2_lstm.png"), chart_only=True))
    run("fig12 synthèse", lambda: make_synthesis_figure(
        *_ladder_mirage(df), save_path=_out("fig12_phase2_synthese.png"), chart_only=True))

    print(f"\n{len(faites)} figure(s) produite(s), {len(sautees)} sautée(s).")
    for label, why in sautees:
        print(f"  sautée : {label} — {why}")
    if any(l.startswith(("fig08", "fig09", "fig12")) for l, _ in sautees):
        print("\nPyTorch semble absent : installe torch dans l'env pour produire "
              "fig08/09/12, puis relance ce script.")


if __name__ == "__main__":
    main()
