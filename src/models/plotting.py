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

from src.models.bayesian import posterior_params
from src.config import LOTTO_649

from src.models.cascade import cascade_predict, ngram_diagnostic, _ngram_X2
from src.features.build import draws_to_multihot

# Les imports torch (mlp, lstm, séquences) sont FAITS DANS les fonctions qui en
# ont besoin (make_mlp_figure, make_lstm_figure) : ainsi ce module s'importe sans
# torch, et les figures numpy (bayésienne, cascade) se régénèrent même sans lui.

# --------------------------------------------------------------------------
# Deux modes de rendu (voir src/stats/plotting.py pour le détail) :
#   chart_only=False  -> planche « manuel » (titre + texte + graphiques).
#   chart_only=True   -> GRAPHIQUE(S) SEUL(S) pour le site ; le texte vit dans
#                        la page. subplots + tight_layout, aucune coordonnée
#                        fragile. Calcul et tracé strictement identiques.
# --------------------------------------------------------------------------

_CO_SIZE_1 = (7.6, 5.2)
_CO_SIZE_2 = (7.4, 8.6)


def _legende_chart_only(ax, texte, largeur=88):
    """Coiffe un graphique d'un court libellé italique (mode graphique seul)."""
    ax.set_title(textwrap.fill(texte, largeur), fontsize=8.5, loc="left",
                 style="italic", color="#555555", pad=6)


def make_mlp_figure(df=None, save_path="figures/fig08_phase2_mlp.png",
                    cutoff_year=2020, seed=0, chart_only=False):
    """Page 'manuel' de la Phase 2.2 : importance par permutation (8a) + log-loss
    in-sample/out-of-sample vs plancher (8b)."""
    from src.models.mlp import train_mlp, predict_proba, permutation_importance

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
         "le MLP rejoint le plancher et aucune feature — pas même le gap cher au mythe du "
         "« numéro en retard » — ne l'aide. La complexité, à elle seule, ne bat pas le hasard."),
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
        if chart_only:
            fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=_CO_SIZE_2)
        else:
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

        # --- 8a : importance par permutation (barh) ---
        ax_a.barh(feats, vals, color="#4a6f8a", edgecolor="white", height=0.6)
        ax_a.axvline(0, color="crimson", linestyle="--", linewidth=1.1)
        m = max(abs(min(vals)), abs(max(vals)), 1e-4) * 1.4
        ax_a.set_xlim(-m, m)
        ax_a.set_xlabel("Hausse de log-loss OOS (dégradation)", fontsize=10)
        style(ax_a)
        if chart_only:
            _legende_chart_only(ax_a, cap_a)
        else:
            cap_a_y = top_a - chart_h - CAP_GAP
            fig.text(0.12, cap_a_y, textwrap.fill(cap_a, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        # --- 8b : log-loss in/out vs plancher (barres zoomees) ---
        if not chart_only:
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
        if chart_only:
            _legende_chart_only(ax_b, cap_b)
            fig.tight_layout()
        else:
            cap_b_y = top_b - chart_h - CAP_GAP
            fig.text(0.12, cap_b_y, textwrap.fill(cap_b, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path


def make_lstm_figure(df=None, save_path="figures/fig09_phase2_lstm.png",
                     L=10, hidden=64, epochs=50, cutoff_year=2020, seed=0, chart_only=False):
    """Page 'manuel' de la Phase 2.3 : courbes d'apprentissage train vs OOS (le mirage,
    9a) + hit@6 OOS vs hasard (9b)."""
    from src.features.sequences import build_sequences, split_sequences
    from src.models.lstm import train_lstm

    X, Y, _, year = build_sequences(df, L=L)
    (Xtr, Ytr), (Xte, Yte) = split_sequences(X, Y, year, cutoff_year)
    model, hist = train_lstm(Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=epochs, seed=seed)

    ep = np.arange(1, epochs + 1)
    tr, te, hit = hist["train"], hist["test"], hist["hit"]
    tr_final, te_final, hit_final = tr[-1], te[-1], hit[-1]

    sections = [
        ("Hypothèse",
         "Le LSTM est le sommet de notre échelle de modèles : nourri de la séquence des "
         f"{L} derniers tirages en multi-hot, il dispose d'une mémoire récurrente et de "
         "milliers de paramètres. S'il existait une structure exploitable, il devrait passer "
         f"sous le plancher d'entropie (≈ {BERNOULLI_FLOOR:.3f} nat) hors-échantillon. Sous "
         "l'hypothèse d'un tirage aléatoire, il doit au contraire mémoriser le train tout en "
         "s'effondrant en dehors."),
        ("Démarche",
         f"On entraîne le réseau (LSTM {hidden} unités) à prédire le multi-hot du tirage suivant "
         "(49 probabilités, une par numéro), sur le train (tirages ≤ 2020). À chaque epoch, on "
         "relève la log-loss in-sample ET out-of-sample (Figure 9a) et la métrique hit@6 "
         "hors-échantillon (Figure 9b)."),
        ("Résultats",
         f"La log-loss d'entraînement descend sous le plancher (jusqu'à {tr_final:.4f}) : le "
         f"réseau mémorise. Mais la log-loss hors-échantillon remonte ({te_final:.4f}, au-dessus "
         "du plancher) et l'écart entre les deux ne cesse de se creuser. Le test apparié confirme "
         "que le LSTM est significativement PIRE que la constante 6/49. La métrique hit@6 OOS "
         f"({hit_final:.3f}) oscille autour du hasard ({CHANCE_HIT6:.3f}) sans avantage stable."),
        ("Conclusion",
         "Le modèle le plus puissant échoue le plus franchement : plus on le laisse apprendre, "
         "plus il s'illusionne sur le passé sans jamais gagner un pouce sur l'avenir. C'est la "
         "preuve empirique la plus parlante de toute l'étude — si même un LSTM n'extrait rien, "
         "c'est qu'il n'y a rien à extraire. Le Lotto 6/49 est imprévisible."),
    ]
    cap_a = ("Figure 9a — Log-loss par epoch : entraînement (mémorisation, passe sous le plancher) "
             "vs hors-échantillon (effondrement, reste au-dessus). Pointillé = plancher d'entropie.")
    cap_b = ("Figure 9b — hit@6 hors-échantillon par epoch vs référence hasard (6×6/49). "
             "L'oscillation autour de la ligne traduit du bruit, pas un pouvoir prédictif.")

    GAP_TT, GAP_SEC, LINE, CAP_GAP, chart_h = 0.018, 0.030, 0.014, 0.045, 0.165

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=_CO_SIZE_2)
        else:
            fig = plt.figure(figsize=(8.5, 12))
            fig.text(0.5, 0.985, "9.  LSTM : mémorisation vs généralisation", fontsize=15,
                     fontweight="bold", ha="center", va="top")

            y = 0.955
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            # --- 9a : courbes d'apprentissage ---
            top_a = y - 0.010
            ax_a = fig.add_axes([0.12, top_a - chart_h, 0.80, chart_h])

        # --- 9a : courbes d'apprentissage ---
        ax_a.plot(ep, tr, color="#4a6f8a", linewidth=1.6, label="Entraînement (in-sample)")
        ax_a.plot(ep, te, color="#d9822b", linewidth=1.6, label="Hors-échantillon (test)")
        ax_a.axhline(BERNOULLI_FLOOR, color="crimson", linestyle="--", linewidth=1.2,
                     label=f"Plancher ≈ {BERNOULLI_FLOOR:.4f}")
        ax_a.set_xlabel("Epoch", fontsize=10); ax_a.set_ylabel("Log-loss (nats)", fontsize=10)
        ax_a.legend(loc="center left", fontsize=8, framealpha=0.95)
        ax_a.set_axisbelow(True); ax_a.grid(color="0.9", linewidth=0.5)
        ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)
        ax_a.tick_params(labelsize=8)
        if chart_only:
            _legende_chart_only(ax_a, cap_a)
        else:
            cap_a_y = top_a - chart_h - CAP_GAP
            fig.text(0.12, cap_a_y, textwrap.fill(cap_a, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        # --- 9b : hit@6 OOS par epoch ---
        if not chart_only:
            top_b = cap_a_y - 0.055
            ax_b = fig.add_axes([0.12, top_b - chart_h, 0.80, chart_h])
        ax_b.plot(ep, hit, color="#4a6f8a", linewidth=1.4, marker="o", markersize=2.5,
                  label="hit@6 hors-échantillon")
        ax_b.axhline(CHANCE_HIT6, color="crimson", linestyle="--", linewidth=1.2,
                     label=f"Hasard ≈ {CHANCE_HIT6:.3f}")
        ax_b.set_xlabel("Epoch", fontsize=10); ax_b.set_ylabel("hit@6", fontsize=10)
        ax_b.legend(loc="lower right", fontsize=8, framealpha=0.95)
        ax_b.set_axisbelow(True); ax_b.grid(color="0.9", linewidth=0.5)
        ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
        ax_b.tick_params(labelsize=8)
        if chart_only:
            _legende_chart_only(ax_b, cap_b)
            fig.tight_layout()
        else:
            cap_b_y = top_b - chart_h - CAP_GAP
            fig.text(0.12, cap_b_y, textwrap.fill(cap_b, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path


def make_bayesian_figure(df=None, save_path="figures/fig10_phase2_bayesien.png",
                         config=LOTTO_649, chart_only=False):
    """Page 'manuel' de la Phase 2.4 : moyennes posterieures + IC credibles 95 % par
    numero (Beta-Bernoulli, a priori uniforme), vs 6/49."""
    if df is None:
        from src.acquisition.loader import load_draws
        df = load_draws()

    post = posterior_params(df, config)
    p0 = config.single_draw_probability
    N = len(df)
    n_miss = int(post["miss"].sum())
    expected_miss = 0.05 * config.n_balls

    sections = [
        ("Hypothèse",
         "Adoptons l'angle bayésien. Chaque numéro a une probabilité de sortie θ que l'on "
         "traite comme incertaine, avec un a priori uniforme Beta(1,1) — on ne présuppose "
         "rien. Si le tirage est uniforme, tous les θ doivent se concentrer autour de "
         f"{config.n_drawn}/{config.n_balls} ≈ {p0:.4f}, et chaque intervalle crédible à 95 % "
         "doit contenir cette valeur."),
        ("Démarche",
         "La loi Beta est conjuguée du Bernoulli : après N tirages dont k sorties pour un "
         "numéro, le posterior est exactement Beta(1+k, 1+N−k) — analytique, sans simulation. "
         "On en tire la moyenne posterieure et l'intervalle crédible à 95 % (quantiles 2,5 % et "
         f"97,5 %) pour chacun des {config.n_balls} numéros. Avec {N} tirages, l'a priori (1 "
         "pseudo-observation) est noyé : les données parlent seules."),
        ("Résultats",
         f"Les {config.n_balls} moyennes posterieures se serrent autour de {p0:.4f}, et "
         f"{n_miss} intervalle(s) crédible(s) seulement ratent {config.n_drawn}/{config.n_balls} "
         f"— de l'ordre des {expected_miss:.0f} attendus par pur hasard sur {config.n_balls}. "
         "L'intervalle crédible autorise l'affirmation directe : « il y a 95 % de probabilité "
         "que θ soit dans cette bande, vu les données »."),
        ("Conclusion",
         "Là où le fréquentiste « échoue à rejeter », le bayésien quantifie positivement "
         "l'ordinaire : chaque numéro est crédiblement banal, sa probabilité indiscernable de "
         "6/49. Deux chemins indépendants, une même conclusion — il n'y a pas de numéro chanceux."),
    ]
    cap = (f"Figure 10 — Moyenne posterieure et intervalle crédible à 95 % de la probabilité de "
           f"sortie de chaque numéro (Beta-Bernoulli, a priori uniforme). Ligne = "
           f"{config.n_drawn}/{config.n_balls} ≈ {p0:.4f} ; en rouge, les IC qui la ratent.")

    colors = ["crimson" if m else "#4a6f8a" for m in post["miss"]]
    GAP_TT, GAP_SEC, LINE = 0.018, 0.030, 0.014

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, ax = plt.subplots(figsize=_CO_SIZE_1)
        else:
            fig = plt.figure(figsize=(8.5, 10.5))
            fig.text(0.5, 0.975, "10.  Estimation bayésienne (Beta-Bernoulli)", fontsize=15,
                     fontweight="bold", ha="center", va="top")

            y = 0.945
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            top = y - 0.01
            ax = fig.add_axes([0.12, 0.17, 0.80, top - 0.17])

        yerr = [post["post_mean"] - post["ci_low"], post["ci_high"] - post["post_mean"]]
        ax.errorbar(post["number"], post["post_mean"], yerr=yerr, fmt="o", ecolor="0.6",
                    markersize=4, capsize=2, linewidth=0.8, mfc="none", mec="0.4", zorder=2)
        ax.scatter(post["number"], post["post_mean"], c=colors, s=18, zorder=3)
        ax.axhline(p0, color="crimson", linestyle="--", linewidth=1.2,
                   label=f"{config.n_drawn}/{config.n_balls} ≈ {p0:.4f}")
        ax.set_xlabel("Numéro", fontsize=10)
        ax.set_ylabel("P(sortie) — moyenne posterieure ± IC 95 %", fontsize=10)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
        ax.set_axisbelow(True); ax.grid(axis="y", color="0.9", linewidth=0.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

        if chart_only:
            _legende_chart_only(ax, cap)
            fig.tight_layout()
        else:
            fig.text(0.12, 0.17 - 0.065, textwrap.fill(cap, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path

def make_cascade_figure(df=None, save_path="figures/fig11_phase2_cascade.png",
                        n_diag=4, n_max_pred=5, n_perm=200, cutoff_year=2020, chart_only=False):
    """Page 'manuel' de la Phase 2.5 : diagnostic n-grammes obs vs attendu (11a) +
    log-loss OOS du predicteur 'deficit => du' en fonction de n (11b, la montee = l'echec)."""
    if df is None:
        from src.acquisition.loader import load_draws
        df = load_draws()

    M = draws_to_multihot(df)

    # 11a : observe vs attendu pour n_diag bits
    _, obs, exp = _ngram_X2(M, n_diag)
    obs_prop, exp_prop = obs / obs.sum(), exp / exp.sum()
    labels = [format(i, f"0{n_diag}b") for i in range(2 ** n_diag)]
    diag = ngram_diagnostic(df, n_max=n_diag, n_perm=n_perm)
    p_diag = float(diag[diag["n_bits"] == n_diag]["p_perm"].iloc[0])

    # 11b : log-loss OOS du predicteur selon n
    ns = list(range(1, n_max_pred + 1))
    ll = [log_loss(t["y"], t["p"]) for t in (cascade_predict(df, n, cutoff_year) for n in ns)]

    sections = [
        ("Hypothèse",
         "On formalise l'intuition du « numéro en retard » : représenter l'historique de chaque numéro en bits "
         "(0 absent, 1 tiré), puis analyser les motifs de longueur croissante. Sous l'hypothèse "
         "d'un tirage i.i.d., deux choses doivent tenir : les fréquences de motifs de n bits "
         "collent à leur valeur théorique, et la règle « un motif en déficit est dû » n'apporte "
         "aucun avantage à la prédiction."),
        ("Démarche",
         f"Volet diagnostic : on compte les motifs de {n_diag} bits observés contre attendus "
         "sous i.i.d.(6/49), avec une p-value par permutation (qui gère le chevauchement des "
         "fenêtres) — Figure 11a. Volet prédicteur : on encode la règle « déficit ⇒ dû » en "
         "réversion à la moyenne, p = 2·(6/49) − taux réalisé (calculé causalement), et on mesure "
         "sa log-loss hors-échantillon pour des longueurs n croissantes — Figure 11b."),
        ("Résultats",
         f"Les fréquences de motifs observées épousent la théorie (permutation p = {p_diag:.2f} à "
         f"{n_diag} bits ; non significatif pour tout n) : aucune structure de bloc. Côté "
         f"prédiction, la log-loss vaut le plancher à n = 1 ({ll[0]:.4f}) puis MONTE de façon "
         f"monotone jusqu'à {ll[-1]:.4f} : plus on applique la règle du déficit, plus on se trompe."),
        ("Conclusion",
         "Le mythe du « numéro en retard », formalisé puis exécuté, échoue sur les données : un motif « en "
         "retard » n'est jamais dû. La convergence dilue la moyenne, elle ne rembourse pas les "
         "compteurs. Rigueur d'un test d'aléa et réfutation d'une stratégie de pari, dans un seul "
         "modèle."),
    ]
    cap_a = (f"Figure 11a — Fréquence des {2 ** n_diag} motifs de {n_diag} bits : observée (barres) "
             f"vs théorique i.i.d. (points). Permutation p = {p_diag:.2f} : indistinguables.")
    cap_b = ("Figure 11b — Log-loss hors-échantillon du prédicteur « déficit ⇒ dû » selon la "
             "longueur n. Plus n grandit, plus la log-loss s'éloigne du plancher (vers le haut) : "
             "la règle dégrade la prédiction.")

    def style(ax):
        ax.set_axisbelow(True); ax.grid(axis="y", color="0.9", linewidth=0.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)

    GAP_TT, GAP_SEC, LINE, CAP_GAP, chart_h = 0.018, 0.030, 0.014, 0.045, 0.165

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=_CO_SIZE_2)
        else:
            fig = plt.figure(figsize=(8.5, 12))
            fig.text(0.5, 0.985, "11.  Cascade binaire : le « numéro en retard » formalisé",
                     fontsize=14, fontweight="bold", ha="center", va="top")

            y = 0.955
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            # 11a : obs vs exp
            top_a = y - 0.010
            ax_a = fig.add_axes([0.12, top_a - chart_h, 0.80, chart_h])

        # 11a : obs vs exp
        xs = np.arange(2 ** n_diag)
        ax_a.bar(xs, obs_prop, color="#4a6f8a", width=0.7, label="Observé")
        ax_a.plot(xs, exp_prop, "o", color="crimson", markersize=5, label="Théorique i.i.d.")
        ax_a.set_xticks(xs); ax_a.set_xticklabels(labels, rotation=90, fontsize=6)
        ax_a.set_xlabel(f"Motif de {n_diag} bits", fontsize=10)
        ax_a.set_ylabel("Proportion", fontsize=10)
        ax_a.legend(loc="upper right", fontsize=8, framealpha=0.95)
        style(ax_a)
        if chart_only:
            _legende_chart_only(ax_a, cap_a)
        else:
            cap_a_y = top_a - chart_h - CAP_GAP - 0.02
            fig.text(0.12, cap_a_y, textwrap.fill(cap_a, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        # 11b : log-loss vs n
        if not chart_only:
            top_b = cap_a_y - 0.055
            ax_b = fig.add_axes([0.12, top_b - chart_h, 0.80, chart_h])
        ax_b.plot(ns, ll, "o-", color="#4a6f8a", linewidth=1.6, markersize=5,
                  label="Prédicteur « déficit ⇒ dû »")
        ax_b.axhline(BERNOULLI_FLOOR, color="crimson", linestyle="--", linewidth=1.2,
                     label=f"Plancher ≈ {BERNOULLI_FLOOR:.4f}")
        ax_b.set_xticks(ns)
        ax_b.set_xlabel("Longueur n de la cascade (bits)", fontsize=10)
        ax_b.set_ylabel("Log-loss OOS (nats)", fontsize=10)
        ax_b.legend(loc="upper left", fontsize=8, framealpha=0.95)
        style(ax_b)
        if chart_only:
            _legende_chart_only(ax_b, cap_b)
            fig.tight_layout()
        else:
            cap_b_y = top_b - chart_h - CAP_GAP
            fig.text(0.12, cap_b_y, textwrap.fill(cap_b, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path


def make_synthesis_figure(ladder, mirage, save_path="figures/fig12_phase2_synthese.png",
                          chart_only=False):
    """Page 'manuel' de la Phase 2.6 : l'échelle complète de modèles converge vers le
    plancher OOS (12a) + le mirage in-sample des réseaux profonds (12b).

    Paramètres
    ----------
    ladder : liste de (nom, log_loss_oos) du plus simple au plus complexe
             (constante → fréquences → logistique → MLP → LSTM → cascade).
    mirage : liste de (nom, log_loss_in, log_loss_out) pour les réseaux (MLP, LSTM).
    """
    names = [n for n, _ in ladder]
    lls = [v for _, v in ladder]
    worst = max(lls)
    best_net_in = min(m[1] for m in mirage)

    sections = [
        ("Hypothèse",
         "Réunissons toute la Phase 2 sur un même graphique. Du modèle le plus pauvre (la "
         f"constante 6/49) au plus riche (un LSTM récurrent), chaque cran ajoute de la capacité. "
         "Sous l'hypothèse d'un tirage aléatoire, uniforme et indépendant, aucune de ces capacités "
         "ne doit servir : tous les modèles doivent atterrir sur le même plancher d'entropie de "
         f"Bernoulli (≈ {BERNOULLI_FLOOR:.3f} nat) hors-échantillon, quelle que soit leur "
         "complexité."),
        ("Démarche",
         "On évalue chaque modèle sur la MÊME période hors-échantillon (tirages > 2020), avec la "
         "même log-loss propre. On les range du plus simple au plus complexe (Figure 12a) et on "
         "compare leur log-loss OOS au plancher. Pour les deux réseaux profonds, on confronte en "
         "plus leur log-loss in-sample (sur le train, qu'ils peuvent mémoriser) à leur log-loss "
         "out-of-sample (Figure 12b) : c'est le test du mirage."),
        ("Résultats",
         f"L'échelle est plate : du constant au LSTM, toutes les log-loss OOS se serrent sur le "
         f"plancher {BERNOULLI_FLOOR:.4f} (la pire ne s'en écarte que de {worst - BERNOULLI_FLOOR:+.4f} "
         f"nat, dans le mauvais sens). Aucun modèle ne passe sous la ligne rouge. Le mirage, lui, "
         f"est net : in-sample, le réseau le plus mémorisant descend jusqu'à {best_net_in:.4f} "
         "(sous le plancher), mais cette « compétence » s'évapore hors-échantillon où il rejoint, "
         "voire dépasse, le plancher."),
        ("Conclusion",
         "Tout converge vers un seul verdict. La seule structure apprenable est le minuscule "
         "penchant statique vers les gros numéros (Phase 1) ; jamais un timing, jamais une "
         "mémoire utile. Ajouter de la puissance ne fait qu'amplifier l'illusion sur le passé "
         "sans rien gagner sur l'avenir. Empiriquement, à travers six modèles et deux paradigmes, "
         "le tirage du Lotto 6/49 est imprévisible."),
    ]
    cap_a = ("Figure 12a — Log-loss hors-échantillon de l'échelle complète de modèles, du plus "
             "simple au plus complexe, comparée au plancher d'entropie (pointillé, axe zoomé). "
             "Toutes les barres sont collées au plancher : la complexité n'achète aucune "
             "prédiction.")
    cap_b = ("Figure 12b — Le mirage du sur-apprentissage : log-loss in-sample vs out-of-sample "
             "des réseaux profonds. In-sample, ils plongent sous le plancher (mémorisation) ; "
             "hors-échantillon, la compétence disparaît.")

    def style(ax):
        ax.set_axisbelow(True); ax.grid(axis="y", color="0.9", linewidth=0.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)

    GAP_TT, GAP_SEC, LINE, CAP_GAP, chart_h = 0.018, 0.030, 0.014, 0.045, 0.165

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=_CO_SIZE_2)
        else:
            fig = plt.figure(figsize=(8.5, 12))
            fig.text(0.5, 0.985, "12.  Synthèse : rien ne prédit le tirage", fontsize=15,
                     fontweight="bold", ha="center", va="top")

            y = 0.955
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            # --- 12a : l'échelle de modèles OOS vs plancher (barres zoomées) ---
            top_a = y - 0.010
            ax_a = fig.add_axes([0.12, top_a - chart_h, 0.80, chart_h])

        # --- 12a : l'échelle de modèles OOS vs plancher (barres zoomées) ---
        ax_a.bar(names, lls, color="#4a6f8a", edgecolor="white", width=0.6, zorder=3)
        ax_a.axhline(BERNOULLI_FLOOR, color="crimson", linestyle="--", linewidth=1.2,
                     zorder=4, label=f"Plancher ≈ {BERNOULLI_FLOOR:.4f}")
        lo = min(lls + [BERNOULLI_FLOOR]); hi = max(lls + [BERNOULLI_FLOOR])
        pad = (hi - lo) * 0.6 + 1e-4
        ax_a.set_ylim(lo - pad, hi + pad)               # zoom : voir les écarts infimes
        for i, v in enumerate(lls):
            ax_a.annotate(f"{v:.4f}", (i, v), textcoords="offset points",
                          xytext=(0, 3), ha="center", fontsize=7.5, color="0.3")
        ax_a.set_ylabel("Log-loss OOS (nats)", fontsize=10)
        ax_a.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
        ax_a.legend(loc="upper left", fontsize=8, framealpha=0.95)
        style(ax_a)
        if chart_only:
            _legende_chart_only(ax_a, cap_a)
        else:
            cap_a_y = top_a - chart_h - CAP_GAP - 0.02
            fig.text(0.12, cap_a_y, textwrap.fill(cap_a, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        # --- 12b : le mirage in-sample vs out-of-sample (barres groupées) ---
        if not chart_only:
            top_b = cap_a_y - 0.055
            ax_b = fig.add_axes([0.16, top_b - chart_h, 0.72, chart_h])
        labels = [m[0] for m in mirage]
        x = np.arange(len(labels)); bw = 0.36
        ins = [m[1] for m in mirage]; outs = [m[2] for m in mirage]
        ax_b.bar(x - bw / 2, ins, bw, color="#4a6f8a", edgecolor="white",
                 zorder=3, label="In-sample (train)")
        ax_b.bar(x + bw / 2, outs, bw, color="#d9822b", edgecolor="white",
                 zorder=3, label="Out-of-sample (test)")
        ax_b.axhline(BERNOULLI_FLOOR, color="crimson", linestyle="--", linewidth=1.2,
                     zorder=4, label=f"Plancher ≈ {BERNOULLI_FLOOR:.4f}")
        allv = ins + outs + [BERNOULLI_FLOOR]
        lo2, hi2 = min(allv), max(allv); pad2 = (hi2 - lo2) * 0.4 + 1e-4
        ax_b.set_ylim(lo2 - pad2, hi2 + pad2)
        for xi, v in zip(x - bw / 2, ins):
            ax_b.annotate(f"{v:.4f}", (xi, v), textcoords="offset points",
                          xytext=(0, 3), ha="center", fontsize=7.5, color="0.3")
        for xi, v in zip(x + bw / 2, outs):
            ax_b.annotate(f"{v:.4f}", (xi, v), textcoords="offset points",
                          xytext=(0, 3), ha="center", fontsize=7.5, color="0.3")
        ax_b.set_xticks(x); ax_b.set_xticklabels(labels, fontsize=9)
        ax_b.set_ylabel("Log-loss (nats)", fontsize=10)
        ax_b.legend(loc="upper right", fontsize=8, framealpha=0.95)
        style(ax_b)
        if chart_only:
            _legende_chart_only(ax_b, cap_b)
            fig.tight_layout()
        else:
            cap_b_y = top_b - chart_h - CAP_GAP
            fig.text(0.12, cap_b_y, textwrap.fill(cap_b, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path
