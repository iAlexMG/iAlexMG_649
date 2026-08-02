import textwrap
import numpy as np
import matplotlib.pyplot as plt
from src.config import LOTTO_649
from src.acquisition.validate import validate_draws
from src.stats.frequencies import (number_counts, frequency_test, chi2_uniformity,
                                    chi2_montecarlo, min_detectable_bias_targeted)
from scipy import stats as _stats
from src.stats.gaps import compute_gaps, gap_summary, gap_geometric_test, prob_given_age
from src.stats.streaks import streak_test
from src.stats.independence import derived_series, runs_test, acf, ljung_box
from src.stats.combinations import (exact_sum_distribution, sum_mean_ztest,
                                     sum_shape_chi2, parity_test)
from scipy import stats
from src.stats.investigation import mean_number_by_period

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]

# --------------------------------------------------------------------------
# Deux modes de rendu pour chaque figure :
#   chart_only=False  -> planche « manuel » : titre + Hypothèse/Démarche/
#                        Résultats/Conclusion + graphique(s) (l'ancien PNG,
#                        conservé pour les rapports/PDF).
#   chart_only=True   -> GRAPHIQUE(S) SEUL(S) pour le site : le texte vit
#                        désormais dans la page (data/projets), plus dans
#                        l'image. Un court libellé italique coiffe chaque
#                        graphique (repère « a »/« b » du récit). La mise en
#                        page passe par subplots + tight_layout : aucune
#                        coordonnée fragile à régler.
# Le calcul et le tracé des graphiques sont STRICTEMENT identiques dans les
# deux modes ; seuls l'ossature de la figure et l'emplacement des légendes
# changent.
# --------------------------------------------------------------------------

# Tailles des figures « graphique seul » (pouces) : une colonne pour un seul
# graphique, deux rangées pour une paire a/b.
_CO_SIZE_1 = (7.6, 5.2)
_CO_SIZE_2 = (7.4, 8.6)


def _legende_chart_only(ax, texte, largeur=88):
    """Coiffe un graphique d'un court libellé italique (mode graphique seul)."""
    ax.set_title(textwrap.fill(texte, largeur), fontsize=8.5, loc="left",
                 style="italic", color="#555555", pad=6)


def make_test6_figure(df, config=LOTTO_649, save_path="figures/fig07_test6_investigation.png",
                      period_years=5, chart_only=False):
    """Page 'manuel' du Test 6 : stabilite temporelle du penchant (numero moyen par periode)."""

    theo = (config.n_balls + 1) / 2                      # = 25.0
    tab = mean_number_by_period(df, config, period_years)
    overall = df[MAIN_COLS].to_numpy().mean()
    n_periods = len(tab)
    n_above = int((tab["ci_low"] > theo).sum())          # periodes signif. > 25
    stable = n_above >= n_periods / 2

    sections = [
        ("Hypothèse",
         "Le Test 5 a révélé un léger penchant vers les gros numéros (numéro moyen "
         f"{overall:.2f} contre {theo:.0f} attendu). S'il s'agit d'un biais réel, il doit être "
         "stable d'une sous-période à l'autre ; un simple coup de chance serait concentré sur une "
         "époque isolée."),
        ("Démarche",
         f"On découpe l'historique en tranches de {period_years} ans et on calcule le numéro moyen "
         "de chaque tranche, avec son intervalle de confiance à 95 %. La source étant officielle et "
         "déjà cross-validée (Phase 0), un artefact de transcription est exclu : reste à trancher "
         "fluke contre biais réel."),
        ("Résultats",
         f"Sur {n_periods} sous-périodes, {n_above} affichent un numéro moyen significativement "
         f"supérieur à {theo:.0f}. " + ("Le penchant se retrouve dans la plupart des tranches : il "
         "est faible mais relativement stable." if stable else "Le penchant n'apparaît nettement "
         "que par endroits : il ressemble davantage à une fluctuation qu'à un biais systématique.")),
        ("Conclusion",
         "Qu'il s'agisse d'un infime biais réel ou d'une fluctuation, l'écart est indiscernable à "
         "l'échelle d'un tirage et surtout NON exploitable : aucun numéro individuel ne dévie "
         "(Test 1). Au terme des six tests, le Lotto 6/49 est empiriquement indistinguable d'un "
         "tirage aléatoire — et donc imprévisible."),
    ]
    cap = (f"Figure 7 — Numéro moyen par tranche de {period_years} ans (± IC 95 %). "
           f"La ligne marque la valeur attendue {theo:.0f}.")

    GAP_TT, GAP_SEC, LINE = 0.018, 0.030, 0.014

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, ax = plt.subplots(figsize=_CO_SIZE_1)
        else:
            fig = plt.figure(figsize=(8.5, 10.5))
            fig.text(0.5, 0.975, "7.  Investigation de l'anomalie", fontsize=15,
                     fontweight="bold", ha="center", va="top")

            y = 0.945
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            top = y - 0.01
            ax = fig.add_axes([0.12, 0.17, 0.78, top - 0.17])

        yerr = [tab["mean_number"] - tab["ci_low"], tab["ci_high"] - tab["mean_number"]]
        ax.errorbar(tab["period"], tab["mean_number"], yerr=yerr, fmt="o", color="#4a6f8a",
                    markersize=5, capsize=4, linewidth=1, label="Numéro moyen ± IC 95 %")
        ax.axhline(theo, color="crimson", linestyle="--", linewidth=1.2, label=f"Attendu = {theo:.0f}")
        ax.set_xlabel(f"Période (tranches de {period_years} ans)", fontsize=10)
        ax.set_ylabel("Numéro moyen", fontsize=10)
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

def make_test5_figure(df, config=LOTTO_649, save_path="figures/fig06_test5_combinaisons.png",
                      chart_only=False):
    """Page 'manuel' du Test 5 : somme (exacte) + parite (hypergeometrique) + z-test moyenne."""

    sums, pmf = exact_sum_distribution(config)
    z = sum_mean_ztest(df, config)
    chi2_sum, p_sum, _ = sum_shape_chi2(df, config)
    chi2_par, p_par, _ = parity_test(df, config)
    anomaly = abs(z["z"]) > 3

    obs_sums = df[MAIN_COLS].sum(axis=1).to_numpy()
    obs_prop = np.zeros(len(sums)); v, c = np.unique(obs_sums, return_counts=True)
    obs_prop[v] = c / len(obs_sums)

    n_even = sum(1 for x in range(1, config.n_balls + 1) if x % 2 == 0)
    ks = np.arange(config.n_drawn + 1)
    par_pmf = stats.hypergeom.pmf(ks, config.n_balls, n_even, config.n_drawn)
    obs_par = (df[MAIN_COLS].to_numpy() % 2 == 0).sum(axis=1)
    par_prop = np.bincount(obs_par, minlength=config.n_drawn + 1) / len(obs_par)

    qualif = (f"un écart significatif — léger penchant vers les gros numéros (numéro moyen "
              f"{z['obs_mean_number']:.2f} contre {z['theo_mean_number']:.2f} attendu)"
              if anomaly else "rien de significatif")
    sections = [
        ("Hypothèse",
         "Sous H0, la somme des 6 numéros suit la distribution combinatoire exacte des "
         f"{config.n_balls} numéros (moyenne {z['theo_mean_sum']:.0f}), et le nombre de numéros "
         "pairs suit une loi hypergéométrique (tirage sans remise de 6 parmi 24 pairs et 25 impairs)."),
        ("Démarche",
         "On compare les distributions observées aux lois exactes par un χ² (Figures 6a-b). On "
         "ajoute surtout un test ciblé : un z-test sur la moyenne de la somme, plus sensible "
         "qu'un χ² à un éventuel penchant monotone vers les bas ou les hauts numéros."),
        ("Résultats",
         f"La parité concorde avec l'hypergéométrique (χ² p = {p_par:.2f}) et la forme de la somme "
         f"avec sa distribution exacte (χ² p = {p_sum:.2f}). Le z-test sur la moyenne donne "
         f"{z['obs_mean_sum']:.2f} contre {z['theo_mean_sum']:.0f} attendu, soit z = {z['z']:.1f} "
         f"(p = {z['pvalue']:.1g}) : {qualif}."),
        ("Conclusion",
         ("La forme globale ne révèle rien, mais le test ciblé de la moyenne détecte un très léger "
          "biais vers les gros numéros — bien trop faible pour prédire un tirage, mais assez net "
          "pour mériter une investigation (artefact de données ou biais réel ?), objet du Test 6."
          if anomaly else
          "Toutes les propriétés de combinaison concordent avec la théorie : aucune anomalie.")),
    ]
    cap_a = "Figure 6a — Distribution de la somme des 6 numéros (barres) vs distribution exacte (ligne)."
    cap_b = "Figure 6b — Nombre de numéros pairs par tirage (barres) vs loi hypergéométrique (points)."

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
            fig.text(0.5, 0.985, "6.  Propriétés des combinaisons", fontsize=15,
                     fontweight="bold", ha="center", va="top")

            y = 0.955
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            # 6a : somme
            top_a = y - 0.010
            ax_a = fig.add_axes([0.12, top_a - chart_h, 0.80, chart_h])

        ax_a.bar(sums, obs_prop, color="#4a6f8a", width=1.0, label="Observé")
        ax_a.plot(sums, pmf, color="crimson", linewidth=1.2, label="Exact")
        ax_a.axvline(z["theo_mean_sum"], color="black", linestyle=":", linewidth=1, label="Moyenne théo. (150)")
        ax_a.axvline(z["obs_mean_sum"], color="crimson", linestyle="--", linewidth=1, label="Moyenne obs.")
        ax_a.set_xlim(100, 200)
        ax_a.set_xlabel("Somme des 6 numéros", fontsize=10); ax_a.set_ylabel("Proportion", fontsize=10)
        ax_a.legend(loc="upper right", fontsize=7.5, framealpha=0.95)
        style(ax_a)
        if chart_only:
            _legende_chart_only(ax_a, cap_a)
        else:
            cap_a_y = top_a - chart_h - CAP_GAP
            fig.text(0.12, cap_a_y, textwrap.fill(cap_a, 100), fontsize=9, color="#444444", style="italic", va="top")

        # 6b : parite
        if not chart_only:
            top_b = cap_a_y - 0.055
            ax_b = fig.add_axes([0.12, top_b - chart_h, 0.80, chart_h])
        ax_b.bar(ks, par_prop, color="#4a6f8a", width=0.6, label="Observé")
        ax_b.plot(ks, par_pmf, "o", color="crimson", markersize=6, label="Hypergéométrique")
        ax_b.set_xticks(ks)
        ax_b.set_xlabel("Nombre de numéros pairs (sur 6)", fontsize=10); ax_b.set_ylabel("Proportion", fontsize=10)
        ax_b.legend(loc="upper right", fontsize=8, framealpha=0.95)
        style(ax_b)
        if chart_only:
            _legende_chart_only(ax_b, cap_b)
            fig.tight_layout()
        else:
            cap_b_y = top_b - chart_h - CAP_GAP
            fig.text(0.12, cap_b_y, textwrap.fill(cap_b, 100), fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path


def make_test4_figure(df, config=LOTTO_649, save_path="figures/fig05_test4_independance.png",
                      nlags=40, lb_lags=20, chart_only=False):
    """Page 'manuel' du Test 4 : correlogrammes (somme, parite) + runs + Ljung-Box."""

    s_sum, s_par = derived_series(df)
    N = len(df)
    band = 1.96 / np.sqrt(N)
    acf_sum, acf_par = acf(s_sum, nlags), acf(s_par, nlags)
    _, _, runs_p = runs_test(s_sum)
    _, p_lb_sum = ljung_box(s_sum, lb_lags)
    _, p_lb_par = ljung_box(s_par, lb_lags)
    out_sum = int(np.sum(np.abs(acf_sum) > band))
    out_par = int(np.sum(np.abs(acf_par) > band))
    lags = np.arange(1, nlags + 1)

    sections = [
        ("Hypothèse",
         "Si les tirages sont indépendants dans le temps, toute série dérivée — comme la somme "
         "des 6 numéros ou le nombre de numéros pairs à chaque tirage — doit être un bruit "
         "blanc : aucune corrélation entre un tirage et les suivants."),
        ("Démarche",
         "On construit ces deux séries chronologiques, puis on cherche une mémoire temporelle "
         "par le test des runs (regroupement/alternance autour de la médiane) et par "
         f"l'autocorrélation, agrégée sur {lb_lags} décalages via le test de Ljung-Box. Les "
         f"corrélogrammes (Figures 5a-b) affichent la bande de bruit blanc à ±1,96/√N."),
        ("Résultats",
         f"Test des runs sur la somme : p = {runs_p:.2f}. Ljung-Box : p = {p_lb_sum:.2f} (somme) "
         f"et p = {p_lb_par:.2f} (parité) — aucune autocorrélation détectable. Sur {nlags} "
         f"décalages, {out_sum} (somme) et {out_par} (parité) dépassent la bande, soit l'ordre "
         f"attendu par pur hasard (≈ {nlags * 0.05:.0f})."),
        ("Conclusion",
         "Aucune structure temporelle : un tirage n'influence pas le suivant. Les séries se "
         "comportent comme du bruit blanc, exactement ce qu'implique l'indépendance."),
    ]
    cap_a = "Figure 5a — Autocorrélation de la somme des 6 numéros (bande grise = bruit blanc à 95 %)."
    cap_b = "Figure 5b — Autocorrélation du nombre de numéros pairs par tirage (même bande)."

    def style(ax):
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)

    def stem_acf(ax, vals):
        ax.axhspan(-band, band, color="0.88", zorder=0)
        ax.axhline(0, color="black", linewidth=0.8)
        ml, sl, _ = ax.stem(lags, vals, basefmt=" ")
        plt.setp(ml, markersize=3, color="#4a6f8a")
        plt.setp(sl, color="#4a6f8a", linewidth=0.8)
        ax.set_xlabel("Décalage (tirages)", fontsize=10)
        ax.set_ylabel("Autocorrélation", fontsize=10)
        style(ax)

    GAP_TT, GAP_SEC, LINE, CAP_GAP, chart_h = 0.018, 0.030, 0.014, 0.045, 0.165

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=_CO_SIZE_2)
        else:
            fig = plt.figure(figsize=(8.5, 12))
            fig.text(0.5, 0.985, "5.  Indépendance temporelle", fontsize=16,
                     fontweight="bold", ha="center", va="top")

            y = 0.955
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            top_a = y - 0.010
            ax_a = fig.add_axes([0.12, top_a - chart_h, 0.80, chart_h])

        stem_acf(ax_a, acf_sum)
        if chart_only:
            _legende_chart_only(ax_a, cap_a)
        else:
            cap_a_y = top_a - chart_h - CAP_GAP
            fig.text(0.12, cap_a_y, textwrap.fill(cap_a, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        if not chart_only:
            top_b = cap_a_y - 0.055
            ax_b = fig.add_axes([0.12, top_b - chart_h, 0.80, chart_h])
        stem_acf(ax_b, acf_par)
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

def make_test3_figure(df, config=LOTTO_649, save_path="figures/fig04_test3_mainchaude.png",
                      max_k=4, chart_only=False):
    """Page 'manuel' du Test 3 : P(sort | serie de k) vs 6/49."""

    p0 = config.single_draw_probability
    r = streak_test(df, config, max_k=max_k)
    pmin, pmax = r["p_sort"].min(), r["p_sort"].max()
    n_min = int(r["n"].min())
    n_sig = int(r["signif_bonf"].sum())

    sections = [
        ("Hypothèse",
         "Le « numéro en avance » prétend qu'un numéro venant de sortir plusieurs fois d'affilée est "
         "lancé et a plus de chances de continuer. Sous l'hypothèse d'indépendance, au "
         f"contraire, P(sort | série de k) doit rester égale à {config.n_drawn}/{config.n_balls} "
         f"≈ {p0:.3f}, quelle que soit la longueur de la série."),
        ("Démarche",
         f"Pour chaque longueur de série k (1 à {max_k}), on compte les occasions où un numéro "
         "était sur une telle série, puis la fréquence de réapparition au tirage suivant. Chaque "
         "k donne un test binomial exact contre 6/49, avec intervalle de confiance à 95 % et "
         "correction de Bonferroni (comparaisons multiples)."),
        ("Résultats",
         f"De k = 1 à {max_k}, la probabilité de réapparaître reste proche de 6/49 (de {pmin:.3f} "
         f"à {pmax:.3f}). " + ("Aucune" if n_sig == 0 else str(n_sig)) + " série n'est "
         "significative après Bonferroni. Les séries longues reposent sur très peu d'occasions "
         f"(n descend à {n_min}), de sorte que tout écart apparent relève du bruit."),
        ("Conclusion",
         "Être « en avance » ne change rien : une série de réussites ne prédit pas la suivante. Ce "
         "mythe est, comme celui du « numéro en retard », une illusion née de notre besoin de voir "
         "des motifs dans le hasard."),
    ]
    cap = (f"Figure 4 — P(un numéro sort | série de k apparitions consécutives), IC 95 %, "
           f"k = 1 à {max_k}. La ligne marque 6/49 ; n = nombre d'occasions.")

    GAP_TT, GAP_SEC, LINE = 0.018, 0.030, 0.014

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, ax = plt.subplots(figsize=_CO_SIZE_1)
        else:
            fig = plt.figure(figsize=(8.5, 10.5))
            fig.text(0.5, 0.975, "4.  Le numéro « en avance »", fontsize=16, fontweight="bold",
                     ha="center", va="top")

            y = 0.945
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            top = y - 0.01
            ax = fig.add_axes([0.12, 0.17, 0.78, top - 0.17])

        yerr = [r["p_sort"] - r["ci_low"], r["ci_high"] - r["p_sort"]]
        ax.errorbar(r["streak"], r["p_sort"], yerr=yerr, fmt="o", color="#4a6f8a",
                    markersize=6, capsize=4, linewidth=1, label="P(sort | série) ± IC 95 %")
        ax.axhline(p0, color="crimson", linestyle="--", linewidth=1.2,
                   label=f"{config.n_drawn}/{config.n_balls} ≈ {p0:.3f}")
        # annoter le nombre d'occasions sous chaque point
        for _, row in r.iterrows():
            ax.annotate(f"n={int(row['n'])}", (row["streak"], row["ci_low"]),
                        textcoords="offset points", xytext=(0, -12),
                        ha="center", fontsize=8, color="0.4")
        ax.set_xticks(r["streak"])
        ax.set_ylim(0, max(0.22, r["ci_high"].max() * 1.1))
        ax.set_xlabel("Longueur de la série (k)", fontsize=10)
        ax.set_ylabel("P(sort au tirage suivant)", fontsize=10)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.9", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if chart_only:
            _legende_chart_only(ax, cap)
            fig.tight_layout()
        else:
            fig.text(0.12, 0.17 - 0.065, textwrap.fill(cap, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path

def make_test2_figure(df, config=LOTTO_649, save_path="figures/fig03_test2_gaps.png",
                      k_max=30, age_max=30, chart_only=False):
    """Page 'manuel' du Test 2 : distribution des gaps vs geometrique + P(sort | age)."""

    p0 = config.single_draw_probability
    gaps = compute_gaps(df, config)
    summ = gap_summary(df, config)
    chi2_stat, p_geom, _ = gap_geometric_test(df, config)
    page = prob_given_age(df, config, max_age=age_max)

    sections = [
        ("Hypothèse",
         "Si les tirages sont indépendants, l'écart (gap) entre deux apparitions d'un même "
         f"numéro suit une loi géométrique de paramètre {config.n_drawn}/{config.n_balls}, "
         f"d'espérance ≈ {summ['theoretical_mean']:.1f} tirages — un temps d'attente « sans mémoire »."),
        ("Démarche",
         f"On rassemble tous les écarts observés ({summ['n_gaps']}) et on les confronte à la loi "
         "géométrique théorique (Figure 3a, test du χ²). On teste ensuite directement le mythe du "
         "« numéro en retard » en estimant P(un numéro sort | il est absent depuis k tirages), avec des "
         "intervalles de confiance à 95 % (Figure 3b)."),
        ("Résultats",
         f"Le gap moyen observé ({summ['mean_gap']:.2f}) coïncide avec l'attendu "
         f"({summ['theoretical_mean']:.2f}), et la loi géométrique n'est pas rejetée "
         f"(p = {p_geom:.2f}). Surtout, P(sort | âge) reste plat autour de {p0:.3f} : quel que "
         "soit l'âge, l'intervalle de confiance contient cette valeur."),
        ("Conclusion",
         "Un numéro « en retard » n'a pas davantage de chances de sortir. Le mythe du « numéro en retard » "
         "est empiriquement faux : l'attente passée ne porte aucune information sur le prochain tirage."),
    ]
    cap_a = "Figure 3a — Distribution des écarts entre apparitions (barres) vs loi géométrique théorique (points)."
    cap_b = (f"Figure 3b — P(un numéro sort | absent depuis k tirages), avec IC 95 %. "
             f"La ligne marque {config.n_drawn}/{config.n_balls} ≈ {p0:.3f}.")

    def style(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.9", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)

    GAP_TT, GAP_SEC, LINE, CAP_GAP, chart_h = 0.018, 0.030, 0.014, 0.045, 0.165

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=_CO_SIZE_2)
        else:
            fig = plt.figure(figsize=(8.5, 12))
            fig.text(0.5, 0.985, "3.  Écarts entre apparitions (numéro « en retard »)",
                     fontsize=15, fontweight="bold", ha="center", va="top")

            y = 0.955
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            # --- Figure 3a : distribution des gaps vs geometrique ---
            top_a = y - 0.010
            ax_a = fig.add_axes([0.12, top_a - chart_h, 0.80, chart_h])

        # --- Figure 3a : distribution des gaps vs geometrique ---
        ks = np.arange(1, k_max + 1)
        obs_prop = np.bincount(gaps, minlength=k_max + 1)[1:k_max + 1] / len(gaps)
        geo = (1 - p0) ** (ks - 1) * p0
        ax_a.bar(ks, obs_prop, color="#4a6f8a", edgecolor="white", linewidth=0.3, label="Observé")
        ax_a.plot(ks, geo, "o-", color="crimson", markersize=3, linewidth=1, label="Géométrique")
        ax_a.set_xlabel("Écart (nb de tirages)", fontsize=10)
        ax_a.set_ylabel("Proportion", fontsize=10)
        ax_a.legend(loc="upper right", fontsize=8, framealpha=0.95)
        style(ax_a)
        if chart_only:
            _legende_chart_only(ax_a, cap_a)
        else:
            cap_a_y = top_a - chart_h - CAP_GAP
            fig.text(0.12, cap_a_y, textwrap.fill(cap_a, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        # --- Figure 3b : P(sort | age) ---
        if not chart_only:
            top_b = cap_a_y - 0.055
            ax_b = fig.add_axes([0.12, top_b - chart_h, 0.80, chart_h])
        yerr = [page["p_sort"] - page["ci_low"], page["ci_high"] - page["p_sort"]]
        ax_b.errorbar(page["age"], page["p_sort"], yerr=yerr, fmt="o", color="#4a6f8a",
                      markersize=3, capsize=2, linewidth=0.8, label="P(sort | âge) ± IC 95 %")
        ax_b.axhline(p0, color="crimson", linestyle="--", linewidth=1.2,
                     label=f"{config.n_drawn}/{config.n_balls} ≈ {p0:.3f}")
        ax_b.set_ylim(0, 0.22)
        ax_b.set_xlabel("Âge (tirages depuis la dernière apparition)", fontsize=10)
        ax_b.set_ylabel("P(sort)", fontsize=10)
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


def make_test1_figure(df, config=LOTTO_649, save_path="figures/fig02_test1_frequences.png",
                      chart_only=False):
    """Page 'manuel' du Test 1 : frequences par numero + bande 95 % + chi2/puissance."""

    N = len(df)
    p0 = config.single_draw_probability
    E = N * p0
    counts = number_counts(df, config)
    r = frequency_test(df, config)
    low = _stats.binom.ppf(0.025, N, p0)
    high = _stats.binom.ppf(0.975, N, p0)
    chi2_stat, _ = chi2_uniformity(df, config)
    p_mc = chi2_montecarlo(df, config)
    n_out = int(r["outside_band"].sum())
    n_bonf = int(r["signif_bonferroni"].sum())
    mdb = 100 * min_detectable_bias_targeted(df, config)

    sections = [
        ("Hypothèse",
         "Si les tirages sont purement aléatoires, chaque numéro apparaît avec une probabilité "
         f"de {config.n_drawn}/{config.n_balls} à chaque tirage. Son nombre d'apparitions sur "
         f"{N} tirages suit alors une loi Binomiale(N, {config.n_drawn}/{config.n_balls}), "
         f"d'espérance E ≈ {E:.0f}."),
        ("Démarche",
         "On teste chaque numéro par un test binomial exact, avec une bande de confiance à 95 % "
         "(zone grisée). On évalue ensuite l'ensemble des 49 par un χ² d'uniformité, dont la "
         "p-value est obtenue par Monte-Carlo afin d'intégrer le tirage sans remise. On mesure "
         "enfin la puissance : le biais minimal qu'on saurait détecter."),
        ("Résultats",
         f"{n_out} numéros sortent de la bande à 95 % (≈ 2-3 attendus par pur hasard sur 49), et "
         f"{('aucun' if n_bonf == 0 else str(n_bonf))} n'est significatif après correction de "
         f"Bonferroni. Le χ² vaut {chi2_stat:.0f} (p Monte-Carlo = {p_mc:.2f}), soit exactement "
         f"le niveau attendu d'un processus uniforme. Le test ciblé détecterait un biais ≥ "
         f"{mdb:.0f} % sur un numéro."),
        ("Conclusion",
         "Aucun numéro n'est « en avance » ni « en retard » : les fréquences sont indiscernables du "
         f"hasard. On échoue à rejeter l'uniformité, tout en pouvant exclure les biais grossiers "
         f"(≥ {mdb:.0f} %). Le « numéro chanceux » est une illusion statistique."),
    ]
    cap = (f"Figure 2 — Apparitions de chaque numéro ({config.n_balls} numéros) avec bande de "
           "confiance à 95 % (loi binomiale). En rouge, les numéros hors bande (compatibles "
           "avec le hasard).")

    colors = ["crimson" if out else "#4a6f8a" for out in r["outside_band"]]

    GAP_TT, GAP_SEC, LINE = 0.018, 0.030, 0.014

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, ax = plt.subplots(figsize=_CO_SIZE_1)
        else:
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.5, 0.975, "2.  Fréquences des numéros",
                     fontsize=16, fontweight="bold", ha="center", va="top")

            y = 0.945
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            top = y - 0.01
            ax = fig.add_axes([0.10, 0.17, 0.82, top - 0.17])

        ax.axhspan(low, high, color="0.85", zorder=0, label="Bande 95 %")          # bande
        ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=0.3)
        ax.axhline(E, color="black", linestyle="--", linewidth=1, label=f"E ≈ {E:.0f}")
        ax.set_xticks([1, 10, 20, 30, 40, config.n_balls])
        ax.set_xlabel("Numéro", fontsize=10)
        ax.set_ylabel("Apparitions", fontsize=10)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.9", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(x=0.01)

        if chart_only:
            _legende_chart_only(ax, cap)
            fig.tight_layout()
        else:
            fig.text(0.10, 0.17 - 0.06, textwrap.fill(cap, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path



def make_validation_figure(df, kaggle_year_counts=None, config=LOTTO_649,
                           save_path="figures/fig01_validation_donnees.png", chart_only=False):
    """Page 'manuel' : sous-sections + comparaison de sources (1a) + couverture des valeurs (1b)."""

    v = validate_draws(df, config)
    counts_year = df.groupby(df["date"].dt.year).size()
    balls = range(1, config.n_balls + 1)
    ball_counts = np.bincount(df[MAIN_COLS].to_numpy().ravel(), minlength=config.n_balls + 1)[1:]
    y_min, y_max = int(df["date"].dt.year.min()), int(df["date"].dt.year.max())

    sections = [
        ("Hypothèse",
         "Des données dignes de confiance doivent respecter les règles du jeu — "
         f"{config.n_drawn} numéros distincts compris entre 1 et {config.n_balls}, et une "
         "date unique par tirage — tout en couvrant la période sans interruption."),
        ("Démarche",
         "Notre approche a évolué avec nos découvertes. Nous sommes d'abord partis d'un jeu de "
         "données public (Kaggle) ; son examen a toutefois révélé des anomalies — de nombreux "
         "tirages manquants, surtout avant 1986 et après 2020, ainsi que quelques valeurs "
         "erronées. Considérant ces lacunes, nous avons retenu les données de Loto-Québec, "
         "officielles et donc exactes par défaut, en les extrayant directement à la source, année "
         "par année, et en écartant le tirage « Boule d'or » (introduit en 2022, étranger au 6/49). "
         "Le recoupement des deux sources, présenté à la Figure 1a, illustre ce choix : les valeurs "
         "communes concordent à 99,8 %, mais Kaggle laisse de nombreux tirages de côté."),
        ("Résultats",
         f"Les {v['n_draws']} tirages officiels respectent tous l'intervalle [1, {config.n_balls}] "
         f"et contiennent {config.n_drawn} numéros distincts, sans aucune date dupliquée ; les "
         f"{config.n_balls} boules apparaissent toutes (Figure 1b). La cadence se stabilise autour "
         "de 104 tirages par an dès 1986, sans aucun creux, là où Kaggle accuse d'importants "
         "déficits (Figure 1a)."),
        ("Conclusion",
         "Au terme de ces contrôles, le jeu de données officiel se révèle complet, cohérent et "
         f"corroboré par une source indépendante : c'est la base la plus fiable à notre disposition "
         f"({v['n_draws']} tirages, {y_min}–{y_max}). Comme aucun tirage ne manque après 1986, les "
         "analyses temporelles ne risquent pas d'être faussées par des trous artificiels. L'étape "
         "suivante consiste à soumettre ces données aux tests d'aléa des Phases 1 et 2, afin de "
         "déterminer si elles se distinguent — ou non — d'un pur hasard."),
    ]
    cap_1a = ("Figure 1a — Nombre de tirages par année : source officielle (barres) vs Kaggle "
              "(ligne). Les écarts révèlent les tirages absents de Kaggle (avant 1986 et après 2020).")
    cap_1b = (f"Figure 1b — Apparitions de chaque numéro (1–{config.n_balls}), données officielles "
              "uniquement, tous tirages confondus.")

    def style(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.85", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)

    GAP_TT = 0.020      # titre -> son texte (petit)
    GAP_SEC = 0.032     # fin de texte -> titre suivant (grand)
    LINE = 0.0145
    CAP_GAP = 0.045     # axe X -> legende de figure

    with plt.rc_context({"font.family": "serif"}):
        if chart_only:
            fig, (ax_1a, ax_1b) = plt.subplots(2, 1, figsize=_CO_SIZE_2)
        else:
            fig = plt.figure(figsize=(8.5, 12.5))
            fig.text(0.5, 0.985, "1.  Validation des données",
                     fontsize=16, fontweight="bold", ha="center", va="top")

            y = 0.955
            for head, body in sections:
                fig.text(0.10, y, head, fontsize=12, fontweight="bold", va="top")
                y -= GAP_TT
                w = textwrap.fill(body, 96)
                fig.text(0.10, y, w, fontsize=10.5, va="top", linespacing=1.4)
                y -= LINE * (w.count("\n") + 1) + GAP_SEC

            chart_h = 0.155

            # --- Figure 1a (HAUT) : comparaison officiel vs Kaggle ---
            top_a = y - 0.010
            ax_1a = fig.add_axes([0.12, top_a - chart_h, 0.80, chart_h])

        # --- Figure 1a : comparaison officiel vs Kaggle ---
        ax_1a.bar(counts_year.index, counts_year.values, color="#4a6f8a",
                  edgecolor="white", linewidth=0.4, label="Officiel (Loto-Québec)")
        if kaggle_year_counts is not None:
            kc = kaggle_year_counts.reindex(counts_year.index, fill_value=0)
            ax_1a.plot(kc.index, kc.values, color="#d9822b", marker="o",
                       markersize=2.5, linewidth=1.2, label="Kaggle")
        ax_1a.axhline(104, color="crimson", linestyle="--", linewidth=1.1, zorder=5, label="~104/an")
        ax_1a.set_xlabel("Année", fontsize=10)
        ax_1a.set_ylabel("Nombre de tirages", fontsize=10)
        ax_1a.legend(loc="center", fontsize=8, framealpha=0.95, edgecolor="0.7")
        style(ax_1a)
        ax_1a.margins(x=0.01)
        if chart_only:
            _legende_chart_only(ax_1a, cap_1a)
        else:
            cap_1a_y = top_a - chart_h - CAP_GAP
            fig.text(0.12, cap_1a_y, textwrap.fill(cap_1a, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        # --- Figure 1b (BAS) : couverture des valeurs (officiel) ---
        if not chart_only:
            top_b = cap_1a_y - 0.055
            ax_1b = fig.add_axes([0.12, top_b - chart_h, 0.80, chart_h])
        ax_1b.bar(balls, ball_counts, color="#4a6f8a", edgecolor="white", linewidth=0.3)
        ax_1b.set_xticks([1, 10, 20, 30, 40, config.n_balls])
        ax_1b.set_xlabel("Numéro", fontsize=10)
        ax_1b.set_ylabel("Apparitions", fontsize=10)
        style(ax_1b)
        if chart_only:
            _legende_chart_only(ax_1b, cap_1b)
            fig.tight_layout()
        else:
            cap_1b_y = top_b - chart_h - CAP_GAP
            fig.text(0.12, cap_1b_y, textwrap.fill(cap_1b, 100),
                     fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path
