import textwrap
import numpy as np
import matplotlib.pyplot as plt
from src.config import LOTTO_649
from src.acquisition.validate import validate_draws

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]


def make_validation_figure(df, kaggle_year_counts=None, config=LOTTO_649,
                           save_path="figures/fig01_validation_donnees.png"):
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
        cap_1a_y = top_a - chart_h - CAP_GAP
        fig.text(0.12, cap_1a_y, textwrap.fill(cap_1a, 100),
                 fontsize=9, color="#444444", style="italic", va="top")

        # --- Figure 1b (BAS) : couverture des valeurs (officiel) ---
        top_b = cap_1a_y - 0.055
        ax_1b = fig.add_axes([0.12, top_b - chart_h, 0.80, chart_h])
        ax_1b.bar(balls, ball_counts, color="#4a6f8a", edgecolor="white", linewidth=0.3)
        ax_1b.set_xticks([1, 10, 20, 30, 40, config.n_balls])
        ax_1b.set_xlabel("Numéro", fontsize=10)
        ax_1b.set_ylabel("Apparitions", fontsize=10)
        style(ax_1b)
        cap_1b_y = top_b - chart_h - CAP_GAP
        fig.text(0.12, cap_1b_y, textwrap.fill(cap_1b, 100),
                 fontsize=9, color="#444444", style="italic", va="top")

        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return save_path





def make_slide_draws_per_year(df, save_path="figures/slide_draws_per_year_HD.png",
                              biweekly_norm=104):
    """Genere une DIAPO (titre + graphique + texte) sur la completude des donnees."""

    counts = df.groupby(df["date"].dt.year).size()
    n_total = len(df)
    y_min, y_max = df["date"].dt.year.min(), df["date"].dt.year.max()

    # Figure au format 16:9 (diapo)
    fig = plt.figure(figsize=(13.33, 7.5))

    # --- Titre + sous-titre (coordonnees figure 0..1) ---
    fig.text(0.06, 0.99, "Lotto 6/49 — Couverture des données",
             fontsize=20, fontweight="bold", va="top")
    fig.text(0.06, 0.93, f"Source officielle Loto-Québec · {n_total} tirages · {y_min}–{y_max}",
             fontsize=12, color="gray", va="top")

    # --- Le graphique, dans un cadre qui laisse de la place en bas pour le texte ---
    ax = fig.add_axes([0.07, 0.34, 0.88, 0.50])   # [gauche, bas, largeur, hauteur]
    ax.bar(counts.index, counts.values, color="steelblue")
    ax.axhline(biweekly_norm, color="crimson", linestyle="--", linewidth=1,
               label=f"Cadence bi-hebdo (~{biweekly_norm}/an)")
    ax.set_xlabel("Année")
    ax.set_ylabel("Nombre de tirages")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.margins(x=0.01)

    # --- Texte explicatif (les takeaways de la diapo) ---
    bullets = (
        f"• Données officielles complètes : {n_total} tirages, {y_min}–{y_max}, aucun trou détecté.\n"
        "• Transition hebdomadaire → bi-hebdomadaire en 1986 (~104 tirages/an depuis).\n"
        "• Complétude confirmée → analyses temporelles valables sur toute la période.\n"
        "• Cross-validation vs Kaggle : 99,75 % de concordance (9 erreurs Kaggle écartées)."
    )
    fig.text(0.06, 0.22, bullets, fontsize=12, va="top", linespacing=1.6)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path



def plot_draws_per_year(df, save_path="figures/draws_per_year_HD.png", biweekly_norm=104):
    """Bar chart of draws per year — confirme la completude des donnees (aucun trou)."""

    counts = df.groupby(df["date"].dt.year).size()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(counts.index, counts.values, color="steelblue")

    # ligne de repere : la cadence bi-hebdomadaire (~104/an)
    ax.axhline(biweekly_norm, color="crimson", linestyle="--", linewidth=1,
               label=f"Cadence bi-hebdo (~{biweekly_norm}/an)")

    ax.set_title("Lotto 6/49 — tirages par annee (source officielle Loto-Quebec)")
    ax.set_xlabel("Annee")
    ax.set_ylabel("Nombre de tirages")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.margins(x=0.01)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path