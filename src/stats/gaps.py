import numpy as np
import pandas as pd
from scipy import stats
from src.config import LOTTO_649

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]


def _presence_matrix(df, config=LOTTO_649):
    """Matrice booleenne (N tirages x n_balls) : True si le numero (col+1) est tire au tirage (ligne)."""
    N = len(df)
    arr = df[MAIN_COLS].to_numpy()
    M = np.zeros((N, config.n_balls), dtype=bool)
    rows = np.repeat(np.arange(N), config.n_drawn)
    M[rows, arr.ravel() - 1] = True
    return M


def compute_gaps(df, config=LOTTO_649):
    """Tous les ecarts (en nb de tirages) entre apparitions successives, tous numeros confondus."""
    M = _presence_matrix(df, config)
    gaps = [np.diff(np.flatnonzero(M[:, i])) for i in range(config.n_balls)]
    return np.concatenate(gaps)


def gap_summary(df, config=LOTTO_649):
    """Statistiques descriptives des gaps + comparaison a l'esperance theorique."""
    gaps = compute_gaps(df, config)
    p = config.single_draw_probability
    return {
        "n_gaps": int(len(gaps)),
        "mean_gap": float(gaps.mean()),
        "theoretical_mean": 1 / p,          # 49/6 ~ 8.17
        "max_gap": int(gaps.max()),
    }


def gap_geometric_test(df, config=LOTTO_649, min_expected=5):
    """Chi2 d'adequation des gaps a la loi geometrique (queue regroupee)."""
    gaps = compute_gaps(df, config)
    p = config.single_draw_probability
    n = len(gaps)
    obs, exp, cum_p, k = [], [], 0.0, 1
    while n * ((1 - p) ** (k - 1) * p) >= min_expected:   # cellules k tant que E>=5
        pk = (1 - p) ** (k - 1) * p
        obs.append(int((gaps == k).sum()))
        exp.append(n * pk)
        cum_p += pk
        k += 1
    obs.append(int((gaps >= k).sum()))     # cellule de queue (k et plus)
    exp.append(n * (1 - cum_p))
    obs, exp = np.array(obs, float), np.array(exp, float)
    chi2 = (((obs - exp) ** 2) / exp).sum()
    ddl = len(obs) - 1
    return float(chi2), float(stats.chi2.sf(chi2, ddl)), len(obs)


def prob_given_age(df, config=LOTTO_649, max_age=30):
    """P(le numero sort | il est absent depuis exactement k tirages), k=1..max_age, avec IC 95%."""
    M = _presence_matrix(df, config)
    N, B = M.shape
    appear = np.zeros(max_age + 1)
    opp = np.zeros(max_age + 1)
    for i in range(B):
        col = M[:, i]
        last = None
        for t in range(N):
            if last is not None:
                k = t - last                       # age = tirages depuis la derniere apparition
                if 1 <= k <= max_age:
                    opp[k] += 1
                    if col[t]:
                        appear[k] += 1
            if col[t]:
                last = t
    rows = []
    for k in range(1, max_age + 1):
        a, o = int(appear[k]), int(opp[k])
        ci = stats.binomtest(a, o).proportion_ci(confidence_level=0.95)
        rows.append({"age": k, "p_sort": a / o, "n": o,
                     "ci_low": ci.low, "ci_high": ci.high})
    return pd.DataFrame(rows)