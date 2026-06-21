import numpy as np
import pandas as pd
from scipy import stats
from src.config import LOTTO_649

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]


def exact_sum_distribution(config=LOTTO_649):
    """pmf EXACTE de la somme des n_drawn numeros, par denombrement (DP type sac a dos 0/1)."""
    nb, nd = config.n_balls, config.n_drawn
    max_sum = sum(range(nb - nd + 1, nb + 1))
    dp = np.zeros((nd + 1, max_sum + 1))      # dp[k][s] = nb de facons de choisir k numeros sommant a s
    dp[0, 0] = 1
    for v in range(1, nb + 1):
        for k in range(nd, 0, -1):            # 0/1 : chaque numero utilise au plus une fois
            dp[k, v:] += dp[k - 1, :max_sum + 1 - v]
    counts = dp[nd]
    sums = np.arange(max_sum + 1)
    return sums, counts / counts.sum()        # counts.sum() == C(49,6)


def sum_mean_ztest(df, config=LOTTO_649):
    """z-test sur la moyenne de la somme (test cible d'un penchant bas/haut)."""
    sums, pmf = exact_sum_distribution(config)
    mu = float(np.sum(sums * pmf))                       # = 150
    var = float(np.sum((sums - mu) ** 2 * pmf))
    obs = df[MAIN_COLS].sum(axis=1).to_numpy()
    N = len(obs)
    z = (obs.mean() - mu) / np.sqrt(var / N)
    return {"obs_mean_sum": float(obs.mean()), "theo_mean_sum": mu,
            "z": float(z), "pvalue": float(2 * stats.norm.sf(abs(z))),
            "obs_mean_number": float(obs.mean() / config.n_drawn),
            "theo_mean_number": mu / config.n_drawn}


def sum_shape_chi2(df, config=LOTTO_649, min_expected=5):
    """chi2 d'adequation de la FORME de la somme a la distribution exacte (cellules regroupees)."""
    sums, pmf = exact_sum_distribution(config)
    obs_sums = df[MAIN_COLS].sum(axis=1).to_numpy()
    N = len(obs_sums)
    obs = np.zeros(len(sums)); v, c = np.unique(obs_sums, return_counts=True); obs[v] = c
    exp = N * pmf
    oc, ec, oa, ea = [], [], 0.0, 0.0
    for s in range(len(sums)):
        oa += obs[s]; ea += exp[s]
        if ea >= min_expected:
            oc.append(oa); ec.append(ea); oa = ea = 0.0
    if ea > 0:
        oc[-1] += oa; ec[-1] += ea
    o, e = np.array(oc), np.array(ec)
    chi2 = float((((o - e) ** 2) / e).sum())
    return chi2, float(stats.chi2.sf(chi2, len(o) - 1)), len(o)


def parity_test(df, config=LOTTO_649):
    """chi2 du nombre de numeros pairs vs loi hypergeometrique (24 pairs sur 49)."""
    n_even = sum(1 for x in range(1, config.n_balls + 1) if x % 2 == 0)   # 24
    obs_par = (df[MAIN_COLS].to_numpy() % 2 == 0).sum(axis=1)
    N = len(obs_par)
    ks = np.arange(config.n_drawn + 1)
    pmf = stats.hypergeom.pmf(ks, config.n_balls, n_even, config.n_drawn)
    obs = np.bincount(obs_par, minlength=config.n_drawn + 1).astype(float)
    exp = N * pmf
    chi2 = float((((obs - exp) ** 2) / exp).sum())
    return chi2, float(stats.chi2.sf(chi2, len(ks) - 1)), len(ks) - 1