import numpy as np
import pandas as pd
from scipy import stats
from src.config import LOTTO_649

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]


def number_counts(df, config=LOTTO_649) -> pd.Series:
    """Nombre d'apparitions de chaque numéro (index = numéro, de 1 à n_balls)."""
    vals = df[MAIN_COLS].to_numpy().ravel()
    counts = np.bincount(vals, minlength=config.n_balls + 1)[1:]   # on jette l'indice 0
    return pd.Series(counts, index=range(1, config.n_balls + 1), name="count")


def frequency_test(df, config=LOTTO_649, alpha=0.05) -> pd.DataFrame:
    """Test binomial exact par numéro + appartenance à la bande de confiance à 95 %.

    Sous H0, le compte d'un numéro sur N tirages ~ Binomial(N, p) avec p = n_drawn/n_balls.
    """
    N = len(df)
    p = config.single_draw_probability
    counts = number_counts(df, config)

    # Bande de confiance a 95% sur le COMPTE (quantiles de la binomiale)
    low = stats.binom.ppf(alpha / 2, N, p)
    high = stats.binom.ppf(1 - alpha / 2, N, p)

    # p-value bilaterale exacte, numero par numero
    pvals = [stats.binomtest(int(k), N, p).pvalue for k in counts]

    result = pd.DataFrame({
        "number": counts.index,
        "count": counts.values,
        "pvalue": pvals,
    })
    result["outside_band"] = (result["count"] < low) | (result["count"] > high)
    result["signif_bonferroni"] = result["pvalue"] < alpha / config.n_balls
    return result


def chi2_uniformity(df, config=LOTTO_649):
    """Statistique du chi2 d'uniformite + p-value NAIVE (chi2 a n_balls-1 ddl)."""
    counts = number_counts(df, config)
    N = len(df)
    E = N * config.single_draw_probability        # 6N/49 = 536
    chi2_stat = (((counts - E) ** 2) / E).sum()
    p_naive = stats.chi2.sf(chi2_stat, config.n_balls - 1)   # df = 48
    return float(chi2_stat), float(p_naive)


def chi2_montecarlo(df, config=LOTTO_649, n_sim=2000, seed=0):
    """p-value HONNETE : simule des historiques sous H0 (6 distincts/tirage, sans remise)."""
    obs_stat, _ = chi2_uniformity(df, config)
    N, n_balls = len(df), config.n_balls
    E = N * config.single_draw_probability
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_sim):
        # N tirages de n_drawn numeros distincts parmi n_balls :
        rand = rng.random((N, n_balls))
        idx = np.argpartition(rand, config.n_drawn, axis=1)[:, :config.n_drawn]
        sim_counts = np.bincount(idx.ravel(), minlength=n_balls)
        sim_stat = (((sim_counts - E) ** 2) / E).sum()
        ge += sim_stat >= obs_stat
    return ge / n_sim

def power_targeted(df, rel_bias, config=LOTTO_649, alpha=0.05):
    """Puissance du test binomial cible pour un biais RELATIF sur un numero.

    rel_bias = 0.10 -> le numero sort avec p0*(1+0.10) au lieu de p0.
    """
    N = len(df)
    p0 = config.single_draw_probability
    p1 = p0 * (1 + rel_bias)
    low = stats.binom.ppf(alpha / 2, N, p0)        # bande d'acceptation sous H0 (= T1a)
    high = stats.binom.ppf(1 - alpha / 2, N, p0)
    # puissance = P(tomber HORS de la bande | la vraie proba est p1)
    power = stats.binom.cdf(low - 1, N, p1) + stats.binom.sf(high, N, p1)
    return float(power)


def min_detectable_bias_targeted(df, config=LOTTO_649, target_power=0.8,
                                 alpha=0.05, step=0.005):
    """Plus petit biais relatif detectable a 'target_power' (par balayage)."""
    b = 0.0
    while power_targeted(df, b, config, alpha) < target_power:
        b += step
    return b

