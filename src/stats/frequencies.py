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