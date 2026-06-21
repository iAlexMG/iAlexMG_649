import numpy as np
import pandas as pd
from scipy import stats
from src.config import LOTTO_649
from src.stats.gaps import _presence_matrix


def streak_test(df, config=LOTTO_649, max_k=4, alpha=0.05):
    """P(un numero sort | il vient d'apparaitre k fois d'affilee), test binomial exact par k."""
    M = _presence_matrix(df, config)
    N, B = M.shape
    appear = np.zeros(max_k + 1)
    opp = np.zeros(max_k + 1)
    for i in range(B):
        col = M[:, i]
        run = 0
        for t in range(N):
            if 1 <= run <= max_k:            # serie de longueur 'run' juste avant t
                opp[run] += 1
                if col[t]:
                    appear[run] += 1
            run = run + 1 if col[t] else 0   # mise a jour de la serie
    p0 = config.single_draw_probability
    rows = []
    for k in range(1, max_k + 1):
        a, o = int(appear[k]), int(opp[k])
        if o == 0:
            continue
        bt = stats.binomtest(a, o, p0)
        ci = bt.proportion_ci(confidence_level=0.95)
        rows.append({"streak": k, "n": o, "p_sort": a / o, "pvalue": bt.pvalue,
                     "ci_low": ci.low, "ci_high": ci.high,
                     "signif_bonf": bt.pvalue < alpha / max_k})
    return pd.DataFrame(rows)