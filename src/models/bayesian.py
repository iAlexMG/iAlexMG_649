"""Estimation bayesienne Beta-Bernoulli (Phase 2.4).

Angle bayesien : au lieu de tester H0, on estime une distribution de croyance sur la
probabilite de sortie de chaque numero. La Beta est conjuguee du Bernoulli/binomial,
donc le posterior est ANALYTIQUE : Beta(a+k, b+N-k). On en tire un intervalle CREDIBLE
a 95 % ('il y a 95 % de probabilite que theta soit dans cette bande, vu les donnees').
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.config import LOTTO_649
from src.stats.frequencies import number_counts
from src.features.build import draws_to_multihot


def posterior_params(df, config=LOTTO_649, prior=(1.0, 1.0)):
    """Posterior Beta-Bernoulli par numero (conjugaison, pas de MCMC).

    Pour chaque numero j ayant k_j sorties sur N tirages, posterior = Beta(a+k_j, b+N-k_j).
    Retourne un DataFrame : number, k, post_mean, ci_low, ci_high, miss
    (miss = l'IC credible a 95 % ne contient pas 6/49).
    """
    a, b = prior
    N = len(df)
    p0 = config.single_draw_probability

    counts = number_counts(df, config)                  # Series indexee par numero 1..n_balls
    numbers = np.arange(1, config.n_balls + 1)
    k = np.asarray([counts.get(j, 0) for j in numbers], dtype=float)

    alpha_post = a + k
    beta_post = b + (N - k)

    post_mean = alpha_post / (alpha_post + beta_post)
    ci_low = stats.beta.ppf(0.025, alpha_post, beta_post)
    ci_high = stats.beta.ppf(0.975, alpha_post, beta_post)
    miss = (ci_low > p0) | (ci_high < p0)

    return pd.DataFrame({
        "number": numbers,
        "k": k.astype(int),
        "post_mean": post_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "miss": miss,
    })


def independence_check(df, config=LOTTO_649):
    """Verifie l'independance entre numeros : correlation moyenne hors-diagonale des
    colonnes multi-hot, comparee a la correlation MECANIQUE attendue (contrainte 'exactement
    n_drawn sorties par tirage') ~ -1/(n_balls-1). Aucun exces ne doit ressortir.
    """
    M = draws_to_multihot(df).astype(float)             # (T, n_balls)
    corr = np.corrcoef(M, rowvar=False)                 # (n_balls, n_balls)
    off = corr[~np.eye(config.n_balls, dtype=bool)]     # hors-diagonale
    mechanical = -1.0 / (config.n_balls - 1)            # correlation attendue sous H0
    return {
        "mean_offdiag_corr": float(np.mean(off)),
        "mechanical_expected": float(mechanical),
        "max_abs_offdiag": float(np.max(np.abs(off))),
    }


if __name__ == "__main__":
    from src.acquisition.loader import load_draws
    df = load_draws()

    post = posterior_params(df)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print("=== Posterior Beta-Bernoulli (a priori uniforme) ===")
    print(post.head(10).to_string(index=False))
    print(f"\nmoyenne posterieure : min {post['post_mean'].min():.4f} "
          f"max {post['post_mean'].max():.4f}  (6/49 = {6/49:.4f})")
    print(f"IC credibles ratant 6/49 : {int(post['miss'].sum())} / {LOTTO_649.n_balls} "
          f"(attendu ~{0.05 * LOTTO_649.n_balls:.0f} par hasard)")

    print("\n=== Verification d'independance ===")
    chk = independence_check(df)
    print(f"  correlation moyenne hors-diag : {chk['mean_offdiag_corr']:+.5f}")
    print(f"  attendu mecanique (-1/{LOTTO_649.n_balls-1}) : {chk['mechanical_expected']:+.5f}")
    print(f"  max |correlation| hors-diag   : {chk['max_abs_offdiag']:.4f}")