"""Modele cascade binaire (n-grammes) — Phase 2.5.

Deux volets, honnetes :
  (A) DIAGNOSTIC : frequences de blocs de n bits observees vs attendues sous Bernoulli
      i.i.d.(6/49), avec p-value par PERMUTATION (gere le chevauchement des fenetres).
  (B) PREDICTEUR : la regle 'deficit => du' encodee en reversion a la moyenne
      p = 2*p0 - taux_realise (causal), passee dans le harnais OOS pour montrer qu'elle
      ne bat pas le plancher. Le mythe du numero en retard, mesure et refute.
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config import LOTTO_649
from src.acquisition.loader import load_draws
from src.features.build import draws_to_multihot
from src.models.evaluation import (
    log_loss, hit_at_6, per_draw_logloss, BERNOULLI_FLOOR, CHANCE_HIT6,
)

P0 = 6 / 49


# ---------------------------------------------------------------- (A) DIAGNOSTIC
def _ngram_codes(M, n):
    """Code entier de chaque fenetre de n bits, pour chaque colonne. Retourne (T-n+1, J)."""
    T, J = M.shape
    code = np.zeros((T - n + 1, J), dtype=np.int64)
    for i in range(n):
        code = code + M[i:i + (T - n + 1), :].astype(np.int64) * (2 ** (n - 1 - i))
    return code


def _ngram_X2(M, n, p0=P0):
    """Statistique de Pearson X2 : comptes de motifs observes vs attendus (i.i.d.)."""
    code = _ngram_codes(M, n)
    obs = np.bincount(code.ravel(), minlength=2 ** n).astype(float)
    nwin = obs.sum()
    patterns = np.arange(2 ** n)
    ones = np.array([bin(p).count("1") for p in patterns])
    exp = nwin * (p0 ** ones) * ((1 - p0) ** (n - ones))
    return float(np.sum((obs - exp) ** 2 / exp)), obs, exp


def ngram_diagnostic(df=None, n_max=5, n_perm=200, seed=0):
    """Pour n=2..n_max : X2 observe + p-value par permutation (on melange le temps de
    chaque numero, ce qui detruit toute structure mais preserve la frequence marginale)."""
    if df is None:
        df = load_draws()
    M = draws_to_multihot(df)
    T, J = M.shape
    rng = np.random.default_rng(seed)
    rows = []
    for n in range(2, n_max + 1):
        x2_obs, _, _ = _ngram_X2(M, n)
        ge = 0
        for _ in range(n_perm):
            Mp = np.empty_like(M)
            for j in range(J):                      # permuter le temps, colonne par colonne
                Mp[:, j] = M[rng.permutation(T), j]
            x2_p, _, _ = _ngram_X2(Mp, n)
            ge += (x2_p >= x2_obs)
        p_perm = (1 + ge) / (1 + n_perm)
        rows.append({"n_bits": n, "n_motifs": 2 ** n, "X2": x2_obs, "p_perm": p_perm})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (B) PREDICTEUR
def cascade_predict(df, n, cutoff_year=2020, p0=P0, eps=1e-6):
    """Predicteur causal 'deficit => du' : p(suivant=1) = clip(2*p0 - taux_realise).
    Le taux_realise = frequence empirique de completion du contexte (n-1 bits), comptee
    STRICTEMENT sur l'historique < t. Retourne un DataFrame test : draw_index, number, y, p."""
    M = draws_to_multihot(df)
    years = df["date"].dt.year.to_numpy()
    T, J = M.shape
    rows = []
    for j in range(J):
        seq = M[:, j]
        ctx_counts = {}                              # contexte -> [c1, ctot] (historique < t)
        for t in range(T):
            ctx = tuple(seq[t - (n - 1):t]) if n > 1 else ()
            ctx_ok = (n == 1) or (t >= n - 1)
            if ctx_ok and years[t] > cutoff_year:    # prediction (test) AVANT mise a jour
                c1, ctot = ctx_counts.get(ctx, (0, 0))
                realized = c1 / ctot if ctot > 0 else p0
                p = min(max(2 * p0 - realized, eps), 1 - eps)
                rows.append((t, j + 1, int(seq[t]), p))
            if ctx_ok:                               # mise a jour causale (apres prediction)
                c1, ctot = ctx_counts.get(ctx, (0, 0))
                ctx_counts[ctx] = (c1 + int(seq[t]), ctot + 1)
    return pd.DataFrame(rows, columns=["draw_index", "number", "y", "p"])


if __name__ == "__main__":
    df = load_draws()

    print("=== (A) Diagnostic n-grammes : observe vs attendu (i.i.d. 6/49) ===")
    diag = ngram_diagnostic(df, n_max=5, n_perm=200)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(diag.to_string(index=False))
    print("  (p_perm > 0,05 partout => aucune structure de bloc detectable)")

    print("\n=== (B) Predicteur 'deficit => du' dans le harnais OOS ===")
    const_p = P0
    rows = []
    cascades = {}
    for n in range(1, 6):
        test = cascade_predict(df, n)
        ll = log_loss(test["y"], test["p"])
        hit = hit_at_6(test)
        rows.append({"n_bits": n, "log_loss": ll, "hit@6": hit})
        cascades[n] = test
    rows.append({"n_bits": "PLANCHER", "log_loss": BERNOULLI_FLOOR, "hit@6": CHANCE_HIT6})
    rows.append({"n_bits": "constante", "log_loss": log_loss(cascades[1]["y"],
                 np.full(len(cascades[1]), const_p)), "hit@6": np.nan})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== Test apparie : cascade (n=3) vs constante (OOS) ===")
    test3 = cascades[3]
    const_df = test3.copy(); const_df["p"] = const_p
    stat, pval = wilcoxon(per_draw_logloss(test3), per_draw_logloss(const_df))
    worse = log_loss(test3["y"], test3["p"]) > BERNOULLI_FLOOR
    print(f"  Wilcoxon p={pval:.4f}  ->  cascade {'PIRE' if worse else 'meilleure'} que le plancher")