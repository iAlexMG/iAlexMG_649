import numpy as np
import pandas as pd
from scipy import stats
from src.config import LOTTO_649

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]


def derived_series(df):
    """Deux series chronologiques : somme des 6 numeros, et nombre de numeros pairs, par tirage."""
    s_sum = df[MAIN_COLS].sum(axis=1).to_numpy()
    s_parity = (df[MAIN_COLS].to_numpy() % 2 == 0).sum(axis=1)
    return s_sum, s_parity


def runs_test(x):
    """Test des runs (Wald-Wolfowitz) autour de la mediane → (nb runs, z, p-value)."""
    x = np.asarray(x, float)
    med = np.median(x)
    b = x[x != med] > med                       # binarise, on ignore les ex aequo a la mediane
    n1, n2 = int(b.sum()), int(len(b) - b.sum())
    runs = 1 + int(np.sum(b[1:] != b[:-1]))
    mu = 1 + 2 * n1 * n2 / (n1 + n2)
    var = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z = (runs - mu) / np.sqrt(var)
    return runs, float(z), float(2 * stats.norm.sf(abs(z)))


def acf(x, nlags=40):
    """Autocorrelations aux decalages 1..nlags."""
    x = np.asarray(x, float) - np.mean(x)
    denom = np.sum(x ** 2)
    return np.array([np.sum(x[k:] * x[:-k]) / denom for k in range(1, nlags + 1)])


def ljung_box(x, lags=20):
    """Test de Ljung-Box (autocorrelation globale sur 'lags' decalages) → (Q, p-value)."""
    n = len(x)
    r = acf(x, lags)
    Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    return float(Q), float(stats.chi2.sf(Q, lags))