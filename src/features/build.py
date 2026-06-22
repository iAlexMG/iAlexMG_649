"""Construction du panel de features causales pour la Phase 2.

On transforme l'historique des tirages en un panel « long » : une ligne par
cellule (tirage t, numero j), avec une cible binaire y[t,j] = 1 si j est tire
au tirage t, et des features calculees STRICTEMENT sur les tirages 0..t-1
(causalite stricte < t, cf. quiz Q1). Toute la Phase 2 part de cette table.
"""

import numpy as np
import pandas as pd

from src.acquisition.loader import load_draws

N_BALLS = 49
N_DRAWN = 6
MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]


def draws_to_multihot(draws: pd.DataFrame) -> np.ndarray:
    """Matrice multi-hot M de forme (T, 49) : M[t, j-1] = 1 si j tire au tirage t."""
    T = len(draws)
    M = np.zeros((T, N_BALLS), dtype=np.int8)
    for col in MAIN_COLS:
        # numeros 1..49 -> colonnes 0..48
        M[np.arange(T), draws[col].to_numpy() - 1] = 1
    return M


def build_panel(draws: pd.DataFrame | None = None, window: int = 50) -> pd.DataFrame:
    """Panel long (T-1)*49 lignes avec features causales (< t) et cible y.

    Colonnes : draw_index, date, year, number, gap, streak, rollfreq,
    cumfreq, number_value, y. Le tirage t=0 est exclu (aucun historique).
    """
    if draws is None:
        draws = load_draws()

    M = draws_to_multihot(draws)
    T = len(draws)

    # Buffers (T, 49), remplis colonne par numero (49 iterations, bon marche).
    gap = np.zeros((T, N_BALLS))
    streak = np.zeros((T, N_BALLS))
    rollfreq = np.full((T, N_BALLS), np.nan)
    cumfreq = np.full((T, N_BALLS), np.nan)

    idx = np.arange(T)
    for j in range(N_BALLS):
        s = M[:, j]                       # presence (0/1) du numero j dans le temps

        # --- gap : nb de tirages depuis la derniere sortie, AVANT t ---
        last = -1
        for t in range(T):
            gap[t, j] = t - last          # t-(-1)=t+1 si jamais sorti
            if s[t]:
                last = t

        # --- streak : longueur de la serie de presences consecutives finissant a t-1 ---
        run = 0
        for t in range(T):
            streak[t, j] = run
            run = run + 1 if s[t] else 0

        # --- rollfreq : frequence de sortie sur les W tirages precedents (0..t-1) ---
        # moyenne de s sur la fenetre passee => deja une frequence (mean de 0/1)
        before = pd.Series(s).shift(1)
        rollfreq[:, j] = before.rolling(window, min_periods=1).mean().to_numpy()

        # --- cumfreq : frequence cumulee sur 0..t-1 (attendu ~6/49) ---
        cum_before = np.cumsum(s) - s     # compte sur 0..t-1
        with np.errstate(invalid="ignore", divide="ignore"):
            cumfreq[:, j] = cum_before / idx   # idx = nb de tirages anterieurs

    # number_value : j/49, constant dans le temps (broadcast)
    number_value = (np.arange(1, N_BALLS + 1) / N_BALLS)[None, :].repeat(T, axis=0)

    # Mise en forme longue
    draw_index = np.repeat(idx, N_BALLS)
    number = np.tile(np.arange(1, N_BALLS + 1), T)
    date = np.repeat(draws["date"].to_numpy(), N_BALLS)

    panel = pd.DataFrame({
        "draw_index": draw_index,
        "date": date,
        "year": pd.to_datetime(date).year,
        "number": number,
        "gap": gap.ravel(),
        "streak": streak.ravel(),
        "rollfreq": rollfreq.ravel(),
        "cumfreq": cumfreq.ravel(),
        "number_value": number_value.ravel(),
        "y": M.ravel().astype(np.int8),
    })

    # t=0 : aucun historique (cumfreq = 0/0 = NaN) -> on l'exclut
    panel = panel[panel["draw_index"] >= 1].reset_index(drop=True)
    return panel


if __name__ == "__main__":
    p = build_panel()
    print("lignes:", len(p), "| colonnes:", list(p.columns))
    print("taux de base y (attendu 6/49 = 0.1224):", round(p["y"].mean(), 4))
    print("NaN par colonne:\n", p.isna().sum())
    print(p.head())