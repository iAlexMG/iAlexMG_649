import pandas as pd
from src.config import GameConfig, LOTTO_649

def validate_draws(df: pd.DataFrame, config: GameConfig = LOTTO_649) -> dict:
    """Run integrity checks on the loaded draws. Returns a dict of results."""

    df_shape = df.shape  # shape renvoie (lignes, colonnes), donc [0] = lignes
    n_duplicate_dates = df["date"].duplicated().sum().astype(int)

    cols = ["n1", "n2", "n3", "n4", "n5", "n6", "bonus"]  # tes colonnes à tester
    lo, hi = 1, config.n_balls  # 1 et 49, mais paramétrable
    mask = (df[cols] >= lo) & (df[cols] <= hi)  # DataFrame de booléens (même forme)
    numbers_in_range  = mask.all().all()  # True si TOUT est dans la plage

    main_cols = ["n1", "n2", "n3", "n4", "n5", "n6"]  # SANS bonus ici
    uniques_per_row = df[main_cols].nunique(axis=1)  # une Series : un compte par ligne
    main_numbers_distinct = (uniques_per_row == config.n_drawn).all()

    mon_dict = {"n_draws" : df_shape[0], "date_min" : df['date'].min(), "date_max" : df['date'].max(),
                "n_duplicate_dates" : n_duplicate_dates, "numbers_in_range" : numbers_in_range, "main_numbers_distinct" : main_numbers_distinct }

    return mon_dict