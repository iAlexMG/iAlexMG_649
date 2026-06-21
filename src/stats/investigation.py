import numpy as np
import pandas as pd
from src.config import LOTTO_649

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]


def mean_number_by_period(df, config=LOTTO_649, period_years=5):
    """Numero moyen par sous-periode + IC 95 %, pour juger la STABILITE du penchant haut/bas."""
    d = df.copy()
    d["period"] = (d["date"].dt.year // period_years) * period_years
    rows = []
    for per, g in d.groupby("period"):
        nums = g[MAIN_COLS].to_numpy().ravel()
        m = nums.mean()
        se = nums.std(ddof=1) / np.sqrt(len(nums))
        rows.append({"period": int(per), "n_draws": len(g), "mean_number": float(m),
                     "ci_low": float(m - 1.96 * se), "ci_high": float(m + 1.96 * se)})
    return pd.DataFrame(rows)