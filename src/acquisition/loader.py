import pandas as pd
import numpy
from pathlib import Path

def load_draws(csv_path: str | Path) -> pd.DataFrame:
    """Load and normalize Lotto 6/49 draws from the raw CSV.

    Returns a DataFrame with columns: date, n1..n6 (sorted ascending), bonus,
    sorted by date.
    """

    df = pd.read_csv(csv_path, header=0, names=["month_day", "year", "n1","n2","n3","n4","n5","n6","bonus"])
    df["date"] = pd.to_datetime(df["month_day"].astype(str) + " " + df["year"].astype(str), format="%B %d %Y")
    df = df[["date", "n1","n2","n3","n4","n5","n6", "bonus"]]
    cols = df.columns[1:7]
    df[cols] = numpy.sort(df[cols].values, axis=1)
    df = df.sort_values("date")
    df = df.reset_index(drop=True)

    return df


