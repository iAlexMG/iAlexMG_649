import pandas as pd
import numpy
from pathlib import Path
from src.config import DATA_FILE

def load_draws(csv_path: str | Path = DATA_FILE) -> pd.DataFrame:
    """Load Lotto 6/49 draws from the official clean CSV.

    Returns: date, n1.n6 (sorted ascending), bonus — sorted by date.
    """
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])   # date deja ISO
    cols = ["n1", "n2", "n3", "n4", "n5", "n6"]
    df[cols] = numpy.sort(df[cols].values, axis=1)
    df = df.sort_values("date")
    df = df.reset_index(drop=True)

    return df


