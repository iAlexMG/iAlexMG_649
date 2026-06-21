import pandas as pd
from pathlib import Path

def export_processed(df: pd.DataFrame, out_dir: str = "data/processed") -> None:
    """Save the validated draws to .parquet (internal) and .xlsx (inspection)."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)               # cree data/processed/ si absent
    df.to_parquet(out / "lotto_649.parquet", index=False)   # format interne (typé, rapide)
    df.to_excel(out / "lotto_649.xlsx", index=False)        # version inspectable (Excel)