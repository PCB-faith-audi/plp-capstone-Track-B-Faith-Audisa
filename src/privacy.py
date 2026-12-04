"""Privacy helpers for published outputs (small-cell suppression)."""
import pandas as pd

K_MIN = 30  # minimum group size for any published figure

def suppress_small(df: pd.DataFrame, count_col: str, value_cols, k: int = K_MIN) -> pd.DataFrame:
    """Blank out value_cols where the group size (count_col) is below k."""
    out = df.copy()
    mask = out[count_col] < k
    out.loc[mask, value_cols] = pd.NA
    out["suppressed"] = mask
    return out
