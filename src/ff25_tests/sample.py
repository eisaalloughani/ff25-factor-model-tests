"""Estimation sample: excess returns on the 25 portfolios and factor returns."""

import pandas as pd

from ff25_tests.paths import DATA_PROCESSED

START = "1963-07"
MODELS = {
    "CAPM": ["mkt_rf"],
    "FF3": ["mkt_rf", "smb", "hml"],
    "FF5": ["mkt_rf", "smb", "hml", "rmw", "cma"],
}


def load_sample(start: str = START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (excess portfolio returns, FF5 factors) over the common sample."""
    ff5 = pd.read_parquet(DATA_PROCESSED / "ff5.parquet")
    p25 = pd.read_parquet(DATA_PROCESSED / "p25_vw.parquet")
    df = p25.join(ff5, how="inner").loc[start:]
    if df.isna().any().any():
        raise ValueError("missing values in the estimation sample")
    excess = df[p25.columns].sub(df["rf"], axis=0)
    factors = df[MODELS["FF5"]]
    return excess, factors
