"""Parse raw French Data Library files into tidy monthly tables."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ff25_tests.download import FRENCH_FILES
from ff25_tests.paths import DATA_PROCESSED, DATA_RAW, ROOT

MISSING_CODES = [-99.99, -999.0]
P25_TABLES = {
    "p25_vw": "Average Value Weighted Returns -- Monthly",
}
P25_COLUMNS = [f"s{size}b{bm}" for size in range(1, 6) for bm in range(1, 6)]


def read_french_table(zip_path: Path, title: str | None = None) -> pd.DataFrame:
    """Read one monthly table from a French Data Library zip file.

    Reads the table under ``title`` if given, otherwise the first table in the
    file. Returns decimal returns indexed by month-end date.
    """
    with zipfile.ZipFile(zip_path) as zf:
        (member,) = zf.namelist()
        lines = zf.read(member).decode("latin-1").splitlines()

    start = 0
    if title is not None:
        start = next(i for i, line in enumerate(lines) if line.strip() == title) + 1
    header = next(i for i in range(start, len(lines)) if lines[i].startswith(","))
    end = next(
        (i for i in range(header + 1, len(lines)) if not lines[i].strip()), len(lines)
    )

    df = pd.read_csv(
        io.StringIO("\n".join(lines[header:end])), index_col=0, skipinitialspace=True
    )

    dates = df.index.astype(str).str.strip()
    if not dates.str.fullmatch(r"\d{6}").all():
        raise ValueError(f"{zip_path.name}: expected YYYYMM dates")
    df.index = pd.to_datetime(dates, format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index.name = "date"

    df.columns = (
        df.columns.str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)
    )
    df = df.replace(MISSING_CODES, np.nan) / 100

    _check_contiguous_months(df, zip_path.name)
    return df


def _check_contiguous_months(df: pd.DataFrame, label: str) -> None:
    """Raise if the index has gaps or duplicate months."""
    month_id = df.index.year * 12 + df.index.month
    if not (np.diff(month_id) == 1).all():
        raise ValueError(f"{label}: dates are not a contiguous monthly sequence")


def _rename_p25(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Rename the 5x5 size/BM columns to s{size}b{bm}, small and low BM first."""
    if df.shape[1] != 25:
        raise ValueError(f"{label}: expected 25 portfolios, got {df.shape[1]}")
    if df.columns[0] != "small_lobm" or df.columns[-1] != "big_hibm":
        raise ValueError(
            f"{label}: unexpected column order {df.columns[0]} ... {df.columns[-1]}"
        )
    return df.set_axis(P25_COLUMNS, axis=1)


def build_processed() -> dict[str, Path]:
    """Parse all raw French files and write them to data/processed as Parquet."""
    raw = {name: DATA_RAW / filename for name, filename in FRENCH_FILES.items()}

    tables = {
        "ff3": read_french_table(raw["ff3"]),
        "ff5": read_french_table(raw["ff5"]),
    }
    for name, title in P25_TABLES.items():
        tables[name] = _rename_p25(read_french_table(raw["p25"], title), name)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, df in tables.items():
        path = DATA_PROCESSED / f"{name}.parquet"
        df.to_parquet(path)
        paths[name] = path
    return paths


if __name__ == "__main__":
    for name, path in build_processed().items():
        df = pd.read_parquet(path)
        print(
            f"{name:9s} {path.relative_to(ROOT)}  {df.shape[0]} x {df.shape[1]}  "
            f"{df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m}  "
            f"missing: {int(df.isna().sum().sum())}  cols: {', '.join(df.columns)}"
        )
