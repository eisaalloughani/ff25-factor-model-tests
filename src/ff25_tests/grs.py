"""Time-series regressions and the Gibbons-Ross-Shanken (1989) test."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ff25_tests.paths import ROOT, TABLES
from ff25_tests.sample import MODELS, load_sample


@dataclass(frozen=True)
class GRSResult:
    stat: float
    p_value: float
    df1: int
    df2: int
    alpha: pd.Series
    resid_sd: pd.Series


def grs_test(excess: pd.DataFrame, factors: pd.DataFrame) -> GRSResult:
    """GRS test that all intercepts are zero in regressions of excess on factors.

    Residual and factor covariances are maximum-likelihood estimates (divided
    by T), as in the GRS finite-sample F distribution.
    """
    T, N = excess.shape
    L = factors.shape[1]
    if T <= N + L:
        raise ValueError(f"need T > N + L, got T={T}, N={N}, L={L}")

    X = np.column_stack([np.ones(T), factors.to_numpy()])
    Y = excess.to_numpy()
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    alpha = B[0]
    resid = Y - X @ B

    sigma = resid.T @ resid / T
    mu = factors.mean().to_numpy()
    omega = np.atleast_2d(np.cov(factors.to_numpy(), rowvar=False, ddof=0))

    quad_alpha = alpha @ np.linalg.solve(sigma, alpha)
    sharpe2 = mu @ np.linalg.solve(omega, mu)
    stat = (T - N - L) / N * quad_alpha / (1 + sharpe2)
    df1, df2 = N, T - N - L

    return GRSResult(
        stat=float(stat),
        p_value=float(stats.f.sf(stat, df1, df2)),
        df1=df1,
        df2=df2,
        alpha=pd.Series(alpha, index=excess.columns),
        resid_sd=pd.Series(resid.std(axis=0, ddof=0), index=excess.columns),
    )


def run_all(
    excess: pd.DataFrame, factors: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run GRS for each model; return the summary table and the alphas."""
    summary, alphas = {}, {}
    for name, cols in MODELS.items():
        res = grs_test(excess, factors[cols])
        summary[name] = {
            "grs": res.stat,
            "p_value": res.p_value,
            "df1": res.df1,
            "df2": res.df2,
            "mean_abs_alpha_pct": res.alpha.abs().mean() * 100,
        }
        alphas[name] = res.alpha * 100
    summary = pd.DataFrame(summary).T.rename_axis("model")
    summary[["df1", "df2"]] = summary[["df1", "df2"]].astype(int)
    alphas = pd.DataFrame(alphas).rename_axis("portfolio")
    return summary, alphas


def main() -> None:
    excess, factors = load_sample()
    summary, alphas = run_all(excess, factors)

    TABLES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES / "grs.csv", float_format="%.6g")
    alphas.to_csv(TABLES / "alphas_pct.csv", float_format="%.4f")

    print(
        f"Sample {excess.index[0]:%Y-%m} to {excess.index[-1]:%Y-%m}, "
        f"T={len(excess)}, N={excess.shape[1]}"
    )
    print(summary.round(4).to_string())
    print(
        f"Wrote {(TABLES / 'grs.csv').relative_to(ROOT)}, "
        f"{(TABLES / 'alphas_pct.csv').relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
