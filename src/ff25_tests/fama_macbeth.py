"""Fama-MacBeth (1973) risk premia with Shanken (1992) standard errors."""

import numpy as np
import pandas as pd
from linearmodels.asset_pricing import LinearFactorModel

from ff25_tests.paths import ROOT, TABLES
from ff25_tests.sample import MODELS, load_sample


def first_pass(
    excess: pd.DataFrame, factors: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Time-series regressions; return betas (N x L) and residuals (T x N)."""
    T = len(excess)
    X = np.column_stack([np.ones(T), factors.to_numpy()])
    B, *_ = np.linalg.lstsq(X, excess.to_numpy(), rcond=None)
    return B[1:].T, excess.to_numpy() - X @ B


def fama_macbeth(excess: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Monthly cross-sectional regressions of excess returns on full-sample betas.

    Returns the T x (1 + L) panel of monthly estimates; column ``const`` is the
    zero-beta excess return.
    """
    betas, _ = first_pass(excess, factors)
    Z = np.column_stack([np.ones(len(betas)), betas])
    G, *_ = np.linalg.lstsq(Z, excess.to_numpy().T, rcond=None)
    return pd.DataFrame(G.T, index=excess.index, columns=["const", *factors.columns])


def shanken_se(
    excess: pd.DataFrame, factors: pd.DataFrame, premia: pd.Series
) -> tuple[pd.Series, float]:
    """Shanken-corrected standard errors and the correction term c.

    Var = [(1 + c) A Sigma A' + Sigma_f*] / T with A = (Z'Z)^-1 Z',
    c = lambda' Sigma_f^-1 lambda, and maximum-likelihood covariances.
    """
    T, N = excess.shape
    L = factors.shape[1]
    betas, resid = first_pass(excess, factors)
    sigma = resid.T @ resid / T
    Z = np.column_stack([np.ones(N), betas])
    A = np.linalg.solve(Z.T @ Z, Z.T)

    sigma_f = np.zeros((L + 1, L + 1))
    sigma_f[1:, 1:] = np.cov(factors.to_numpy(), rowvar=False, ddof=0)
    lam = premia.to_numpy()[1:]
    c = float(lam @ np.linalg.solve(sigma_f[1:, 1:], lam))

    cov = ((1 + c) * A @ sigma @ A.T + sigma_f) / T
    return pd.Series(np.sqrt(np.diag(cov)), index=premia.index), c


def run_all(
    excess: pd.DataFrame, factors: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Premia table (long) and model-level cross-sectional tests for each model."""
    premia_rows, model_rows = [], {}
    for name, cols in MODELS.items():
        f = factors[cols]
        lam_t = fama_macbeth(excess, f)
        premia = lam_t.mean()
        fm_se = lam_t.std(ddof=0) / np.sqrt(len(lam_t))
        sh_se, c = shanken_se(excess, f, premia)

        gmm = LinearFactorModel(excess, f, risk_free=True).fit(
            cov_type="robust", debiased=True
        )
        lm_premia = gmm.risk_premia.set_axis(premia.index)
        if not np.allclose(lm_premia, premia, rtol=0, atol=1e-10):
            raise ValueError(f"{name}: hand premia differ from linearmodels")
        lm_se = gmm.risk_premia_se.set_axis(premia.index)

        table = pd.DataFrame(
            {
                "premium_pct": premia * 100,
                "fm_se_pct": fm_se * 100,
                "shanken_se_pct": sh_se * 100,
                "t_shanken": premia / sh_se,
                "gmm_se_pct": lm_se * 100,
                "t_gmm": premia / lm_se,
                "factor_mean_pct": f.mean().reindex(premia.index) * 100,
            }
        )
        premia_rows.append(table.rename_axis("parameter").assign(model=name))

        j = gmm.j_statistic
        model_rows[name] = {
            "shanken_c": c,
            "j_stat": j.stat,
            "j_df": j.df,
            "j_p_value": j.pval,
        }

    premia = pd.concat(premia_rows).reset_index().set_index(["model", "parameter"])
    tests = pd.DataFrame(model_rows).T.rename_axis("model")
    tests["j_df"] = tests["j_df"].astype(int)
    return premia, tests


def main() -> None:
    excess, factors = load_sample()
    premia, tests = run_all(excess, factors)

    TABLES.mkdir(parents=True, exist_ok=True)
    premia.to_csv(TABLES / "fama_macbeth.csv", float_format="%.6g")
    tests.to_csv(TABLES / "cross_section_tests.csv", float_format="%.6g")

    print(premia.round(3).to_string())
    print()
    print(tests.round(4).to_string())
    print(
        f"Wrote {(TABLES / 'fama_macbeth.csv').relative_to(ROOT)}, "
        f"{(TABLES / 'cross_section_tests.csv').relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
