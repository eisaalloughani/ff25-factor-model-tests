"""Average realized versus model-predicted excess returns on the 25 portfolios."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ff25_tests.paths import FIGURES, ROOT
from ff25_tests.sample import MODELS, load_sample

COLOR = "#257de0"
HIGHLIGHT = "#f47230"


def predicted_returns(excess: pd.DataFrame, factors: pd.DataFrame) -> pd.Series:
    """Model-implied mean excess returns, beta_i' E[f], from time-series betas."""
    T = len(excess)
    X = np.column_stack([np.ones(T), factors.to_numpy()])
    B, *_ = np.linalg.lstsq(X, excess.to_numpy(), rcond=None)
    return pd.Series(B[1:].T @ factors.mean().to_numpy(), index=excess.columns)


def plot(excess: pd.DataFrame, factors: pd.DataFrame) -> plt.Figure:
    realized = excess.mean() * 100
    fig, axes = plt.subplots(
        1, len(MODELS), figsize=(12, 4.2), sharex=True, sharey=True
    )
    lims = (0.0, 1.3)
    for ax, (name, cols) in zip(axes, MODELS.items(), strict=True):
        predicted = predicted_returns(excess, factors[cols]) * 100
        ax.plot(lims, lims, color="0.6", linewidth=1, zorder=1)
        ax.scatter(predicted, realized, color=COLOR, s=28, zorder=2)
        for p in ["s1b1", "s5b1"]:
            ax.scatter(predicted[p], realized[p], color=HIGHLIGHT, s=40, zorder=3)
            ax.annotate(
                p,
                (predicted[p], realized[p]),
                xytext=(5, -10),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_title(name)
        ax.set_xlabel("Predicted mean excess return (%/month)")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Realized mean excess return (%/month)")
    fig.suptitle(
        "Fama-French 25 size/BM portfolios, "
        f"{excess.index[0]:%Y-%m} to {excess.index[-1]:%Y-%m}"
    )
    fig.tight_layout()
    return fig


def main() -> None:
    excess, factors = load_sample()
    fig = plot(excess, factors)
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "realized_vs_predicted.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
