# Testing CAPM, FF3, and FF5 on the Fama-French 25 portfolios

Time-series (GRS) and cross-sectional (Fama-MacBeth) tests of three factor models on the 25 value-weighted size and book-to-market portfolios, July 1963 to October 2026.

## Question

Do the CAPM, the Fama-French three-factor model (FF3), and the five-factor model (FF5) price the 25 size/book-to-market portfolios? Two complementary tests:

1. **Time series.** Are the 25 intercepts from regressions of portfolio excess returns on the factors jointly zero? (Gibbons, Ross, and Shanken, 1989)
2. **Cross section.** Do factor betas earn risk premia equal to the factors' average returns, with a zero intercept? (Fama and MacBeth, 1973, with Shanken, 1992, standard errors)

## Data

All data come from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) and are downloaded by the pipeline; nothing is redistributed in this repository.

| File | Use |
|---|---|
| `25_Portfolios_5x5_CSV.zip` | Average value-weighted monthly returns, 5 size x 5 B/M portfolios |
| `F-F_Research_Data_5_Factors_2x3_CSV.zip` | Mkt-RF, SMB, HML, RMW, CMA, and the risk-free rate |
| `F-F_Research_Data_Factors_CSV.zip` | Three factors (downloaded and parsed for reference) |

The sample is July 1963 (the start of the five-factor data) to October 2026, T = 760 months, N = 25 portfolios. Raw files are cached in `data/raw/` with a manifest of SHA-256 checksums and download times. Portfolios are labeled `s{size}b{bm}`, so `s1b1` is small-growth and `s5b5` is big-value.

## Method

**Time-series regressions and GRS.** For each portfolio *i* and model with *L* factors,

$$R^e_{i,t} = \alpha_i + \beta_i' f_t + \varepsilon_{i,t}.$$

The GRS statistic tests $H_0: \alpha_1 = \dots = \alpha_N = 0$:

$$\text{GRS} = \frac{T-N-L}{N}\,\frac{\hat\alpha'\hat\Sigma^{-1}\hat\alpha}{1+\bar f'\hat\Omega^{-1}\bar f} \sim F(N,\,T-N-L),$$

with maximum-likelihood (divide-by-T) residual and factor covariance matrices, as the exact F distribution requires.

**Fama-MacBeth.** Full-sample betas from the time-series regressions, then for each month a cross-sectional regression

$$R^e_{i,t} = \gamma_{0,t} + \hat\beta_i'\lambda_t + \eta_{i,t}.$$

Premia are time-series averages of the monthly estimates. Standard errors are reported three ways: plain Fama-MacBeth; Shanken (1992) errors-in-variables correction in the form $\operatorname{Var}(\hat\theta) = [(1+c)A\hat\Sigma A' + \hat\Sigma_f^*]/T$ with $c = \hat\lambda'\hat\Sigma_f^{-1}\hat\lambda$; and heteroskedasticity-robust GMM standard errors from `linearmodels` (`LinearFactorModel`, `risk_free=True`). The hand-computed premia are checked against `linearmodels` on every run, and the GMM J test of zero pricing errors is reported alongside GRS.

## Results

![Average realized vs predicted excess returns](results/figures/realized_vs_predicted.png)

Predicted returns are $\hat\beta_i'\bar f$; the vertical distance from the 45-degree line is each portfolio's alpha.

**Time-series tests** (`results/tables/grs.csv`, `cross_section_tests.csv`)

| Model | GRS | p-value | Mean \|alpha\| (%/mo) | GMM J | J p-value |
|---|---:|---:|---:|---:|---:|
| CAPM | 4.27 | 3.8e-11 | 0.194 | 74.6 | 2.3e-7 |
| FF3 | 3.76 | 3.0e-9 | 0.089 | 63.5 | 3.8e-6 |
| FF5 | 3.31 | 1.3e-7 | 0.091 | 46.2 | 4.6e-4 |

**Fama-MacBeth risk premia, %/month** (`results/tables/fama_macbeth.csv`; t-statistics with Shanken / GMM standard errors)

| | CAPM | FF3 | FF5 | Factor mean |
|---|---:|---:|---:|---:|
| Intercept | 1.16 (3.14 / 2.92) | 1.16 (4.41 / 4.21) | 1.07 (3.90 / 3.37) | |
| Mkt-RF | -0.37 (-0.93 / -0.88) | -0.56 (-1.82 / -1.72) | -0.51 (-1.60 / -1.40) | 0.60 |
| SMB | | 0.17 (1.49 / 1.49) | 0.25 (2.25 / 2.27) | 0.18 |
| HML | | 0.33 (2.98 / 2.98) | 0.30 (2.72 / 2.68) | 0.30 |
| RMW | | | 0.43 (2.37 / 1.97) | 0.24 |
| CMA | | | -0.11 (-0.58 / -0.45) | 0.25 |

Main findings:

- **All three models are rejected** by both GRS and J. FF3 halves the average absolute alpha relative to the CAPM, but GRS falls much less because FF3 also shrinks residual variance, so the remaining alphas are measured more precisely.
- **Small-growth is the persistent failure.** Its alpha is -0.52%/month under the CAPM and -0.27%/month under FF5 (t of roughly 3.3), the largest in the grid.
- **The market premium is negative and insignificant, with an intercept near 1.1%/month.** Market betas of the 25 portfolios are all close to one, so the cross-sectional regression cannot separate the intercept from the market premium; their sum, about 0.6 to 0.8%/month, is close to the average portfolio return.
- **HML is priced consistently with the model:** its premium matches its factor mean. RMW's premium is significant with Shanken errors but borderline with GMM errors; CMA's is wrong-signed and insignificant.
- **Shanken corrections are small** (c = 0.007, 0.031, 0.104). GMM robust standard errors are close to Shanken's for SMB and HML but 14 to 28% larger for the FF5 intercept, market, RMW, and CMA premia.

## Limitations

- GRS is exact only under i.i.d. normal residuals; Shanken's correction assumes homoskedasticity. The GMM standard errors relax the latter, and the gap between them is material for FF5.
- Betas are estimated once over the full sample and held constant.
- The 25 size/B/M portfolios have a strong factor structure, which makes cross-sectional fits easy to achieve and the tests weak against alternative models (Lewellen, Nagel, and Shanken, 2010). Adding industry or other test portfolios would be a natural extension.
- Value-weighted portfolios only, and one sample period; no subsample or out-of-sample analysis.
- GRS imposes that traded factors are priced at their sample means with a zero intercept, while the J test allows a zero-beta rate, so the two test related but different restrictions.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 and all dependency versions are pinned in `pyproject.toml` and `uv.lock`.

```bash
git clone https://github.com/eisaalloughani/ff25-factor-model-tests.git
cd ff25-factor-model-tests
uv sync
uv run ff25-tests
```

The pipeline downloads the French files, parses them to Parquet in `data/processed/`, and regenerates every table in `results/tables/` and the figure in `results/figures/`. Results depend on the French Data Library vintage; the committed results use data through October 2026.

## Repository layout

```
src/ff25_tests/
    paths.py          project paths
    download.py       French Data Library downloads and checksum manifest
    clean.py          parsing to tidy monthly tables
    sample.py         estimation sample and model definitions
    grs.py            time-series regressions and GRS
    fama_macbeth.py   Fama-MacBeth premia, Shanken and GMM standard errors, J test
    figure.py         realized vs predicted returns figure
    pipeline.py       runs everything (uv run ff25-tests)
results/              committed tables and figure
```

## References

- Fama, E. F., and J. D. MacBeth (1973). Risk, return, and equilibrium: Empirical tests. *Journal of Political Economy* 81(3), 607-636.
- Fama, E. F., and K. R. French (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics* 33(1), 3-56.
- Fama, E. F., and K. R. French (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1-22.
- Gibbons, M. R., S. A. Ross, and J. Shanken (1989). A test of the efficiency of a given portfolio. *Econometrica* 57(5), 1121-1152.
- Lewellen, J., S. Nagel, and J. Shanken (2010). A skeptical appraisal of asset pricing tests. *Journal of Financial Economics* 96(2), 175-194.
- Shanken, J. (1992). On the estimation of beta-pricing models. *Review of Financial Studies* 5(1), 1-33.
- Cochrane, J. H. (2005). *Asset Pricing*, revised edition. Princeton University Press.

## License

MIT. See `LICENSE`.
