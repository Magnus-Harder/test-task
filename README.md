# Cross-Source Regression with Uncertainty

Predict a positive continuous target from six noisy, heavily-missing predictors. **The task is knowing how to choose you interval.**
Submit a point prediction and an interval; the interval is what we rank.

## Files

| file | rows | columns |
|---|---|---|
| `train.csv` | 1500 | `feature_0…5`, `class`, `flipflop`, `target_noisy` |
| `test_public.csv` | 500 | `feature_0…5`, `class`, + 4 empty submission columns |
| `test.csv` | 500 | evaluator key — holds `flipflop` and `target_true` |

No `id` column: the two test files are row-aligned and scoring joins on row
order, so don't sort, filter, or reorder.

## Columns

**`feature_0…5`** — positive, same scale as the target. Not interchangeable and
not independent: they carry latent structure recoverable from the data, and
finding it is part of the task. Each fature is present 85 / 90 / 15 / 45 / 35 / 31% of the
time; just 0.8% of rows have all six, every row has at least one.

**`class`** — 19 levels, **not contiguous** (11 is absent, so `range(20)` breaks).
Class sizes run from 4 to 286 rows.

**`flipflop`** — a difficulty flag, **train only**, marking rows where an observed
feature value was inflated by a large multiplicative outlier process (28% of
rows).

**Target** — `target_noisy` is measured with error, `target_true` is what you're
predicting, and **only `target_noisy` is in train**.

## Submission

To be decided, currently probably based on submitting/sending a named excel file with the columns filled in. "Fill the four columns in `test_public.csv`, same rows, same order. **Predictions in raw units**, same scale as `target_noisy`: `predicted_target`, `lower_bound`,
`upper_bound` (90% interval), and `predicted_flipflop_prob` ∈ [0,1].

## Metrics

Computed in natural-log space (you submit raw units; the evaluator takes logs).
$y_i$ = true target, $\hat y_i$ = prediction, $[l_i, u_i]$ = interval, $\alpha=0.1$ the confidence.

**MIS** — the ranked metric: interval width plus a $2/\alpha$ penalty on misses, minimised exactly at the true quantiles.

$$\mathrm{MIS} = \frac{1}{n}\sum_{i=1}^{n}\Big[(u_i - l_i) + \frac{2}{\alpha}(l_i - y_i)_+ + \frac{2}{\alpha}(y_i - u_i)_+\Big], \qquad (x)_+ = \max(x, 0)$$

**Coverage** — fraction of targets inside the interval; should sit near 0.90.

$$\mathrm{Coverage} = \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\{\,l_i \le y_i \le u_i\,\}$$

**Width** — mean interval width.

$$\mathrm{Width} = \frac{1}{n}\sum_{i=1}^{n}(u_i - l_i)$$

**GMFE** — geometric mean fold error.

$$\mathrm{GMFE} = \exp\!\Big(\frac{1}{n}\sum_{i=1}^{n}\big|\hat y_i - y_i\big|\Big)$$

**Cross-entropy** — scores `predicted_flipflop_prob` against the held-out flag $z_i$; not ranked.

$$\mathrm{CE} = -\frac{1}{n}\sum_{i=1}^{n}\Big[z_i \log \hat p_i + (1 - z_i)\log(1 - \hat p_i)\Big]$$


## Baseline

Bayesian ridge on the mean-imputed log features, missing indicators and a class
one-hot, with intervals taken from the posterior predictive.

| | MIS | Coverage | Width | GMFE | CE |
|---|---|---|---|---|---|
| BayesianRidge | 2.653 | 0.924 | 2.14 | 1.52 | 0.565 |

Flip probability is a constant at the training base rate (0.285).