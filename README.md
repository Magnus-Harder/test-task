# Cross-Source Regression with Uncertainty

Predict a positive continuous target from six noisy, heavily-missing predictors. **The task is knowing how to choose you interval.**
Submit a point prediction and an interval; the interval is what we rank.

**Leaderboard: <https://magnus-harder.github.io/test-task/>**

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

Fill the four empty columns of `test_public.csv`, same rows, same order. **Predictions in raw units**,
same scale as `target_noisy`:

| column | meaning |
|---|---|
| `predicted_target` | point prediction, > 0 |
| `lower_bound`, `upper_bound` | 90% interval, > 0, `lower_bound` ≤ `upper_bound` |
| `predicted_flipflop_prob` | ∈ [0, 1]; optional; leave the whole column empty to skip the cross-entropy |

Do not rename columns, or sort, filter or reorder rows: scoring joins on row order, and the
feature columns must be unchanged.

### How to submit

1. Download `simulation/train.csv` and `simulation/test_public.csv`.
2. Fill in the prediction columns and save as CSV.
3. *(optional)* check the format locally:
   ```bash
   uv run benchmark-score my_submission.csv --check
   ```
4. Open a [new submission issue](https://github.com/Magnus-Harder/test-task/issues/new?template=submission.yml),
   give your entry a name, and drag the CSV into the **Submission file** box. Wait for the upload
   link to appear before submitting.
5. A bot scores the file within a minute or two, replies on the issue with your metrics and rank,
   closes it, and adds you to the [leaderboard](https://magnus-harder.github.io/test-task/).
   If the file is malformed the reply says which rows are wrong; fix it and open a new issue.

Submissions are unlimited and every one is scored on the full test set. The leaderboard is ranked
by MIS (lower is better).

### Run the scorer yourself

`test.csv` (the answer key) is not public, so the repo only holds an encrypted copy. Organisers
with the key can score locally:

```bash
uv sync
uv run benchmark-baseline                              # writes baselines/bayesian_ridge.csv
uv run benchmark-score baselines/bayesian_ridge.csv    # needs simulation/test.csv
uv run pytest                                          # end-to-end tests skip without the key
```

### Organiser setup

- Encrypt the key with `ANSWER_KEY_PASSPHRASE=... scripts/encrypt_key.sh` and commit
  `simulation/test.csv.gpg`. The plaintext `simulation/test.csv` is gitignored.
- Store the same passphrase as the repository secret `ANSWER_KEY_PASSPHRASE`.
- Enable GitHub Pages from `main`, folder `/docs`.
- If the data is regenerated, re-encrypt the key, re-run `uv run benchmark-baseline`, and rebuild
  `docs/leaderboard.json`: old entries were scored against the old key.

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

Bayesian ridge on the mean-imputed log features, missing indicators, the count of
observed features and a class one-hot, with intervals taken from the posterior
predictive (no conformal step). Implemented in `src/test_task/baseline.py`.

| | MIS | Coverage | Width | GMFE | CE |
|---|---|---|---|---|---|
| BayesianRidge | 2.653 | 0.924 | 2.14 | 1.52 | 0.565 |

Flip probability is a constant at the training base rate (0.285).