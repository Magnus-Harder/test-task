"""BayesianRidge baseline.

Bayesian ridge on the mean-imputed log features, missing indicators and a class
one-hot; 90% intervals from the Gaussian posterior predictive (in log space).
The flip-flop probability is a constant at the training base rate.

Usage::

    uv run benchmark-baseline                       # writes baselines/bayesian_ridge.csv
    uv run benchmark-baseline --out my_preds.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import BayesianRidge

from .metrics import ALPHA

ROOT = Path(__file__).resolve().parents[2]
FEATURES = [f"feature_{i}" for i in range(6)]


class Featurizer:
    """log -> mean-impute (train means) + missing indicators + class one-hot."""

    def fit(self, df: pd.DataFrame) -> "Featurizer":
        self.log_means = np.log(df[FEATURES]).mean()
        self.classes = np.sort(df["class"].unique())
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        logx = np.log(df[FEATURES])
        missing = logx.isna().astype(float).to_numpy()
        imputed = logx.fillna(self.log_means).to_numpy()
        onehot = (df["class"].to_numpy()[:, None] == self.classes[None, :]).astype(float)
        return np.hstack([imputed, missing, onehot])


def predict(train: pd.DataFrame, test: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    feat = Featurizer().fit(train)
    model = BayesianRidge()
    model.fit(feat.transform(train), np.log(train["target_noisy"].to_numpy()))

    mu, sd = model.predict(feat.transform(test), return_std=True)  # posterior predictive
    z = norm.ppf(1 - alpha / 2)
    return pd.DataFrame(
        {
            "predicted_target": np.exp(mu),
            "predicted_flipflop_prob": float(train["flipflop"].astype(bool).mean()),
            "lower_bound": np.exp(mu - z * sd),
            "upper_bound": np.exp(mu + z * sd),
        },
        index=test.index,
    )


def fill_public(train_path: Path, public_path: Path, out_path: Path) -> pd.DataFrame:
    train = pd.read_csv(train_path)
    public = pd.read_csv(public_path)
    preds = predict(train, public)
    for c in preds.columns:
        public[c] = preds[c]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    public.to_csv(out_path, index=False)
    return public


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "simulation" / "train.csv")
    ap.add_argument("--public", type=Path, default=ROOT / "simulation" / "test_public.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "baselines" / "bayesian_ridge.csv")
    args = ap.parse_args(argv)
    fill_public(args.train, args.public, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
