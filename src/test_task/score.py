"""Score a filled-in test_public.csv against the answer key.

Usage::

    uv run benchmark-score my_submission.csv
    uv run benchmark-score my_submission.csv --key simulation/test.csv --json out.json
    uv run benchmark-score my_submission.csv --check     # format check only, no key needed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import compute_metrics
from .submission import SubmissionError, load_submission

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KEY = ROOT / "simulation" / "test.csv"
DEFAULT_REFERENCE = ROOT / "simulation" / "test_public.csv"

LABELS = {
    "mis": "MIS",
    "coverage": "Coverage",
    "width": "Width",
    "gmfe": "GMFE",
    "cross_entropy": "CE",
}


def score_file(
    submission: str | Path,
    key: str | Path | pd.DataFrame = DEFAULT_KEY,
    reference: str | Path | pd.DataFrame = DEFAULT_REFERENCE,
) -> dict[str, float | None]:
    """Validate ``submission`` and return its metrics. Raises SubmissionError."""
    preds = load_submission(submission, reference)
    truth = key if isinstance(key, pd.DataFrame) else pd.read_csv(key)
    if len(truth) != len(preds):
        raise RuntimeError("Answer key and public test file have different lengths.")

    prob = preds["predicted_flipflop_prob"].to_numpy()
    has_prob = not np.isnan(prob).all()
    return compute_metrics(
        target_true=truth["target_true"].to_numpy(float),
        predicted_target=preds["predicted_target"].to_numpy(),
        lower_bound=preds["lower_bound"].to_numpy(),
        upper_bound=preds["upper_bound"].to_numpy(),
        flipflop=truth["flipflop"].astype(bool).to_numpy() if has_prob else None,
        predicted_flipflop_prob=prob if has_prob else None,
    )


def format_value(name: str, value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value:.3f}" if name != "width" else f"{value:.2f}"


def markdown_table(metrics: dict[str, float | None], name: str = "") -> str:
    head = "| " + " | ".join([""] + [LABELS[k] for k in LABELS]) + " |"
    sep = "|" + "---|" * (len(LABELS) + 1)
    row = "| " + " | ".join([name] + [format_value(k, metrics[k]) for k in LABELS]) + " |"
    return "\n".join([head, sep, row])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission", type=Path, help="filled-in test_public.csv")
    ap.add_argument("--key", type=Path, default=DEFAULT_KEY, help="answer key (test.csv)")
    ap.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="test_public.csv")
    ap.add_argument("--json", type=Path, help="also write metrics as JSON here")
    ap.add_argument("--check", action="store_true", help="only validate the file format")
    args = ap.parse_args(argv)

    try:
        if args.check:
            load_submission(args.submission, args.reference)
            print(f"{args.submission}: format OK")
            return 0
        metrics = score_file(args.submission, args.key, args.reference)
    except SubmissionError as exc:
        print(f"Invalid submission:\n{exc}", file=sys.stderr)
        return 1

    print(markdown_table(metrics, args.submission.stem))
    if args.json:
        args.json.write_text(json.dumps(metrics, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
