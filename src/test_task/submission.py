"""Loading and validating a filled-in ``test_public.csv``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [f"feature_{i}" for i in range(6)] + ["class"]
PREDICTION_COLUMNS = [
    "predicted_target",
    "lower_bound",
    "upper_bound",
    "predicted_flipflop_prob",
]
REQUIRED_PREDICTIONS = ["predicted_target", "lower_bound", "upper_bound"]
OPTIONAL_PREDICTIONS = ["predicted_flipflop_prob"]  # not ranked; may be left empty

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_ERRORS_SHOWN = 5


class SubmissionError(ValueError):
    """Raised when a submission file is malformed. The message is user-facing."""


def _rows(mask: np.ndarray) -> str:
    """Format offending row numbers (1-based, as in a spreadsheet, header = row 1)."""
    idx = np.flatnonzero(mask)
    shown = ", ".join(str(i + 2) for i in idx[:MAX_ERRORS_SHOWN])
    more = f" (+{len(idx) - MAX_ERRORS_SHOWN} more)" if len(idx) > MAX_ERRORS_SHOWN else ""
    return f"file rows {shown}{more}"


def read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise SubmissionError(
            f"File is {path.stat().st_size / 1e6:.1f} MB; the limit is "
            f"{MAX_FILE_BYTES / 1e6:.0f} MB. Submit only the filled test_public.csv."
        )
    try:
        return pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as exc:
        raise SubmissionError(f"Could not parse the file as CSV: {exc}") from None


def load_submission(path: str | Path, reference: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Read and validate a submission against the public test file.

    Returns a DataFrame with the four prediction columns as floats, in the
    original row order. Raises :class:`SubmissionError` with a readable message.
    """
    sub = read_csv(path)
    ref = reference if isinstance(reference, pd.DataFrame) else pd.read_csv(reference)
    errors: list[str] = []

    sub.columns = [str(c).strip() for c in sub.columns]
    missing = [c for c in FEATURE_COLUMNS + REQUIRED_PREDICTIONS if c not in sub.columns]
    if missing:
        raise SubmissionError(
            "Missing column(s): " + ", ".join(f"`{c}`" for c in missing)
            + ". Fill in the empty columns of test_public.csv without renaming them."
        )
    for c in OPTIONAL_PREDICTIONS:
        if c not in sub.columns:
            sub[c] = np.nan

    if len(sub) != len(ref):
        raise SubmissionError(
            f"Expected {len(ref)} rows (same as test_public.csv), got {len(sub)}."
        )

    # Row alignment: scoring joins on row order, so the inputs must be untouched.
    for c in FEATURE_COLUMNS:
        a = pd.to_numeric(sub[c], errors="coerce").to_numpy(float)
        b = ref[c].to_numpy(float)
        same = np.isclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
        if not same.all():
            raise SubmissionError(
                f"Column `{c}` differs from test_public.csv at {_rows(~same)}. "
                "Rows must not be sorted, filtered or edited: only fill the prediction columns."
            )

    preds = pd.DataFrame(index=sub.index)
    for c in PREDICTION_COLUMNS:
        values = pd.to_numeric(sub[c], errors="coerce")
        non_numeric = values.isna() & sub[c].notna()
        if non_numeric.any():
            errors.append(f"`{c}` has non-numeric values at {_rows(non_numeric.to_numpy())}.")
        preds[c] = values.astype(float)

    for c in REQUIRED_PREDICTIONS:
        v = preds[c].to_numpy()
        bad = ~np.isfinite(v)
        if bad.any():
            errors.append(f"`{c}` is empty or not finite at {_rows(bad)}.")
        nonpos = np.isfinite(v) & (v <= 0)
        if nonpos.any():
            errors.append(
                f"`{c}` must be > 0 (raw units, scored in log space) at {_rows(nonpos)}."
            )

    lo, hi = preds["lower_bound"].to_numpy(), preds["upper_bound"].to_numpy()
    inverted = np.isfinite(lo) & np.isfinite(hi) & (lo > hi)
    if inverted.any():
        errors.append(f"`lower_bound` > `upper_bound` at {_rows(inverted)}.")

    p = preds["predicted_flipflop_prob"].to_numpy()
    if np.isnan(p).all():
        pass  # optional column left empty -> cross-entropy not reported
    elif np.isnan(p).any():
        errors.append(
            "`predicted_flipflop_prob` must be filled for every row or left entirely empty; "
            f"missing at {_rows(np.isnan(p))}."
        )
    else:
        out_of_range = (p < 0) | (p > 1)
        if out_of_range.any():
            errors.append(f"`predicted_flipflop_prob` must be in [0, 1] at {_rows(out_of_range)}.")

    if errors:
        raise SubmissionError("\n".join(f"- {e}" for e in errors))
    return preds
