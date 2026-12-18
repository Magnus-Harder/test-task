from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_task.github_submission import attachment_urls, parse_issue_form
from test_task.submission import SubmissionError, load_submission

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "simulation" / "test_public.csv"


@pytest.fixture
def filled(tmp_path):
    df = pd.read_csv(PUBLIC)
    df["predicted_target"] = 50.0
    df["lower_bound"] = 10.0
    df["upper_bound"] = 200.0
    df["predicted_flipflop_prob"] = 0.3

    def write(mutate=lambda d: d):
        path = tmp_path / "sub.csv"
        mutate(df.copy()).to_csv(path, index=False)
        return path

    return write


def test_valid(filled):
    preds = load_submission(filled(), PUBLIC)
    assert len(preds) == 500 and np.isfinite(preds.to_numpy()).all()


def test_flipflop_prob_optional(filled):
    preds = load_submission(filled(lambda d: d.assign(predicted_flipflop_prob=np.nan)), PUBLIC)
    assert preds["predicted_flipflop_prob"].isna().all()


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.drop(columns="upper_bound"), "Missing column"),
        (lambda d: d.iloc[:-1], "Expected 500 rows"),
        (lambda d: d.sample(frac=1, random_state=0), "differs from test_public"),
        (lambda d: d.assign(lower_bound=0.0), "must be > 0"),
        (lambda d: d.assign(lower_bound=300.0), "`lower_bound` > `upper_bound`"),
        (lambda d: d.assign(predicted_flipflop_prob=1.5), "in [0, 1]"),
        (lambda d: d.assign(predicted_target="abc"), "non-numeric"),
        (lambda d: d.assign(upper_bound=np.where(d.index == 3, np.nan, 200.0)), "file rows 5"),
    ],
)
def test_invalid(filled, mutate, message):
    with pytest.raises(SubmissionError, match=message.replace("[", r"\[").replace("]", r"\]")):
        load_submission(filled(mutate), PUBLIC)


ISSUE_BODY = """### Submission name

My model

### Method description

_No response_

### Submission file

[test_public.csv](https://github.com/user-attachments/files/12345/test_public.csv)
"""


def test_parse_issue_form():
    f = parse_issue_form(ISSUE_BODY)
    assert f["Submission name"] == "My model"
    assert f["Method description"] == ""
    assert attachment_urls(f["Submission file"], "owner/repo") == [
        "https://github.com/user-attachments/files/12345/test_public.csv"
    ]


def test_only_github_hosted_attachments():
    text = "https://evil.example.com/x.csv https://github.com/other/repo/files/1/x.csv"
    assert attachment_urls(text, "owner/repo") == []
    assert attachment_urls("https://github.com/owner/repo/files/9/a.csv", "owner/repo")
