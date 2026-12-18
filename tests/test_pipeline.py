"""End-to-end: baseline -> submission -> scoring -> leaderboard, as the Action runs it.

Needs the plaintext answer key at simulation/test.csv (decrypted in CI when the
ANSWER_KEY_PASSPHRASE secret is available); skipped otherwise.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from test_task import baseline, github_submission

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "simulation" / "test.csv"
needs_key = pytest.mark.skipif(not KEY.exists(), reason="answer key not available")

# Reproduced numbers for the BayesianRidge baseline on the current data.
EXPECTED = {"mis": 2.008, "coverage": 0.928, "width": 1.674, "gmfe": 1.429, "cross_entropy": 0.565}


@pytest.fixture(scope="module")
def baseline_csv(tmp_path_factory):
    out = tmp_path_factory.mktemp("baseline") / "bayesian_ridge.csv"
    baseline.fill_public(ROOT / "simulation/train.csv", ROOT / "simulation/test_public.csv", out)
    return out


@needs_key
def test_baseline_through_issue_pipeline(baseline_csv, tmp_path):
    lb = tmp_path / "leaderboard.json"
    lb.write_text(json.dumps({"rank_metric": "mis", "updated": None, "entries": []}))
    env = {
        "ISSUE_BODY": "### Submission name\n\nBayesianRidge baseline\n\n### Method description\n\n"
        "Bayesian ridge on log features\n\n### Submission file\n\n(local)\n",
        "ISSUE_USER": "tester",
        "ISSUE_NUMBER": "1",
        "ISSUE_URL": "https://github.com/owner/repo/issues/1",
        "ANSWER_KEY": str(KEY),
        "SUBMISSION_FILE": str(baseline_csv),
        "LEADERBOARD": str(lb),
    }
    status, comment = github_submission.process(env)
    assert status == "scored", comment
    assert "Rank 1 of 1" in comment

    board = json.loads(lb.read_text())
    (entry,) = board["entries"]
    assert entry["id"] == "issue-1" and entry["user"] == "tester"
    for k, v in EXPECTED.items():
        assert entry["metrics"][k] == pytest.approx(v, abs=1e-3), k

    # Resubmitting the same issue replaces its row rather than duplicating it.
    github_submission.process(env)
    assert len(json.loads(lb.read_text())["entries"]) == 1


@needs_key
def test_invalid_file_is_reported_not_crashed(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    env = {
        "ISSUE_BODY": "### Submission name\n\nx\n",
        "ANSWER_KEY": str(KEY),
        "SUBMISSION_FILE": str(bad),
        "LEADERBOARD": str(tmp_path / "lb.json"),
    }
    status, comment = github_submission.process(env)
    assert status == "invalid" and "Missing column" in comment
    assert not (tmp_path / "lb.json").exists()


def test_missing_attachment_is_reported(tmp_path):
    env = {"ISSUE_BODY": "### Submission name\n\nx\n\n### Submission file\n\nforgot it\n",
           "GITHUB_REPOSITORY": "owner/repo", "ANSWER_KEY": "unused"}
    status, comment = github_submission.process(env)
    assert status == "invalid" and "No CSV attachment" in comment


@needs_key
@pytest.mark.skipif(shutil.which("gpg") is None, reason="gpg not installed")
def test_key_encryption_roundtrip(tmp_path):
    env = {"ANSWER_KEY_PASSPHRASE": "test-passphrase", "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin"}
    enc, dec = tmp_path / "k.gpg", tmp_path / "k.csv"
    subprocess.run([ROOT / "scripts/encrypt_key.sh", KEY, enc], env=env, check=True)
    subprocess.run([ROOT / "scripts/decrypt_key.sh", dec, enc], env=env, check=True)
    assert dec.read_bytes() == KEY.read_bytes()
