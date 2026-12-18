"""Leaderboard storage (``docs/leaderboard.json``), read by the GitHub Pages site.

Usage (e.g. to (re)seed the baseline)::

    uv run benchmark-leaderboard add baselines/bayesian_ridge.csv \\
        --name "BayesianRidge" --user organisers --baseline \\
        --description "Bayesian ridge on mean-imputed log features..."
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from .metrics import RANK_METRIC
from .score import DEFAULT_KEY, DEFAULT_REFERENCE, markdown_table, score_file

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEADERBOARD = ROOT / "docs" / "leaderboard.json"
MAX_NAME = 100
MAX_DESCRIPTION = 280


def clean_text(text: str | None, limit: int) -> str:
    """Single-line, printable, length-capped text for display."""
    if not text:
        return ""
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
    text = re.sub(r"\s+", " ", text).strip()
    return text[: limit - 1] + "…" if len(text) > limit else text


def load(path: Path = DEFAULT_LEADERBOARD) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"rank_metric": RANK_METRIC, "updated": None, "entries": []}


def save(board: dict, path: Path = DEFAULT_LEADERBOARD) -> None:
    board["entries"].sort(key=lambda e: (e["metrics"][RANK_METRIC], e["submitted"]))
    board["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n")


def rank_of(board: dict, entry_id: str) -> int:
    ordered = sorted(board["entries"], key=lambda e: (e["metrics"][RANK_METRIC], e["submitted"]))
    return 1 + [e["id"] for e in ordered].index(entry_id)


def add_entry(
    board: dict,
    *,
    entry_id: str,
    name: str,
    user: str,
    metrics: dict,
    description: str = "",
    url: str = "",
    baseline: bool = False,
    tag: str = "",
    submitted: str | None = None,
) -> dict:
    """Add (or replace, if ``entry_id`` already exists) one leaderboard row."""
    entry = {
        "id": entry_id,
        "name": clean_text(name, MAX_NAME) or "unnamed",
        "user": clean_text(user, 39),
        "description": clean_text(description, MAX_DESCRIPTION),
        "url": url,
        "baseline": baseline,
        "tag": clean_text(tag, 20) or ("baseline" if baseline else ""),
        "submitted": submitted or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": {k: (None if v is None else round(float(v), 6)) for k, v in metrics.items()},
    }
    board["entries"] = [e for e in board["entries"] if e["id"] != entry_id] + [entry]
    return entry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="score a file and add it to the leaderboard")
    add.add_argument("submission", type=Path)
    add.add_argument("--name", required=True)
    add.add_argument("--user", default="organisers")
    add.add_argument("--description", default="")
    add.add_argument("--id", help="entry id (default: baseline-<name> or local-<name>)")
    add.add_argument("--baseline", action="store_true", help="mark as an organiser reference row")
    add.add_argument("--tag", default="", help='label shown on the row (default "baseline" with --baseline)')
    add.add_argument("--key", type=Path, default=DEFAULT_KEY)
    add.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    add.add_argument("--leaderboard", type=Path, default=DEFAULT_LEADERBOARD)
    args = ap.parse_args(argv)

    metrics = score_file(args.submission, args.key, args.reference)
    slug = re.sub(r"[^a-z0-9]+", "-", args.name.lower()).strip("-")
    board = load(args.leaderboard)
    entry = add_entry(
        board,
        entry_id=args.id or f"{'baseline' if args.baseline else 'local'}-{slug}",
        name=args.name,
        user=args.user,
        description=args.description,
        metrics=metrics,
        baseline=args.baseline,
        tag=args.tag,
    )
    save(board, args.leaderboard)
    print(markdown_table(metrics, entry["name"]))
    print(f"rank {rank_of(board, entry['id'])} of {len(board['entries'])} -> {args.leaderboard}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
