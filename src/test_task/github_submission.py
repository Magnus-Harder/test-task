"""Process a leaderboard submission opened as a GitHub issue.

Run by ``.github/workflows/score-submission.yml``. Everything comes from
environment variables, never from shell interpolation of the issue text:

    ISSUE_BODY, ISSUE_USER, ISSUE_NUMBER, ISSUE_URL   issue event fields
    GITHUB_REPOSITORY                                 owner/name
    ANSWER_KEY                                        decrypted test.csv path
    COMMENT_FILE                                      where to write the reply (markdown)
    GITHUB_OUTPUT                                     step outputs (status=scored|invalid)
    LEADERBOARD                                       optional, default docs/leaderboard.json
    SUBMISSION_FILE                                   optional, local file instead of downloading
                                                      (used by the test-suite only)

Exit code 0 for scored *and* invalid submissions (the reply explains); non-zero
only for internal errors, so a red workflow run always means "maintainer look".
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from .leaderboard import DEFAULT_LEADERBOARD, MAX_NAME, add_entry, clean_text, load, rank_of, save
from .score import DEFAULT_REFERENCE, markdown_table, score_file
from .submission import MAX_FILE_BYTES, SubmissionError

NAME_FIELD = "Submission name"
DESCRIPTION_FIELD = "Method description"
FILE_FIELD = "Submission file"
NO_RESPONSE = "_No response_"


def parse_issue_form(body: str) -> dict[str, str]:
    """Split an issue-form body (``### Heading\\n\\nvalue``) into {heading: value}."""
    fields: dict[str, str] = {}
    for block in re.split(r"^###[ \t]+", body or "", flags=re.M)[1:]:
        heading, _, value = block.partition("\n")
        value = value.strip()
        fields[heading.strip()] = "" if value == NO_RESPONSE else value
    return fields


def attachment_urls(text: str, repository: str) -> list[str]:
    """CSV attachment URLs uploaded to GitHub (only GitHub-hosted files are fetched)."""
    owner_repo = re.escape(repository)
    pattern = (
        r"https://github\.com/(?:user-attachments/files|" + owner_repo + r"/files)"
        r"/\d+/[^\s)\]\"'<>]+"
    )
    return [u for u in dict.fromkeys(re.findall(pattern, text or ""))]


def download(url: str, dest: Path, token: str | None = None) -> None:
    def fetch(headers: dict[str, str]) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "benchmark-scorer", **headers})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise SubmissionError(f"Attachment exceeds {MAX_FILE_BYTES // 1_000_000} MB.")
        return data

    try:
        data = fetch({})
    except urllib.error.HTTPError as exc:
        # Attachments on private repos need auth; public ones never do.
        if exc.code in (401, 403, 404) and token:
            data = fetch({"Authorization": f"Bearer {token}"})
        else:
            raise
    dest.write_bytes(data)


def _safe_inline(text: str) -> str:
    """Make user text harmless inside an issue comment (no pings, no code-span breakouts)."""
    return text.replace("`", "'").replace("@", "@\u200b")


def process(env: dict[str, str]) -> tuple[str, str]:
    """Return (status, markdown_comment). status is 'scored' or 'invalid'."""
    fields = parse_issue_form(env.get("ISSUE_BODY", ""))
    name = clean_text(fields.get(NAME_FIELD, ""), 10_000)  # normalise only; length checked below
    description = fields.get(DESCRIPTION_FIELD, "")
    user = env.get("ISSUE_USER", "unknown")
    number = env.get("ISSUE_NUMBER", "0")

    def invalid(msg: str) -> tuple[str, str]:
        return "invalid", (
            "### ❌ Submission could not be scored\n\n"
            f"{msg}\n\n"
            "This issue will be closed. Fix the problem and open a "
            "**new submission** issue — there is no limit on submissions."
        )

    if not name:
        return invalid(f"The **{NAME_FIELD}** field is empty.")
    if len(name) > MAX_NAME:
        return invalid(
            f"The **{NAME_FIELD}** is {len(name)} characters; the limit is {MAX_NAME}. "
            "Shorten it (put details in the method description)."
        )

    with tempfile.TemporaryDirectory() as tmp:
        if env.get("SUBMISSION_FILE"):
            path = Path(env["SUBMISSION_FILE"])
        else:
            urls = attachment_urls(fields.get(FILE_FIELD, ""), env.get("GITHUB_REPOSITORY", ""))
            if not urls:
                return invalid(
                    "No CSV attachment found in the **Submission file** field. Drag your filled "
                    "`test_public.csv` into that box so GitHub uploads it (the field should then "
                    "contain a `https://github.com/user-attachments/files/...` link)."
                )
            if len(urls) > 1:
                return invalid("Attach exactly **one** CSV file per submission.")
            if not urls[0].lower().endswith(".csv"):
                return invalid("The attachment must be a `.csv` file.")
            path = Path(tmp) / "submission.csv"
            try:
                download(urls[0], path, env.get("GITHUB_TOKEN"))
            except SubmissionError as exc:
                return invalid(str(exc))
            except (urllib.error.URLError, TimeoutError) as exc:
                return invalid(f"Could not download the attachment ({exc}).")

        try:
            metrics = score_file(
                path,
                key=env["ANSWER_KEY"],
                reference=env.get("REFERENCE", str(DEFAULT_REFERENCE)),
            )
        except SubmissionError as exc:
            return invalid(f"The file did not pass validation:\n\n{exc}")

    lb_path = Path(env.get("LEADERBOARD", str(DEFAULT_LEADERBOARD)))
    board = load(lb_path)
    entry = add_entry(
        board,
        entry_id=f"issue-{number}",
        name=name,
        user=user,
        description=description,
        url=env.get("ISSUE_URL", ""),
        metrics=metrics,
    )
    save(board, lb_path)
    rank = rank_of(board, entry["id"])

    cov = metrics["coverage"]
    note = ""
    if abs(cov - 0.9) > 0.05:
        note = (
            f"\n\n> **Note:** coverage is {cov:.3f}, far from the nominal 0.90 — "
            "intervals look " + ("too wide." if cov > 0.9 else "too narrow.")
        )
    return "scored", (
        f"### ✅ Scored: `{_safe_inline(entry['name'])}`\n\n"
        f"{markdown_table(metrics, 'this submission')}\n\n"
        f"**Rank {rank} of {len(board['entries'])}** by MIS (lower is better). "
        "The leaderboard page updates within a few minutes."
        f"{note}"
    )


def main() -> int:
    env = dict(os.environ)
    try:
        status, comment = process(env)
    except Exception as exc:  # internal failure: don't leak details, fail the run
        print(f"internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        status, comment = "error", (
            "### ⚠️ Internal error\n\nThe scorer failed for a reason unrelated to your file "
            "(probably). A maintainer has been notified via the failed workflow run."
        )
        code = 1
    else:
        code = 0

    Path(env.get("COMMENT_FILE", "comment.md")).write_text(comment + "\n")
    if "GITHUB_OUTPUT" in env:
        with open(env["GITHUB_OUTPUT"], "a") as fh:
            fh.write(f"status={status}\n")
    print(f"status={status}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
