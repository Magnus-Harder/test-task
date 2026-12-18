#!/usr/bin/env bash
# Encrypt the answer key so it can be committed to the public repo.
#
#   ANSWER_KEY_PASSPHRASE='a long random string' scripts/encrypt_key.sh
#
# Then add the same passphrase as a repository secret named ANSWER_KEY_PASSPHRASE
# (Settings -> Secrets and variables -> Actions), and commit simulation/test.csv.gpg.
# The plaintext simulation/test.csv is gitignored and must never be committed.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANSWER_KEY_PASSPHRASE:?set ANSWER_KEY_PASSPHRASE}"
src=${1:-simulation/test.csv}
dst=${2:-simulation/test.csv.gpg}
printf '%s' "$ANSWER_KEY_PASSPHRASE" | gpg --batch --yes --quiet --pinentry-mode loopback \
  --passphrase-fd 0 --symmetric --cipher-algo AES256 --output "$dst" "$src"
echo "wrote $dst"
