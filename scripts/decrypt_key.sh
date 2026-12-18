#!/usr/bin/env bash
# Decrypt the answer key (used by the GitHub workflows).
#
#   ANSWER_KEY_PASSPHRASE=... scripts/decrypt_key.sh OUTPUT_PATH
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANSWER_KEY_PASSPHRASE:?set ANSWER_KEY_PASSPHRASE}"
out=${1:?usage: decrypt_key.sh OUTPUT_PATH}
src=${2:-simulation/test.csv.gpg}
printf '%s' "$ANSWER_KEY_PASSPHRASE" | gpg --batch --yes --quiet --pinentry-mode loopback \
  --passphrase-fd 0 --decrypt --output "$out" "$src"
