#!/usr/bin/env bash
# Publish the web app to a Hugging Face Space.
#
#   .venv/bin/hf auth login                          # once, with your own token
#   scripts/deploy_space.sh <hf-username>/spiral-test
#
# Only the files listed below are uploaded: the app code, the trained models
# and the two example drawings. Datasets (data/), real test sheets
# (examples/sheets, examples/phone) and local settings are never sent.
# Re-run it to update the Space.
set -euo pipefail

REPO="${1:?usage: scripts/deploy_space.sh <hf-username>/<space-name>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HF="$ROOT/.venv/bin/hf"

FILES=(
  app.py i18n.py requirements.txt
  spiral/__init__.py spiral/analyze.py spiral/cnn.py spiral/features.py
  spiral/lines.py spiral/locate.py spiral/preprocess.py
  scripts/predict.py
  models/features_lr.joblib models/healthy_reference.json
  models/cnn_fold0.pt models/cnn_fold1.pt models/cnn_fold2.pt models/cnn_fold3.pt models/cnn_fold4.pt
  examples/healthy_example.png examples/patient_example.jpg
)

cd "$ROOT"
for f in "${FILES[@]}"; do
  [[ -f "$f" ]] || { echo "missing $f (for models/cnn_fold*.pt run scripts/train_cnn.py first)" >&2; exit 1; }
done

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
for f in "${FILES[@]}"; do
  mkdir -p "$STAGE/$(dirname "$f")"
  cp "$f" "$STAGE/$f"
done
# The Space needs its settings block at the top of README.md; data credits go at the end.
cat space/README_header.md README.md space/README_credits.md > "$STAGE/README.md"

"$HF" repos create "$REPO" --type space --sdk gradio --public --exist-ok
"$HF" upload "$REPO" "$STAGE" . --repo-type space \
  --commit-message "Update app from $(git rev-parse --short HEAD)$(git diff --quiet || echo ' + local changes')"

echo
echo "Uploaded. The Space builds for a few minutes, then opens at:"
echo "  https://huggingface.co/spaces/$REPO"
