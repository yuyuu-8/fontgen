#!/bin/sh
# Последовательное обучение классификаторов (MPS общий, поэтому не параллельно)
set -e
cd "$(dirname "$0")/.."
for c in char_cnn typeface_lat typeface_cyr mlp; do
  .venv/bin/python -m fontgen.train_classifiers configs/$c.yaml
done
