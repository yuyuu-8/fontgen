#!/bin/sh
# Последовательное обучение классификаторов (MPS общий, поэтому не параллельно)
set -e
cd "$(dirname "$0")/.."
for c in char_cnn char_cnn_v2 typeface_lat typeface_cyr mlp; do
  .venv/bin/python -m fontgen.train_classifiers configs/$c.yaml
done
# замороженный «судья» символов для всех оценок — v2 (веса классов, label smoothing)
mkdir -p checkpoints/judge_char
cp checkpoints/judge_char_cnn_v2/best.pt checkpoints/judge_char/best.pt
chmod a-w checkpoints/judge_char/best.pt
