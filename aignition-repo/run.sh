#!/usr/bin/env bash
# ============================================================
# AIgnition 3.0 — Probabilistic Revenue Forecasting Pipeline
# NetElixir Hackathon 2026
#
# Usage:
#   ./run.sh [DATA_DIR] [MODEL_PATH] [OUTPUT_PATH]
#
# Defaults (for local runs):
#   DATA_DIR    = ./data
#   MODEL_PATH  = ./pickle/model.pkl
#   OUTPUT_PATH = ./output/predictions.csv
# ============================================================

set -euo pipefail

DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

echo "============================================"
echo " AIgnition 3.0 — Revenue Forecasting Pipeline"
echo "============================================"
echo " DATA_DIR    : $DATA_DIR"
echo " MODEL_PATH  : $MODEL_PATH"
echo " OUTPUT_PATH : $OUTPUT_PATH"
echo ""

# Ensure output directory exists
mkdir -p "$(dirname "$OUTPUT_PATH")"

# ── Step 1: Generate features from raw channel CSVs
echo "[1/2] Generating features from $DATA_DIR ..."
python src/generate_features.py \
    --data-dir "$DATA_DIR" \
    --out features.parquet

echo ""

# ── Step 2: Load pickled model and produce probabilistic forecasts
echo "[2/2] Running forecasting model from $MODEL_PATH ..."
python src/predict.py \
    --features features.parquet \
    --model    "$MODEL_PATH" \
    --output   "$OUTPUT_PATH"

echo ""
echo "============================================"
echo " Done. Predictions written to: $OUTPUT_PATH"
echo "============================================"
