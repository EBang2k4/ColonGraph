#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 2 ]]; then
    echo 'Usage: CUDA_VISIBLE_DEVICES=0 bash run.sh /absolute/dataset /absolute/new_output'
    echo 'Fresh seed0: coarse100 + fine30000, cold reload, full TEST metrics, TRAIN/TEST render.'
    if [[ "${1:-}" == '--help' || "${1:-}" == '-h' ]]; then exit 0; fi
    exit 2
fi
DATASET_PATH="$(realpath "$1")"
RUN_PATH="$(realpath -m "$2")"
shift 2
if [[ $# -ne 0 ]]; then echo 'Unexpected arguments. Geometry evaluation is selected by the dataset adapter.' >&2; exit 2; fi
if [[ -e "$RUN_PATH" ]]; then echo 'Output already exists; use a fresh output directory.' >&2; exit 2; fi
source "$PACKAGE_ROOT/activate.sh"
cd "$PACKAGE_ROOT"
python -B scripts/verify_source.py
python -B -u tools/entry.py train -s "$DATASET_PATH" -m "$RUN_PATH"
for iteration in 1000 30000; do
    python -B tools/entry.py cold -s "$DATASET_PATH" -m "$RUN_PATH" --iteration "$iteration"
done
python -B -u tools/entry.py metrics -s "$DATASET_PATH" -m "$RUN_PATH"
python -B -u tools/entry.py render -s "$DATASET_PATH" -m "$RUN_PATH"
