#!/usr/bin/env bash
# Small end-to-end check on the smoke subset (a few videos per class): preprocessing, template, tests, a 300-iteration
# probe and one short training run of the proposed model. Each step is idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY scripts/preprocess.py --set FFc23 --subset smoke --workers 8
$PY scripts/preprocess.py --set CDFv2 --subset smoke --workers 8
$PY scripts/build_template.py --manifest data/manifests/smoke_ffc23.csv --out datasets/derived/templates/sdf_BT_smoke.npy
$PY -m pytest -q tests/
$PY -m src.train --config configs/base.yaml configs/conditions/C13.yaml configs/smoke.yaml --probe 300 --run-id smoke_probe_C13
$PY -m src.train --config configs/base.yaml configs/conditions/C13.yaml configs/smoke.yaml --set train.epochs=1 --run-id smoke_C13_1ep
