#!/bin/bash
# Tuned comparison: every model's hyperparameters chosen by 3-fold cross-validation inside each training split
# (Cox penalty; GBM learning rate and leaves; RSF leaf size and features), 20 splits x 4 cohorts, with the forest.
# CPU only, about 1-2 hours on an M4. Writes results/summary_tuned.json and pushes it.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy pandas scipy scikit-learn scikit-survival pytest
PYTHONPATH=src python3 -m pytest -q tests
PYTHONPATH=src python3 -m survbench.run --repeats 20 --with-rsf --tune 2>&1 | grep -v -i -E "warning|grad\[|eta =|return self|raw_prediction|ret = a"
git add results/summary_tuned.json && git commit -qm "Results: tuned models (inner cross-validation), 20 splits" && git push -q && echo done
