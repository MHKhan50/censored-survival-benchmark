#!/bin/bash
# Adds a random survival forest to the benchmark (20 splits x 4 cohorts; CPU, about 30-60 minutes on an M4).
# Writes results/summary_rsf.json (results/summary.json from the main run is kept) and pushes it.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy pandas scipy scikit-learn scikit-survival pytest
PYTHONPATH=src python3 -m pytest -q tests
PYTHONPATH=src python3 -m survbench.run --repeats 20 --with-rsf
git add results/summary_rsf.json && git commit -qm "Results: random survival forest, 20 splits" && git push -q && echo done
