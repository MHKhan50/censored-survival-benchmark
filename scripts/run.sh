#!/bin/bash
# Downloads the scikit-survival cohorts from its' GitHub repository (not committed), runs tests and the benchmark (about 1 minute).
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy pandas scipy scikit-learn pytest
PYTHONPATH=src python3 -m pytest -q tests
PYTHONPATH=src python3 -m survbench.run --repeats 20
