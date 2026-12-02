#!/bin/bash
# Runs under set -u. Nothing here reads a declared input; train.py reads them from the environment.
# The same script serves training and prediction: the SDK reads TAMARIND_MODE=predict and
# @tm.training_run then serves the registered model (predictor.py) instead of training one.
set -euo pipefail
cd /app
exec /opt/miniforge3/envs/kermt/bin/python train.py
