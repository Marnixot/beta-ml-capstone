#!/bin/zsh
# Starts scripts/03_models.py with two extras:
#  1. DYLD_LIBRARY_PATH: lets LightGBM find the OpenMP library that ships with
#     scikit-learn (so no Homebrew install is needed on this Mac).
#  2. caffeinate -i: keeps the Mac from sleeping while the models train.
# Any arguments are passed on, e.g.  ./run_models.sh --years 2000 2000
# Output is shown on screen and also saved to logs/models_<date-time>.log.

cd "$(dirname "$0")"                              # go to the project folder
mkdir -p logs
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs"
LOG="logs/models_$(date +%Y%m%d_%H%M).log"
# caffeinate runs alongside and stops when this script ends (-w = watch this
# script's process). It must not start Python itself: macOS removes
# DYLD_LIBRARY_PATH from programs started by system tools like caffeinate.
caffeinate -i -w $$ &
.venv/bin/python -u scripts/03_models.py "$@" 2>&1 | tee "$LOG"
