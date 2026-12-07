#!/bin/zsh
# Starts scripts/06_interpret.py with the LightGBM library path set and keeps
# the Mac awake (same approach as run_models.sh). Arguments are passed on,
# e.g.  ./run_interpret.sh figures   (only redraw the figures).
cd "$(dirname "$0")"
mkdir -p logs
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs"
LOG="logs/interpret_$(date +%Y%m%d_%H%M).log"
caffeinate -i -w $$ &        # stay awake while this script runs
.venv/bin/python -u scripts/06_interpret.py "$@" 2>&1 | tee "$LOG"
