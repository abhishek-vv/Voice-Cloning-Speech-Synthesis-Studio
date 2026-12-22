#!/usr/bin/env bash
# ./run.sh            demo mode
# ./run.sh --real     real XTTS-v2 cloning (GPU)
cd "$(dirname "$0")" && python3 run.py "$@"
