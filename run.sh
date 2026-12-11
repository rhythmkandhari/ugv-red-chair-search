#!/usr/bin/env bash
# One-command run that works from any terminal, even with conda active:  ./run.sh --seed 7 [--gui]
here="$(cd "$(dirname "$0")" && pwd)"
export PATH=/opt/ros/humble/bin:/usr/bin:/bin
unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
source "$here/../install/setup.bash" 2>/dev/null
export PYTHONPATH="$PYTHONPATH:$here/ugv_search"
export YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
cd "$here" && exec /usr/bin/python3 run.py "$@"
