#!/bin/bash
# List APT training runs for a project.
# Usage: ./list_apt_runs.sh [project_name]
# If no project name is given, lists all projects and prompts for selection.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF=~/bransonlab/singularity/ampere_pycharm_vscode.sif

singularity exec "$SIF" python3 "$SCRIPT_DIR/deepnet/list_apt_runs.py" "$@"
