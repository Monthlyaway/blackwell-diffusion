#!/usr/bin/env bash
# Re-read the stage list at every GPU handoff to allow new experiments without interrupting a generation.
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTHONPATH=src:scripts:vendor/deepcompressor
py=.venv/bin/python
dir=scripts/fid_research
declare -A attempted=()
errors=0
while :; do
    current=''
    export OPENBLAS_NUM_THREADS=3
    source "$dir/direct_stages.bash"
    [[ -n "$current" ]] || break
done
exit "$errors"
