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
run_stage() {
    local label=$1 marker=$2
    shift 2
    if [[ -n "$current" || -v "attempted[$label]" || -s "$marker" ]]; then
        return 0
    fi
    current=$label
    attempted[$label]=1
    echo "START $label $(date -Ins)"
    if "$@" && [[ -s "$marker" ]]; then
        echo "COMPLETE $label $(date -Ins)"
        if ! "$py" "$dir/plot_fid_latency.py"; then
            echo "Could not refresh figure after $label" >&2
            errors=$((errors + 1))
        fi
    else
        echo "INCOMPLETE $label $(date -Ins)" >&2
        errors=$((errors + 1))
    fi
}
while :; do
    current=''
    export OPENBLAS_NUM_THREADS=3
    source "$dir/direct_stages.bash"
    [[ -n "$current" ]] || break
done
exit "$errors"
