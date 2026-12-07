#!/usr/bin/env bash
# Sequential single-5090 experiments after search_gains.py has finished SANA.
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:scripts:vendor/deepcompressor
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
py=.venv/bin/python
test -s results/sana/direct_fid_v1/latency.json
if ! test -s results/sana/direct_fid_v1/trajectory_layers_search24/report.json; then
    "$py" scripts/fid_research/diagnose_sana_trajectories.py --layer-probe
fi
if ! test -s results/sana/native_repeat_probe.json; then
    "$py" scripts/fid_research/probe_native_repeat.py --output results/sana/native_repeat_probe.json
fi
if ! test -s results/sana/deterministic_down_pilot16/latency.json; then
    PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" "$py" scripts/fid_research/pilot_deterministic_down.py
fi
if test -s artifacts/models/flux_dev_native/verified.json; then
    "$py" scripts/run_flux_dev.py encode --manifest artifacts/data/search.json --limit 4
    for kind in bf16 native; do
        "$py" scripts/run_flux_dev.py generate --manifest artifacts/data/search.json --limit 4 --kind "$kind" --output "results/flux_dev/smoke/$kind"
    done
fi
for panel in anchor1000 search400; do
    "$py" scripts/run_experiments.py encode --model pixart --manifest "results/fid_protocol/$panel.json" --encoder-override "$PWD/artifacts/models/flux/text_encoder_2"
done
"$py" scripts/fid_research/pixart_bias_search.py
"$py" scripts/fid_research/plot_fid_latency.py
export OPENBLAS_NUM_THREADS=1
"$py" scripts/fid_research/search_flux_gains.py --model schnell --train-base custom \
    --custom-source results/flux/search1024/custom_svd_iter_r32/config.json \
    --search-count 128 --confirm-count 256 --rounds 2 --output results/flux/direct_fid_gains_v1
"$py" scripts/fid_research/plot_fid_latency.py
"$py" scripts/fid_research/search_flux_gains.py --model dev --train-base official \
    --search-count 128 --confirm-count 256 --rounds 2 --output results/flux_dev/direct_fid_gains_v1
"$py" scripts/fid_research/plot_fid_latency.py
