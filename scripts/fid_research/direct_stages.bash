# --no-plot is for receipts that feed no FID–latency figure.
run_stage() {
    local refresh=1
    if [[ $1 == --no-plot ]]; then
        refresh=0
        shift
    fi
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
        if [[ $refresh == 1 ]] && ! "$py" "$dir/plot_fid_latency.py"; then
            echo "Could not refresh figure after $label" >&2
            errors=$((errors + 1))
        fi
    else
        echo "INCOMPLETE $label $(date -Ins)" >&2
        errors=$((errors + 1))
    fi
}

# Ordered experiments. Each successful stage produces the indicated result.
sana_kv=results/sana/masked_kv_fid_transfer_v1
sana_centered=results/sana/centered_key_fid_v1
sana_local=results/sana/local_vs_image_fid_v1
if [[ -s "$sana_kv/calibration_receipt.json" ]]; then
    run_stage sana-masked-kv-fid128 "$sana_kv/selection.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_masked_kv_fid.py" search
fi
if [[ -s "$sana_kv/selection.json" && -s "$sana_centered/fid_protocol.json" ]]; then
    run_stage sana-centered-key-fid128 "$sana_centered/selection.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_centered_key_fid.py" search
fi
if [[ -s "$sana_kv/selection.json" && -s "$sana_local/implementation.json" ]]; then
    run_stage sana-local-vs-fid-select "$sana_local/selection.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_local_vs_fid_confirm.py" select
fi
if [[ -s "$sana_kv/selection.json" && -s "$sana_centered/selection.json" && -s "$sana_local/selection.json" ]]; then
    run_stage sana-masked-kv-fid400 "$sana_kv/completion.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_masked_kv_fid.py" confirm
fi
if [[ -s "$sana_local/selection.json" && -s "$sana_kv/completion.json" ]]; then
    run_stage sana-local-vs-image-fid400 "$sana_local/completion.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_local_vs_fid_confirm.py" confirm
fi
if [[ -s "$sana_centered/selection.json" && -s "$sana_kv/completion.json" ]]; then
    run_stage sana-centered-key-fid400 "$sana_centered/completion.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_centered_key_fid.py" confirm
fi
if [[ -s "$sana_centered/completion.json" && -s results/sana/matched_scope_confirm400_v1/implementation.json ]]; then
    run_stage sana-bf16-and-text-kv-bf16-400 results/sana/matched_scope_confirm400_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_scope400.py" run
fi
if [[ -s "$sana_centered/completion.json" ]]; then
    run_stage sana-native-export-check results/sana/fid_kv_deployment_check_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_export_check.py"
fi
if [[ -s "$sana_local/completion.json" && -s results/sana/matched_scope_confirm400_v1/completion.json &&
      -s results/sana/joint_objectives_scope400_v1/implementation.json ]]; then
    run_stage sana-objective-scope-joint400 results/sana/joint_objectives_scope400_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_joint400.py" measure
fi
sana_null=results/sana/null_value_fid_v1
if [[ -s "$sana_null/fit_receipt.json" && -s "$sana_null/fid_protocol.json" ]]; then
    run_stage sana-null-value-fid128 "$sana_null/selection.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_null_value_fid.py" search
fi
archive_winner=results/pixart/archive_screen_fid_v1/followup96
if [[ -s "$archive_winner/protocol.json" ]]; then
    run_stage pixart-archive-fid32-winner-generate96 "$archive_winner/gpu_complete.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=8 PYTHONPATH="$dir:$PYTHONPATH" "$py" "$dir/pixart_archive_winner96.py" gpu
fi
if [[ -s "$archive_winner/gpu_complete.json" ]]; then
    run_stage pixart-archive-fid32-winner-score96 "$archive_winner/completion.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 PYTHONPATH="$dir:$PYTHONPATH" "$py" "$dir/pixart_archive_winner96.py" score
fi
sana_public=results/sana/public_nvfp4_baseline_v1
sana_public_env=(env -u MKL_NUM_THREADS PYTHONPATH="$dir:$PYTHONPATH" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4)
if [[ -s "$sana_public/execution.json" ]]; then
    run_stage sana-public-nvfp4-smoke "$sana_public/smoke.json" \
        "${sana_public_env[@]}" "$py" "$dir/sana_public_nvfp4_eval.py" smoke
fi
if [[ -s "$sana_public/smoke.json" ]]; then
    run_stage sana-public-nvfp4-fid400 "$sana_public/completion.json" \
        "${sana_public_env[@]}" "$py" "$dir/sana_public_nvfp4_eval.py" run
fi
verify_native_comparison() {
    local folder=$1 script=$2 threads=$3
    env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' PYTHONPATH="$dir:$PYTHONPATH" OPENBLAS_NUM_THREADS="$threads" OMP_NUM_THREADS=2 \
        "$py" "$dir/$script" verify &&
        sha256sum "$folder/completion.json" > "$folder/verified.sha256.tmp" &&
        mv "$folder/verified.sha256.tmp" "$folder/verified.sha256"
}
if [[ -s "$archive_winner/completion.json" ]]; then
    run_stage pixart-archive-fid32-winner-verify96 "$archive_winner/verified.sha256" \
        verify_native_comparison "$archive_winner" pixart_archive_winner96.py 2
fi
if [[ -s "$sana_public/completion.json" ]]; then
    run_stage sana-public-nvfp4-fid400-verify "$sana_public/verified.sha256" \
        verify_native_comparison "$sana_public" sana_public_nvfp4_eval.py 4
fi
sana_bias=results/sana/public_bias_fid_v1
if [[ -s "$sana_bias/protocol.json" && -s "$sana_public/smoke.json" ]]; then
    run_stage sana-public-bias-fid80 "$sana_bias/selection.json" \
        "${sana_public_env[@]}" "$py" "$dir/sana_public_bias_fid.py" search
fi
verify_bias_selection() {
    "${sana_public_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_public_bias_fid.py" verify-search &&
        sha256sum "$sana_bias/selection.json" > "$sana_bias/search_verified.sha256.tmp" &&
        mv "$sana_bias/search_verified.sha256.tmp" "$sana_bias/search_verified.sha256"
}
if [[ -s "$sana_bias/selection.json" ]]; then
    run_stage sana-public-bias-verify80 "$sana_bias/search_verified.sha256" verify_bias_selection
fi
if [[ -s "$sana_bias/search_verified.sha256" && -s "$sana_public/verified.sha256" ]]; then
    run_stage sana-public-bias-fid400 "$sana_bias/completion.json" \
        "${sana_public_env[@]}" "$py" "$dir/sana_public_bias_fid.py" confirm
fi
if [[ -s "$sana_bias/completion.json" ]]; then
    run_stage sana-public-bias-verify400 "$sana_bias/verified.sha256" \
        verify_native_comparison "$sana_bias" sana_public_bias_fid.py 4
fi
sana_exact=results/sana/exact_bias_fid_v1
sana_exact_env=(env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
                PYTHONPATH="artifacts/software/sana_attention_bias/source:$dir:$PYTHONPATH")
verify_exact_bias() {
    local stage=$1 target=$2
    "${sana_exact_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_exact_bias_fid.py" "$stage" &&
        sha256sum "$sana_exact/$target.json" > "$sana_exact/$target.verified.sha256.tmp" &&
        mv "$sana_exact/$target.verified.sha256.tmp" "$sana_exact/$target.verified.sha256"
}
if [[ -s "$sana_exact/build.json" && -s "$sana_exact/design.json" ]]; then
    run_stage sana-exact-bias-bind "$sana_exact/binding.json" \
        "${sana_exact_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_exact_bias_fid.py" bind
fi
if [[ -s "$sana_exact/binding.json" ]]; then
    run_stage sana-exact-bias-smoke "$sana_exact/smoke.json" \
        "${sana_exact_env[@]}" "$py" "$dir/sana_exact_bias_fid.py" smoke
fi
if [[ -s "$sana_exact/smoke.json" ]]; then
    run_stage sana-exact-bias-fid80 "$sana_exact/selection.json" \
        "${sana_exact_env[@]}" "$py" "$dir/sana_exact_bias_fid.py" search
fi
if [[ -s "$sana_exact/selection.json" ]]; then
    run_stage sana-exact-bias-verify80 "$sana_exact/selection.verified.sha256" verify_exact_bias verify-search selection
fi
if [[ -s "$sana_exact/selection.verified.sha256" && -s "$sana_public/verified.sha256" ]]; then
    run_stage sana-exact-bias-fid400 "$sana_exact/completion.json" \
        "${sana_exact_env[@]}" "$py" "$dir/sana_exact_bias_fid.py" confirm
fi
if [[ -s "$sana_exact/completion.json" ]]; then
    run_stage sana-exact-bias-verify400 "$sana_exact/completion.verified.sha256" verify_exact_bias verify completion
fi
sana_bias_repeat="$sana_bias/repeat80"
if [[ -s "$sana_bias_repeat/protocol.json" && -s "$sana_bias/verified.sha256" ]]; then
    run_stage sana-public-bias-repeat80 "$sana_bias_repeat/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH="$dir:$PYTHONPATH" \
        "$py" "$dir/sana_public_bias_repeat.py" run
fi
if [[ -s "$sana_bias_repeat/completion.json" ]]; then
    run_stage sana-public-bias-repeat80-verify "$sana_bias_repeat/verified.sha256" \
        verify_native_comparison "$sana_bias_repeat" sana_public_bias_repeat.py 2
fi
velocity=results/sana/public_velocity_v1
if [[ -s "$velocity/design.json" && -s "$sana_bias_repeat/verified.sha256" ]]; then
    run_stage sana-public-native-and-teacher-velocity "$velocity/capture.json" \
        "${sana_public_env[@]}" "$py" "$dir/sana_public_velocity_capture.py" capture
fi
if [[ -s results/pixart/masked_kv_final5000_v1/execution.json ]]; then
    run_stage pixart-masked-kv-final5000 results/pixart/masked_kv_final5000_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$py" "$dir/pixart_kv_final5000.py"
fi
kv_forecast=results/pixart/masked_kv_forecast5000_v1
if [[ -s "$kv_forecast/forecast.json" && -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage --no-plot pixart-fid1200-forecast-against-fid5000 "$kv_forecast/outcome.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTHONPATH="$dir:$PYTHONPATH" "$py" "$dir/pixart_kv_forecast5000.py" compare
fi
recode_smoke=results/pixart/stored_scale_smoke_v1
recode_env=(env PYTHONPATH="$dir:$PYTHONPATH" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2)
if [[ -s "$recode_smoke/implementation.json" && -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage --no-plot pixart-stored-e4m3-scale-hardware-oracle-and-clock "$recode_smoke/completion.json" \
        "${recode_env[@]}" "$py" "$dir/pixart_stored_scale_smoke.py" gpu
fi
lattice_smoke=results/pixart/rank32_lattice_smoke_v1
lattice_env=(env PYTHONPATH="artifacts/software/triton34:$dir:$PYTHONPATH" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1)
if [[ -s "$lattice_smoke/implementation.json" && -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage --no-plot pixart-hybrid-native-tile-oracle-and-repeat-a "$lattice_smoke/a.json" \
        "${lattice_env[@]}" "$py" "$dir/pixart_lattice_smoke.py" a
fi
if [[ -s "$lattice_smoke/a.json" ]]; then
    run_stage --no-plot pixart-hybrid-native-repeat-b-and-clock "$lattice_smoke/b.json" \
        "${lattice_env[@]}" "$py" "$dir/pixart_lattice_smoke.py" b
fi
if [[ -s "$lattice_smoke/b.json" ]]; then
    run_stage --no-plot pixart-hybrid-native-eligibility "$lattice_smoke/completion.json" \
        "${lattice_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/pixart_lattice_smoke.py" verify
fi
velocity_fid=results/sana/public_velocity_fid_v1
velocity_env=(env PYTHONPATH="$dir:$PYTHONPATH" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1)
if [[ -s "$velocity_fid/protocol.json" && -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage --no-plot sana-output-head-fid400-first "$velocity_fid/search-a/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_public_velocity_fid.py" search-a
fi
if [[ -s "$velocity_fid/search-a/completion.json" ]]; then
    run_stage --no-plot sana-output-head-fid400-repeat "$velocity_fid/search-b/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_public_velocity_fid.py" search-b
fi
if [[ -s "$velocity_fid/search-b/completion.json" ]]; then
    run_stage --no-plot sana-output-head-fid400-select "$velocity_fid/selection.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_public_velocity_fid.py" select
fi
velocity_fd=results/sana/public_velocity_fd_fid_v1
if [[ -s "$velocity_fd/protocol.json" && -s "$velocity_fid/selection.json" ]]; then
    run_stage --no-plot sana-static-frechet-head-fid400-first "$velocity_fd/search-a/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_public_velocity_fd_fid.py" search-a
fi
if [[ -s "$velocity_fd/search-a/completion.json" ]]; then
    run_stage --no-plot sana-static-frechet-head-fid400-repeat "$velocity_fd/search-b/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_public_velocity_fd_fid.py" search-b
fi
if [[ -s "$velocity_fd/search-b/completion.json" && -s "$velocity_fid/selection.json" ]]; then
    run_stage --no-plot sana-static-frechet-head-select "$velocity_fd/both_selections.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_public_velocity_fd_fid.py" select
fi
transport=results/reports/second_order_transport_fid_v1
if [[ -s "$velocity_fd/both_selections.json" && -s "$transport/prospective_protocol.json" ]]; then
    run_stage --no-plot sana-transport-three-selectors128 "$transport/prospective_choices.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$dir/second_order_transport_public.py" select
fi
if [[ -s "$velocity_fid/selection.json" && -s "$velocity_fd/both_selections.json" && -s "$transport/prospective_choices.json" ]]; then
    run_stage --no-plot sana-output-head-holdout400 "$velocity_fid/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_public_velocity_fid.py" confirm
fi
if [[ -s "$velocity_fid/completion.json" ]]; then
    run_stage sana-output-head-holdout400-verify "$velocity_fid/verified.sha256" \
        verify_native_comparison "$velocity_fid" sana_public_velocity_fid.py 2
fi
velocity_head_final=results/sana/public_velocity_final5000_v1
if [[ -s "$velocity_fid/verified.sha256" && -s "$velocity_head_final/protocol.json" ]]; then
    run_stage sana-output-head-final5000-gate "$velocity_head_final/decision.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_public_velocity_final5000.py" gate
fi
if [[ -s "$velocity_fd/both_selections.json" && -s "$transport/prospective_choices.json" ]]; then
    run_stage --no-plot sana-static-frechet-head-holdout400 "$velocity_fd/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_public_velocity_fd_fid.py" confirm
fi
if [[ -s "$velocity_fd/completion.json" ]]; then
    run_stage sana-static-frechet-head-holdout400-verify "$velocity_fd/verified.sha256" \
        verify_native_comparison "$velocity_fd" sana_public_velocity_fd_fid.py 2
fi
if [[ -s "$velocity_fd/verified.sha256" && -s "$transport/prospective_choices.json" ]]; then
    run_stage --no-plot sana-transport-three-selectors-holdout400 "$transport/prospective_result.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$dir/second_order_transport_public.py" holdout
fi

midpoint_fid=results/sana/midpoint_history_image_fid_v1
midpoint_driver="$dir/sana_midpoint_image_fid.py"
if [[ -s "$midpoint_fid/protocol.json" ]]; then
    run_stage --no-plot sana-midpoint-native-and-bf16-smoke "$midpoint_fid/smoke.json" \
        "${velocity_env[@]}" "$py" "$midpoint_driver" smoke
fi

# These common SANA comparisons reuse the verified release and the frozen development choices.
public_final=results/sana/public_bias_final5000_v1
if [[ -s "$public_final/decision.json" && -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage --no-plot sana-fused-public-final5000 "$public_final/completion.json" \
        "${sana_public_env[@]}" "$py" "$dir/sana_public_bias_final5000.py" run
fi
if [[ -s "$public_final/completion.json" ]]; then
    run_stage sana-fused-public-final5000-verify "$public_final/verified.sha256" \
        verify_native_comparison "$public_final" sana_public_bias_final5000.py 4
fi
blend_fid=results/sana/terminal_blend_image_fid_v1
blend_search="$dir/sana_blend_image_search.py"
blend_holdout="$dir/sana_blend_image_holdout.py"
blend_final=results/sana/terminal_blend_final5000_v1
if [[ -s "$blend_fid/implementation.json" && -s "$blend_final/protocol.json" && -s "$public_final/verified.sha256" ]]; then
    run_stage --no-plot sana-terminal-blend-stock-replay-smoke "$blend_fid/smoke.json" \
        "${velocity_env[@]}" "$py" "$blend_search" smoke
fi
exact_final=results/sana/exact_bias_final5000_v1
if [[ -s "$exact_final/protocol.json" && -s "$public_final/verified.sha256" ]]; then
    run_stage --no-plot sana-exact-bias-common5000 "$exact_final/completion.json" \
        "${sana_exact_env[@]}" OPENBLAS_NUM_THREADS=4 "$py" "$dir/sana_exact_bias_final5000.py" run
fi
if [[ -s "$exact_final/completion.json" ]]; then
    verify_exact_final() {
        "${sana_exact_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 \
            "$py" "$dir/sana_exact_bias_final5000.py" verify &&
            sha256sum "$exact_final/completion.json" > "$exact_final/verified.sha256.tmp" &&
            mv "$exact_final/verified.sha256.tmp" "$exact_final/verified.sha256"
    }
    run_stage sana-exact-bias-common5000-verify "$exact_final/verified.sha256" verify_exact_final
fi
spectral_bias=results/sana/exact_bias_spectral_fid_v1
if [[ -s "$spectral_bias/forecast.json" && -s "$exact_final/verified.sha256" ]]; then
    run_stage --no-plot sana-bias-spectral-forecast5000 "$spectral_bias/outcome.json" \
        "${sana_public_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_bias_spectral_fid.py" compare
fi
if [[ -s "$exact_final/verified.sha256" && -s "$public_final/deployment_sources.csv" ]]; then
    run_stage --no-plot sana-exact-bias-publish5000 "$exact_final/README.md" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=3 "$py" "$dir/publish_sana_exact_bias.py"
fi
if [[ -s "$velocity_head_final/decision.json" && -s "$public_final/verified.sha256" ]] &&
    "$py" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["promote"] else 1)' "$velocity_head_final/decision.json"; then
    run_stage --no-plot sana-output-head-final5000 "$velocity_head_final/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_public_velocity_final5000.py" run
fi
if [[ -s "$velocity_head_final/completion.json" ]]; then
    run_stage sana-output-head-final5000-verify "$velocity_head_final/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_public_velocity_final5000.py" verify
fi
channel_mjhq=results/sana/mjhq_channel_gradient_v1
channel_capture="$dir/sana_mjhq_channel_capture.py"
channel_opt="$dir/sana_mjhq_channel_optimizer.py"
if [[ -s "$channel_mjhq/capture_protocol.json" && -s "$channel_mjhq/optimizer_protocol.json" ]]; then
    run_stage --no-plot sana-channel-gradient-gpu-smoke "$channel_mjhq/smoke.json" \
        "${velocity_env[@]}" "$py" "$channel_capture" smoke
fi

schnell_context=results/flux/context_gain_confirm2000_v1
schnell_context_driver="$dir/flux_schnell_context_confirm2000.py"
schnell_context_native="$dir/flux_schnell_context_native.py"
schnell_context_env=(env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4)
if [[ -s "$schnell_context/native_protocol.json" && -s "$schnell_context/intent.json" ]]; then
    run_stage --no-plot flux-schnell-context-native-clock "$schnell_context/native_timing.json" \
        "${schnell_context_env[@]}" "$py" "$schnell_context_native" smoke-time
fi

# Obtain independent FLUX-dev and schnell image-FID decisions after the SANA fused comparison.
dev_pooled=results/flux_dev/pooled_fid_v1
if [[ -s results/flux_dev/direct_fid_gains_v1/rounds/1.json && -s "$dev_pooled/implementation.json" ]]; then
    run_stage flux-dev-pooled-screen "$dev_pooled/challenger.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$dir/flux_dev_pooled_fid.py" screen
fi
if [[ -s "$dev_pooled/challenger.json" && -s results/flux_dev/direct_fid_gains_v1/latency.json ]]; then
    run_stage flux-dev-pooled-fit "$dev_pooled/selection.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_pooled_fid.py" fit
fi
dev_prompt=results/flux_dev/prompt_gain_fid_v1
if [[ -s "$dev_prompt/selection.json" && -s "$dev_pooled/selection.json" ]]; then
    run_stage --no-plot flux-dev-prompt-gain-replay128 "$dev_prompt/outcome.json" \
        env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
            "$py" "$dir/flux_dev_prompt_gain_fid.py" evaluate
fi
context_fit=results/reports/flux_context_gain_fid_v1
context_cpu=(env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1)
if [[ -s "$context_fit/selection.json" && -s "$dev_prompt/outcome.json" ]]; then
    run_stage --no-plot flux-dev-context-image-fid128 "$context_fit/outcome_dev.json" \
        "${context_cpu[@]}" "$py" "$dir/flux_context_evaluate.py" evaluate-dev
fi
if [[ -s "$context_fit/outcome_dev.json" ]]; then
    run_stage --no-plot flux-dev-context-verify128 "$context_fit/verify_dev.json" \
        "${context_cpu[@]}" "$py" "$dir/flux_context_verify.py" dev
fi
if [[ -s "$context_fit/verify_dev.json" ]]; then
    run_stage --no-plot flux-dev-context-portable128 "$context_fit/portable_dev_holdout.json" \
        "${context_cpu[@]}" "$py" "$dir/flux_context_portable.py" export dev holdout
fi
dev_prompt_null=results/flux_dev/prompt_gain_routing_null_v1
if [[ -s "$dev_prompt/outcome.json" && -s "$dev_prompt_null/protocol.json" ]]; then
    run_stage --no-plot flux-dev-prompt-routing-null128 "$dev_prompt_null/holdout.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 "$py" "$dir/flux_dev_prompt_routing_null.py" holdout
fi
gain_permutation=results/reports/flux_permutation_gain_fid_v1
if [[ -s "$dev_prompt/outcome.json" && -s "$gain_permutation/selection.json" ]]; then
    run_stage --no-plot flux-dev-permutation-fid128 "$gain_permutation/dev_holdout.json" \
        "${context_cpu[@]}" "$py" "$dir/flux_gain_permutation_fid.py" dev
fi

flux_atomic=results/flux/atomic_reduction_v1
if [[ -s "$flux_atomic/hardware_protocol.json" ]]; then
    run_stage --no-plot flux-schnell-atomic-microprobe "$flux_atomic/hardware.json" \
        env -u MKL_NUM_THREADS PYTHONPATH="artifacts/software/triton34:$dir:$PYTHONPATH" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        "$py" "$dir/flux_atomic_microprobe.py" run
fi
if [[ -s "$channel_mjhq/smoke.json" ]]; then
    run_stage --no-plot sana-channel-gradient-capture120 "$channel_mjhq/capture.json" \
        "${velocity_env[@]}" "$py" "$channel_capture" capture
fi
if [[ -s "$channel_mjhq/capture.json" ]]; then
    run_stage --no-plot sana-channel-gradient-stock-fid120 "$channel_mjhq/stock_fid.json" \
        "${velocity_env[@]}" "$py" "$channel_capture" score
fi
offset_mjhq=results/sana/terminal_offset_fid_v1
adjoint_check="$channel_mjhq/adjoint_check"
if [[ -s "$channel_mjhq/stock_fid.json" && -s "$offset_mjhq/mjhq_protocol.json" ]]; then
    run_stage --no-plot sana-terminal-image-vjp-reference120 "$adjoint_check/reference.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_mjhq_vjp_replay.py" references
fi
if [[ -s "$adjoint_check/reference.json" ]]; then
    run_stage --no-plot sana-terminal-image-vjp120 "$adjoint_check/complete.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_mjhq_vjp_replay.py" backward
fi
if [[ -s "$adjoint_check/complete.json" ]]; then
    run_stage --no-plot sana-channel-gradient-fit120-verified-pixels "$channel_mjhq/proposals.json" \
        "${velocity_env[@]}" "$py" "$channel_opt" gradient
fi
if [[ -s "$channel_mjhq/proposals.json" ]]; then
    run_stage --no-plot sana-channel-gradient-select120 "$channel_mjhq/selection.json" \
        "${velocity_env[@]}" "$py" "$channel_opt" select
fi
if [[ -s "$channel_mjhq/selection.json" ]]; then
    run_stage --no-plot sana-channel-gradient-verify120 "$channel_mjhq/selection.verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$channel_opt" verify
fi
if [[ -s "$adjoint_check/complete.json" ]]; then
    run_stage --no-plot sana-terminal-offset-fit120 "$offset_mjhq/mjhq_selection.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_offset_mjhq.py" fit
fi

schnell_repeat=results/flux/repeated_prompt_gain_fid_v1
schnell_repeat_driver="$dir/flux_schnell_repeat_fid.py"
if [[ -s "$schnell_repeat/protocol.json" ]]; then
    run_stage --no-plot flux-schnell-repeat-train-images128 "$schnell_repeat/train_generation.json" \
        "${schnell_context_env[@]}" "$py" "$schnell_repeat_driver" train-images
fi
if [[ -s "$schnell_repeat/train_generation.json" ]]; then
    run_stage --no-plot flux-schnell-repeat-fit128 "$schnell_repeat/selection.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$schnell_repeat_driver" fit
fi
if [[ -s "$schnell_repeat/selection.json" ]]; then
    run_stage --no-plot flux-schnell-repeat-holdout-images128 "$schnell_repeat/holdout_generation.json" \
        "${schnell_context_env[@]}" "$py" "$schnell_repeat_driver" holdout-images
fi
if [[ -s "$schnell_repeat/holdout_generation.json" ]]; then
    run_stage --no-plot flux-schnell-repeat-holdout-fid128 "$schnell_repeat/outcome.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$schnell_repeat_driver" evaluate
fi
schnell_anchored=results/flux/anchored_prompt_gain_fid_v1
if [[ -s "$schnell_anchored/selection.json" && -s "$schnell_repeat/outcome.json" ]]; then
    run_stage --no-plot flux-schnell-anchored-gain-fid128 "$schnell_anchored/prospective.json" \
        "${context_cpu[@]}" "$py" "$dir/flux_anchored_prompt_gain.py" prospective
fi
channel_crossfit=results/sana/mjhq_channel_crossfit_v1
crossfit_driver="$dir/sana_mjhq_channel_crossfit.py"
if [[ -s "$channel_crossfit/implementation.json" && -s "$channel_mjhq/selection.verified.sha256" ]]; then
    run_stage --no-plot sana-terminal-crossfit-two-gradients "$channel_crossfit/directions.json" \
        "${velocity_env[@]}" "$py" "$crossfit_driver" fit
fi
if [[ -s "$channel_crossfit/directions.json" ]]; then
    run_stage --no-plot sana-terminal-crossfit-select120 "$channel_crossfit/selection.json" \
        "${velocity_env[@]}" "$py" "$crossfit_driver" select
fi
if [[ -s "$channel_crossfit/selection.json" ]]; then
    run_stage --no-plot sana-terminal-crossfit-verify120 "$channel_crossfit/verification.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$crossfit_driver" verify
fi
channel_steps="$dir/sana_mjhq_observed_steps.py"
channel_banks="$channel_mjhq/confirm/features"
if [[ -s "$channel_mjhq/selection.verified.sha256" && -s "$channel_mjhq/holdout_implementation.json" &&
      ! -s "$channel_banks/bf16_selected.npz" ]]; then
    run_stage --no-plot sana-channel-gradient-holdout400 "$channel_mjhq/holdout_completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_mjhq_channel_generate.py"
fi
if [[ -s "$channel_banks/reference.npz" && -s "$channel_banks/native_stock.npz" &&
      -s "$channel_banks/native_selected.npz" && -s "$channel_banks/bf16_stock.npz" &&
      -s "$channel_banks/bf16_selected.npz" ]]; then
    run_stage --no-plot sana-channel-gradient-trace-audit "$channel_mjhq/trace_representation.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$channel_steps" audit
fi
if [[ -s "$channel_mjhq/trace_representation.json" ]]; then
    run_stage --no-plot sana-channel-gradient-holdout400-float-grid "$channel_mjhq/holdout_completion.json" \
        "${velocity_env[@]}" "$py" "$channel_steps" holdout confirm
fi
if [[ -s "$channel_mjhq/holdout_completion.json" && -s "$channel_mjhq/trace_representation.json" ]]; then
    run_stage --no-plot sana-channel-gradient-verify400 "$channel_mjhq/holdout.verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$channel_steps" holdout verify
fi

physical_head=results/sana/physical_head_fid_v1
if [[ -s "$physical_head/protocol.json" ]]; then
    run_stage --no-plot sana-physical-head-smoke "$physical_head/smoke.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_physical_head_capture.py" smoke
fi
if [[ -s "$physical_head/smoke.json" ]]; then
    run_stage --no-plot sana-physical-head-capture120 "$physical_head/capture.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_physical_head_capture.py" capture
fi
if [[ -s "$physical_head/capture.json" ]]; then
    run_stage --no-plot sana-physical-head-weight-fid120 "$physical_head/selection.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_physical_head_optimize.py" fit
fi

crossfit_env=(env PYTHONPATH="$dir:$PYTHONPATH" OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3)
if [[ -s "$channel_crossfit/confirm_protocol.json" && -s "$channel_mjhq/holdout.verified.sha256" ]]; then
    run_stage --no-plot sana-crossfit-ordinary400 "$channel_crossfit/confirm/quality.json" \
        "${crossfit_env[@]}" "$py" "$channel_steps" crossfit generate
fi
if [[ -s "$channel_crossfit/confirm/quality.json" ]]; then
    run_stage --no-plot sana-crossfit-native-time400 "$channel_crossfit/confirm/clock.json" \
        "${crossfit_env[@]}" "$py" "$channel_steps" crossfit time
fi
if [[ -s "$channel_crossfit/confirm/clock.json" ]]; then
    run_stage --no-plot sana-crossfit-native-fid400 "$channel_crossfit/confirm_completion.json" \
        "${crossfit_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$channel_steps" crossfit evaluate
fi
if [[ -s "$channel_crossfit/confirm_completion.json" ]]; then
    run_stage --no-plot sana-crossfit-native-verify400 "$channel_crossfit/confirm.verified.sha256" \
        "${crossfit_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$channel_steps" crossfit verify
fi

lite_result=results/flux/nunchaku_lite_public_v1
lite_worker="$dir/flux_lite_public_native.py"
lite_py=artifacts/software/nunchaku_lite_public_v1/env/bin/python
if [[ -s "$lite_result/environment.json" && -s "$lite_result/quality_design.json" && -s "$lite_result/lite_noise.json" ]]; then
    for backend in official lite; do
        worker_py="$py"
        if [[ "$backend" == lite ]]; then worker_py="$lite_py"; fi
        run_stage --no-plot "flux-schnell-public-$backend-smoke" "$lite_result/$backend/smoke/render.json" \
            "${schnell_context_env[@]}" "$worker_py" "$lite_worker" smoke --backend "$backend"
    done
fi
if [[ -s "$lite_result/official/smoke/render.json" && -s "$lite_result/lite/smoke/render.json" ]]; then
    for backend in official lite; do
        worker_py="$py"
        if [[ "$backend" == lite ]]; then worker_py="$lite_py"; fi
        run_stage --no-plot "flux-schnell-public-$backend-time" "$lite_result/$backend/latency.json" \
            "${schnell_context_env[@]}" "$worker_py" "$lite_worker" time --backend "$backend"
    done
    run_stage --no-plot flux-schnell-public-lite-images256 "$lite_result/lite/render.json" \
        "${schnell_context_env[@]}" "$lite_py" "$lite_worker" generate --backend lite
fi
if [[ -s "$lite_result/lite/render.json" && -s "$lite_result/lite/latency.json" && -s "$lite_result/official/latency.json" ]]; then
    run_stage --no-plot flux-schnell-public-lite-features256 "$lite_result/extraction.json" \
        "${schnell_context_env[@]}" "$py" "$dir/flux_lite_public_comparison.py" extract
fi
if [[ -s "$lite_result/extraction.json" ]]; then
    run_stage flux-schnell-public-lite-fid256 "$lite_result/verified.sha256" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_lite_public_comparison.py" evaluate
fi

anchored_head=results/sana/anchored_physical_head_v1
anchored_driver="$dir/sana_anchored_physical_head.py"
if [[ -s "$anchored_head/protocol.json" && -s "$physical_head/selection.json" ]]; then
    run_stage --no-plot sana-anchored-physical-head-fit "$anchored_head/proposal.json" \
        "${velocity_env[@]}" "$py" "$anchored_driver" fit
fi
if [[ -s "$anchored_head/proposal.json" ]]; then
    run_stage --no-plot sana-anchored-physical-head-fd520 "$anchored_head/selection.json" \
        "${velocity_env[@]}" "$py" "$anchored_driver" select
fi
if [[ -s "$anchored_head/selection.json" ]]; then
    run_stage --no-plot sana-anchored-physical-head-verify "$anchored_head/selection.verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$anchored_driver" verify
fi

ff_up=results/sana/ff_up_fid_v1
ff_up_driver="$dir/sana_ff_up_fid.py"
if [[ -s "$ff_up/protocol.json" && -s "$ff_up/candidate_up.safetensors" ]]; then
    run_stage --no-plot sana-native-ff-up-last-block-smoke "$ff_up/smoke.json" \
        "${velocity_env[@]}" "$py" "$ff_up_driver" smoke
fi

lite_shared=results/flux/lite_shared_qkv_fid_v1
if [[ -s "$lite_shared/implementation.json" && -s "$lite_result/lite/smoke/render.json" ]]; then
    run_stage --no-plot flux-schnell-shared-qkv-smoke "$lite_shared/smoke.json" \
        "${schnell_context_env[@]}" "$lite_py" "$dir/flux_lite_qkv_driver.py" smoke
fi
if [[ -s "$lite_shared/smoke.json" ]]; then
    run_stage --no-plot flux-schnell-shared-qkv-train128 "$lite_shared/train/render.json" \
        "${schnell_context_env[@]}" "$lite_py" "$dir/flux_lite_qkv_driver.py" train
fi
if [[ -s "$lite_shared/train/render.json" && -s "$lite_shared/latency.json" ]]; then
    run_stage --no-plot flux-schnell-shared-qkv-select128 "$lite_shared/selection.json" \
        "${schnell_context_env[@]}" "$py" "$dir/flux_lite_qkv_score.py" train
fi
if [[ -s "$lite_shared/selection.json" && -s "$lite_result/extraction.json" ]]; then
    if "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["winner"] != "shared")' "$lite_shared/selection.json"; then
        run_stage --no-plot flux-schnell-shared-qkv-generate256 "$lite_shared/holdout/render.json" \
            "${schnell_context_env[@]}" "$lite_py" "$dir/flux_lite_qkv_driver.py" holdout
    fi
    run_stage --no-plot flux-schnell-shared-qkv-fid256 "$lite_shared/confirmation.json" \
        "${schnell_context_env[@]}" "$py" "$dir/flux_lite_qkv_score.py" holdout
fi

if [[ -s "$offset_mjhq/mjhq_selection.json" ]]; then
    run_stage --no-plot sana-terminal-offset-holdout400 "$offset_mjhq/confirmation.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_offset_confirm.py"
fi

lite_fused=results/flux/lite_fused_qkv_fid_v1
fused_driver="$dir/flux_lite_fused_driver.py"
fused_score="$dir/flux_lite_fused_score.py"
if [[ -s "$lite_fused/implementation.json" ]]; then
    run_stage --no-plot flux-schnell-fused-qkv-smoke "$lite_fused/smoke.json" \
        "${schnell_context_env[@]}" "$lite_py" "$fused_driver" smoke
fi

if [[ -s "$physical_head/selection.json" ]]; then
    run_stage --no-plot sana-physical-head-ordinary-fid400 "$physical_head/confirmation.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_physical_head_confirm.py"
fi
repeat_controls=results/sana/repeated_stock400_v1
if [[ -s "$physical_head/confirmation.json" && -s "$offset_mjhq/confirmation.json" && -s "$channel_crossfit/confirm.verified.sha256" ]]; then
    run_stage --no-plot sana-three-stock-fid400 "$repeat_controls/result.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_repeated_stock400.py"
fi

anchored_confirm_driver="$dir/sana_anchored_head_confirm.py"
if [[ -s "$anchored_head/selection.verified.sha256" && -s "$anchored_head/confirm_implementation.json" &&
      -s "$physical_head/confirmation.json" ]]; then
    run_stage --no-plot sana-anchored-head-confirm400-pixels "$anchored_head/confirm400/quality.json" \
        "${velocity_env[@]}" "$py" "$anchored_confirm_driver" generate
fi
if [[ -s "$anchored_head/confirm400/quality.json" ]]; then
    run_stage --no-plot sana-anchored-head-confirm400-clocks "$anchored_head/confirm400/clock.json" \
        "${velocity_env[@]}" "$py" "$anchored_confirm_driver" time
fi
head_reference="$anchored_head/reference_reconciliation"
if [[ -s "$anchored_head/confirm400/clock.json" && ! -s "$head_reference/completion.json" ]]; then
    run_stage --no-plot sana-anchored-head-confirm400-fid "$anchored_head/confirm_completion.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$anchored_confirm_driver" evaluate
fi
if [[ -s "$anchored_head/confirm_completion.json" ]]; then
    run_stage --no-plot sana-anchored-head-confirm400-verify "$anchored_head/confirm.verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$anchored_confirm_driver" verify
fi

ref_replay="$dir/sana_anchored_reference.py"
if [[ -s "$anchored_head/confirm400/clock.json" && -s "$head_reference/implementation.json" && ! -s "$anchored_head/confirm_completion.json" ]]; then
    run_stage --no-plot sana-anchored-reference-feature-replay "$head_reference/extraction.json" \
        "${velocity_env[@]}" "$py" "$ref_replay" extract
fi
if [[ -s "$head_reference/extraction.json" ]]; then
    run_stage --no-plot sana-anchored-reference-fid400 "$head_reference/completion.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$ref_replay" evaluate
fi
if [[ -s "$head_reference/completion.json" ]]; then
    run_stage --no-plot sana-anchored-reference-verify400 "$head_reference/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$ref_replay" verify
fi

paired_physical=results/sana/paired_physical_head400_v1
paired_physical_driver="$dir/sana_paired_physical_heads.py"
if [[ -s "$paired_physical/implementation.json" ]]; then
    run_stage --no-plot sana-paired-physical-fresh400-smoke "$paired_physical/smoke.json" \
        "${velocity_env[@]}" "$py" "$paired_physical_driver" smoke
fi
if [[ -s "$paired_physical/smoke.json" ]]; then
    run_stage --no-plot sana-paired-physical-fresh400-images "$paired_physical/capture.json" \
        "${velocity_env[@]}" "$py" "$paired_physical_driver" capture
fi
if [[ -s "$paired_physical/capture.json" ]]; then
    run_stage --no-plot sana-paired-physical-fresh400-clean "$paired_physical/extraction.json" \
        "${velocity_env[@]}" "$py" "$paired_physical_driver" extract
fi
if [[ -s "$paired_physical/extraction.json" ]]; then
    run_stage --no-plot sana-paired-physical-fresh400-fid "$paired_physical/completion.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$paired_physical_driver" evaluate
fi
if [[ -s "$paired_physical/completion.json" ]]; then
    run_stage --no-plot sana-paired-physical-fresh400-verify "$paired_physical/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$paired_physical_driver" verify
fi

head_transfer=results/sana/head_activation_transfer_v1
if [[ -s "$paired_physical/verified.sha256" && -s "$head_transfer/train.json" ]]; then
    run_stage --no-plot sana-terminal-head-activation-transfer400 "$head_transfer/fresh.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_head_activation_transfer.py" fresh
fi

if [[ -s "$dev_pooled/selection.json" && -s results/flux_dev/direct_fid_gains_v1/latency.json ]]; then
    run_stage flux-dev-pooled-confirm "$dev_pooled/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_pooled_fid.py" confirm
fi
dev_prompt_confirm=results/flux_dev/prompt_gain_confirm256_v1
dev_prompt_driver="$dir/flux_dev_prompt_gain_confirm256.py"
dev_prompt_env=(env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4)
if [[ -s "$dev_prompt/outcome.json" && -s "$dev_prompt_confirm/protocol.json" ]]; then
    run_stage --no-plot flux-dev-prompt-confirm256-gate "$dev_prompt_confirm/decision.json" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dev_prompt_driver" gate
fi
if [[ -s "$dev_prompt_confirm/decision.json" && -s "$dev_pooled/completion.json" ]] &&
    "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$dev_prompt_confirm/decision.json"; then
    run_stage --no-plot flux-dev-prompt-confirm256-quality "$dev_prompt_confirm/quality.json" \
        "${dev_prompt_env[@]}" "$py" "$dev_prompt_driver" quality
fi
if [[ -s "$dev_prompt_confirm/quality.json" ]]; then
    run_stage --no-plot flux-dev-prompt-confirm256-time "$dev_prompt_confirm/completion.json" \
        "${dev_prompt_env[@]}" "$py" "$dev_prompt_driver" time
fi
if [[ -s "$dev_prompt_confirm/completion.json" ]]; then
    run_stage --no-plot flux-dev-prompt-confirm256-verify "$dev_prompt_confirm/verified.sha256" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dev_prompt_driver" verify
fi
if [[ -s "$lite_fused/smoke.json" ]]; then
    run_stage --no-plot flux-schnell-fused-qkv-train128 "$lite_fused/train/render.json" \
        "${schnell_context_env[@]}" "$lite_py" "$fused_driver" train
fi
if [[ -s "$lite_fused/train/render.json" ]]; then
    run_stage --no-plot flux-schnell-fused-qkv-fid128 "$lite_fused/selection.json" \
        "${schnell_context_env[@]}" "$py" "$fused_score" train
fi
if [[ -s "$lite_fused/selection.json" ]]; then
    if "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["winner"] != "fused")' "$lite_fused/selection.json"; then
        run_stage --no-plot flux-schnell-fused-qkv-images256 "$lite_fused/holdout/render.json" \
            "${schnell_context_env[@]}" "$lite_py" "$fused_driver" holdout
    fi
    run_stage --no-plot flux-schnell-fused-qkv-fid256 "$lite_fused/confirmation.json" \
        "${schnell_context_env[@]}" "$py" "$fused_score" holdout
fi

if [[ -s "$ff_up/smoke.json" ]]; then
    run_stage --no-plot sana-native-ff-up-last-block-fid120 "$ff_up/selection.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_ff_up_isolated.py" train
fi
if [[ -s "$ff_up/selection.json" ]]; then
    run_stage sana-native-ff-up-last-block-fid400 "$ff_up/confirmation.json" \
        "${velocity_env[@]}" "$py" "$ff_up_driver" confirm
fi
ff_up_final=results/sana/ff_up_final5000_v1
ff_up_final_driver="$dir/sana_ff_up_final5000.py"
if [[ -s "$ff_up/confirmation.json" && -s "$ff_up_final/protocol.json" ]]; then
    run_stage --no-plot sana-native-ff-up-final-gate "$ff_up_final/decision.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$ff_up_final_driver" gate
fi
if [[ -s "$ff_up_final/decision.json" && ! -s "$ff_up_final/completion.json" ]]; then
    if "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$ff_up_final/decision.json"; then
        run_stage --no-plot sana-native-ff-up-final-images "$ff_up_final/quality.json" \
            "${velocity_env[@]}" OPENBLAS_NUM_THREADS=2 "$py" "$ff_up_final_driver" quality
        if [[ -s "$ff_up_final/quality.json" ]]; then
            run_stage --no-plot sana-native-ff-up-final-time "$ff_up_final/latency.json" \
                "${velocity_env[@]}" OPENBLAS_NUM_THREADS=2 "$py" "$ff_up_final_driver" time
        fi
    else
        run_stage --no-plot sana-native-ff-up-final-close "$ff_up_final/completion.json" \
            "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$ff_up_final_driver" gate
    fi
fi
if [[ -s "$ff_up_final/completion.json" || -s "$ff_up_final/latency.json" ]]; then
    run_stage --no-plot sana-native-ff-up-final-verify "$ff_up_final/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$ff_up_final_driver" verify
fi

dev_pooled_final=results/flux_dev/pooled_fid_final5000_v1
if [[ -s "$dev_pooled_final/protocol.json" && -s "$dev_pooled/completion.json" ]]; then
    run_stage flux-dev-pooled-final-select "$dev_pooled_final/selection.json" \
        env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_pooled_final5000.py" select
fi

schnell_search=results/flux/direct_fid_gains_v1
schnell_anchors=results/reports/historical5000_fid_sensitivity
if [[ -s "$schnell_search/rounds/0.json" && -s "$schnell_anchors/flux_custom_svd_iter_r32.json" &&
      -s "$schnell_anchors/mjhq.json" && -s results/fid_protocol/protocol.json ]]; then
    run_stage flux-supervisors results/flux/prospective_supervisors_v1/latency.json \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/compare_flux_supervisors.py"
fi
schnell_text=results/flux/prompt_gain_transfer2000_v1
schnell_policy=results/flux/policy_expected_fid_exploratory_v1
if [[ -s "$schnell_policy/confirm2000_protocol.json" && -s results/flux/prospective_supervisors_v1/latency.json ]]; then
    run_stage --no-plot flux-schnell-expected-fid-routes2000 "$schnell_policy/routes2000.json" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_policy_rb_explore_confirm.py" routes2000
fi
if [[ -s results/flux/prospective_supervisors_v1/latency.json && -s results/flux/prompt_gain_transfer_v1/selection.json ]]; then
    run_stage --no-plot flux-schnell-prompt-route2000 "$schnell_text/routes.json" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_schnell_prompt_transfer2000.py" routes
fi
if [[ -s "$schnell_context/implementation.json" && -s results/flux/prospective_supervisors_v1/latency.json ]]; then
    run_stage --no-plot flux-schnell-context-routes2000 "$schnell_context/routes.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$schnell_context_driver" routes
fi
if [[ -s results/flux/prospective_supervisors_v1/latency.json && -s results/flux/radius_supervisor_v1/selection.json &&
      -s "$schnell_search/selection.json" ]]; then
    run_stage flux-extended-2000 results/flux/extended_supervisor_holdout/confirmation.json \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_supervisor_holdout.py"
fi
coupled_prefix=results/sana/coupled_prefix_fid_v1
if [[ -s "$coupled_prefix/inventory.json" && -s results/flux/extended_supervisor_holdout/confirmation.json ]]; then
    run_stage --no-plot sana-coupled-prefix-render "$coupled_prefix/generated.json" \
        "${dev_prompt_env[@]}" "$py" "$dir/sana_coupled_prefix.py" render
fi
if [[ -s "$coupled_prefix/generated.json" ]]; then
    run_stage --no-plot sana-coupled-prefix-extract "$coupled_prefix/features.json" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_coupled_prefix_score.py" extract
fi
if [[ -s "$coupled_prefix/features.json" ]]; then
    run_stage --no-plot sana-coupled-prefix-score "$coupled_prefix/result.json" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_coupled_prefix_score.py" score
fi
if [[ -s "$schnell_text/routes.json" && -s results/flux/extended_supervisor_holdout/confirmation.json ]]; then
    run_stage --no-plot flux-schnell-prompt-fid2000 "$schnell_text/README.md" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_schnell_prompt_transfer2000.py" evaluate
fi
if [[ -s "$schnell_policy/routes2000.json" && -s results/flux/prospective_supervisors_v1/confirmation.json &&
      -s results/flux/extended_supervisor_holdout/confirmation.json ]]; then
    run_stage --no-plot flux-schnell-expected-fid-confirm2000 "$schnell_policy/confirmation2000.json" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_policy_rb_explore_confirm.py" confirm2000
fi
placement=results/flux/expected_fid_placement2000_v1
if [[ -s "$placement/protocol.json" && -s "$schnell_policy/confirmation2000.json" ]]; then
    run_stage --no-plot flux-schnell-expected-fid-placement2000 "$placement/result.json" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_route_placement2000.py" evaluate
fi
policy_clock="$schnell_policy/native_clock"
if [[ -s "$policy_clock/protocol.json" && -s "$schnell_policy/confirmation2000.json" ]]; then
    run_stage --no-plot flux-schnell-expected-fid-clock-gate "$policy_clock/gate.json" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_policy_native_clock.py" gate
fi
if [[ -s "$policy_clock/gate.json" ]]; then
    run_stage --no-plot flux-schnell-expected-fid-clock "$policy_clock/completion.json" \
        "${dev_prompt_env[@]}" "$py" "$dir/flux_policy_native_clock.py" time
fi
if [[ -s "$policy_clock/completion.json" ]]; then
    run_stage --no-plot flux-schnell-expected-fid-clock-verify "$policy_clock/verified.sha256" \
        "${dev_prompt_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_policy_native_clock.py" verify
fi

if [[ -s "$schnell_context/native_timing.json" && -s "$schnell_context/routes.json" &&
      -s results/flux/extended_supervisor_holdout/confirmation.json ]]; then
    run_stage --no-plot flux-schnell-context-generate2000 "$schnell_context/native_generation.json" \
        "${schnell_context_env[@]}" "$py" "$schnell_context_native" generate
fi
if [[ -s "$schnell_context/native_generation.json" ]]; then
    run_stage --no-plot flux-schnell-context-verify-images2000 "$schnell_context/native_verified.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$schnell_context_native" verify
fi
if [[ -s "$schnell_context/native_verified.json" ]]; then
    run_stage --no-plot flux-schnell-context-inception2000 "$schnell_context/extraction.json" \
        "${schnell_context_env[@]}" "$py" "$schnell_context_driver" extract
fi
if [[ -s "$schnell_context/extraction.json" ]]; then
    run_stage flux-schnell-context-fid2000 "$schnell_context/verified.sha256" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$schnell_context_driver" evaluate
fi

policy_live="$schnell_policy/ordinary_quality2000"
policy_live_driver="$dir/flux_policy_native_quality.py"
if [[ -s "$policy_live/protocol.json" && -s "$policy_clock/verified.sha256" ]]; then
    run_stage --no-plot flux-schnell-expected-fid-live-gate "$policy_live/gate.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$policy_live_driver" gate
fi
if [[ -s "$policy_live/gate.json" && -s "$schnell_context/verified.sha256" && ! -s "$policy_live/completion.json" ]]; then
    run_stage --no-plot flux-schnell-expected-fid-live2000 "$policy_live/generation.json" \
        "${schnell_context_env[@]}" "$py" "$policy_live_driver" generate
fi
if [[ -s "$policy_live/generation.json" ]]; then
    run_stage --no-plot flux-schnell-expected-fid-live-features "$policy_live/extraction.json" \
        "${schnell_context_env[@]}" "$py" "$policy_live_driver" extract
fi
if [[ -s "$policy_live/extraction.json" ]]; then
    run_stage flux-schnell-expected-fid-live-score "$policy_live/completion.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$policy_live_driver" score
fi

vae_contrast=results/flux/vae_contrast_fid_v1
vae_images="$dir/flux_vae_contrast_runtime.py"
vae_features="$dir/flux_vae_contrast.py"
vae_score="$dir/flux_vae_contrast_score.py"
if [[ -s "$vae_contrast/cpu_preflight.json" ]]; then
    run_stage --no-plot flux-vae-contrast-fit "$vae_contrast/fit/native/generated.json" \
        "${schnell_context_env[@]}" "$py" "$vae_images" fit
fi
if [[ -s "$vae_contrast/fit/native/generated.json" ]]; then
    run_stage --no-plot flux-vae-contrast-fit-features "$vae_contrast/fit/banks.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$vae_features" feature-fit
fi
if [[ -s "$vae_contrast/fit/banks.json" ]]; then
    run_stage --no-plot flux-vae-contrast-fit-fid "$vae_contrast/selection.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$vae_score" select
fi
if [[ -s "$vae_contrast/selection.json" && ! -s "$vae_contrast/completion.json" ]]; then
    if "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["winner"] != "stock")' "$vae_contrast/selection.json"; then
        # Recover a stock selection if interrupted between its selection and closure receipts.
        run_stage --no-plot flux-vae-contrast-close-stock "$vae_contrast/completion.json" \
            "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$vae_score" select
    else
        vae_previous=selection.json
        for spec in 'gpu runtime holdout-native holdout/native/generated.json' \
                    'gpu runtime holdout-bf16 holdout/bf16/generated.json' \
                    'cpu features feature-holdout holdout/banks.json' \
                    'cpu score holdout holdout_fid.json' \
                    'gpu runtime clock-native clock/native/timing.json' \
                    'gpu runtime clock-bf16 clock/bf16/timing.json' \
                    'cpu runtime finish completion.json'; do
            read -r device program step output <<< "$spec"
            if [[ -s "$vae_contrast/$vae_previous" ]]; then
                vae_env=("${schnell_context_env[@]}")
                [[ $device != cpu ]] || vae_env+=(CUDA_VISIBLE_DEVICES='')
                case $program in
                    runtime) vae_program=$vae_images ;;
                    features) vae_program=$vae_features ;;
                    score) vae_program=$vae_score ;;
                esac
                vae_plot=(--no-plot)
                [[ $step != finish ]] || vae_plot=()
                run_stage "${vae_plot[@]}" "flux-vae-contrast-$step" "$vae_contrast/$output" \
                    "${vae_env[@]}" "$py" "$vae_program" "$step"
            fi
            vae_previous=$output
        done
    fi
fi

quadrature=results/flux/terminal_quadrature_fid_v1
quadrature_state=implementation.json
for spec in 'driver capture geometry.json' 'driver train train/render.json' 'score train selection.json' \
            'driver native holdout/native.json' 'driver bf16 holdout/bf16.json' 'driver combine holdout/render.json' \
            'score holdout confirmation.json'; do
    read -r program step output <<< "$spec"
    if [[ -s "$quadrature/$quadrature_state" ]]; then
        run_stage --no-plot "flux-schnell-quadrature-$program-$step" "$quadrature/$output" \
            "${schnell_context_env[@]}" "$py" "$dir/flux_quadrature_$program.py" "$step"
    fi
    quadrature_state="$output"
done

# Fit the four-call grid only after the primary schnell comparison has had its GPU allocation.
error_grid=results/flux/error_grid_fid_v1
run_error_grid_phase() {
    local program=$1 device=$2 stage=$3 previous=$4 output=$5
    if [[ ! -s "$error_grid/$previous" ]]; then
        return 0
    fi
    local -a launch=("${schnell_context_env[@]}")
    if [[ $device == cpu ]]; then
        launch+=(CUDA_VISIBLE_DEVICES='')
    fi
    run_stage --no-plot "flux-error-grid-$program-$stage" "$error_grid/$output" \
        "${launch[@]}" "$py" "$dir/flux_error_grid_$program.py" "$stage"
}
if [[ -s results/flux/extended_supervisor_holdout/confirmation.json && ! -s "$error_grid/completion.json" ]]; then
    run_error_grid_phase capture gpu native render_implementation.json calibration/native/complete.json
    run_error_grid_phase capture gpu repeat calibration/native/complete.json calibration/repeat/complete.json
    run_error_grid_phase capture gpu bf16 calibration/repeat/complete.json calibration/bf16/complete.json
    run_error_grid_phase capture cpu geometry calibration/bf16/complete.json geometry.json
    run_error_grid_phase render gpu fit geometry.json fit/native/generated.json
    run_error_grid_phase score cpu feature-fit fit/native/generated.json fit/banks.json
    run_error_grid_phase score cpu select fit/banks.json selection.json
fi

ff_gradient=results/sana/ff_up_image_gradient_v1
run_ff_gradient_stage() {
    local program=$1 device=$2 stage=$3 previous=$4 output=$5
    [[ -s "$ff_gradient/$previous" ]] || return 0
    local -a launch=("${velocity_env[@]}")
    if [[ $device == cpu ]]; then
        launch+=(CUDA_VISIBLE_DEVICES='')
    fi
    run_stage --no-plot "sana-ff-image-gradient-$stage" "$ff_gradient/$output" \
        "${launch[@]}" "$py" "$dir/sana_ff_image_$program.py" "$stage"
}
if [[ -s results/flux/extended_supervisor_holdout/confirmation.json && -s "$ff_gradient/eval_protocol.json" ]]; then
    run_ff_gradient_stage grad gpu backward preflight.json response.json
    run_ff_gradient_stage grad cpu propose response.json proposal.json
    run_ff_gradient_stage eval gpu render120 proposal.json fit120/generated.json
    run_ff_gradient_stage eval gpu select120 fit120/generated.json selection.json
    run_ff_gradient_stage eval cpu verify120 selection.json fit120/verified.json
fi

schnell_context_final=results/flux/context_gain_final5000_v1
schnell_context_final_driver="$dir/flux_schnell_context_final5000.py"
if [[ -s "$schnell_context/verified.sha256" && -s "$schnell_context_final/implementation.json" ]]; then
    run_stage --no-plot flux-schnell-context-final-gate "$schnell_context_final/decision.json" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$schnell_context_final_driver" gate
fi
if [[ -s "$schnell_context_final/decision.json" && -s results/flux/unified_native_final5000_v1/completion.json ]] &&
    "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["advance_final5000"])' "$schnell_context_final/decision.json"; then
    run_stage --no-plot flux-schnell-context-final-native5000 "$schnell_context_final/extraction.json" \
        "${schnell_context_env[@]}" "$py" "$schnell_context_final_driver" run
fi
if [[ -s "$schnell_context_final/extraction.json" ]]; then
    run_stage flux-schnell-context-final-fid5000 "$schnell_context_final/verified.sha256" \
        "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 "$py" "$schnell_context_final_driver" evaluate
fi

channel_final=results/sana/mjhq_channel_gradient_final5000_v1
if [[ -s "$channel_mjhq/holdout.verified.sha256" && -s "$channel_final/protocol.json" ]]; then
    run_stage --no-plot sana-channel-gradient-gate5000 "$channel_final/decision.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$channel_steps" final5000 gate
fi
if [[ -s "$channel_final/decision.json" && -s "$public_final/verified.sha256" ]] &&
    "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$channel_final/decision.json"; then
    run_stage --no-plot sana-channel-gradient-quality5000 "$channel_final/quality.json" \
        "${velocity_env[@]}" "$py" "$channel_steps" final5000 quality
fi
if [[ -s "$channel_final/quality.json" ]]; then
    run_stage --no-plot sana-channel-gradient-time5000 "$channel_final/completion.json" \
        "${velocity_env[@]}" "$py" "$channel_steps" final5000 time
fi
if [[ -s "$channel_final/completion.json" ]]; then
    run_stage sana-channel-gradient-verify5000 "$channel_final/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$channel_steps" final5000 verify
fi

physical_final=results/sana/physical_head_final5000_v1
physical_final_driver="$dir/sana_physical_head_final5000.py"
if [[ -s "$physical_final/protocol.json" && -s "$physical_head/confirmation.json" ]]; then
    run_stage --no-plot sana-physical-head-gate5000 "$physical_final/decision.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$physical_final_driver" gate
fi
if [[ -s "$physical_final/decision.json" && -s "$public_final/verified.sha256" ]] &&
    "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$physical_final/decision.json"; then
    run_stage --no-plot sana-physical-head-quality5000 "$physical_final/quality.json" \
        "${velocity_env[@]}" "$py" "$physical_final_driver" quality
fi
if [[ -s "$physical_final/quality.json" ]]; then
    run_stage --no-plot sana-physical-head-time5000 "$physical_final/completion.json" \
        "${velocity_env[@]}" "$py" "$physical_final_driver" time
fi
if [[ -s "$physical_final/completion.json" ]]; then
    run_stage sana-physical-head-verify5000 "$physical_final/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$physical_final_driver" verify
fi

if [[ -s "$midpoint_fid/smoke.json" ]]; then
    run_stage --no-plot sana-midpoint-fid400-first "$midpoint_fid/search-a/completion.json" \
        "${velocity_env[@]}" "$py" "$midpoint_driver" search-a
fi
if [[ -s "$midpoint_fid/search-a/completion.json" ]]; then
    run_stage --no-plot sana-midpoint-fid400-repeat "$midpoint_fid/search-b/completion.json" \
        "${velocity_env[@]}" "$py" "$midpoint_driver" search-b
fi
if [[ -s "$midpoint_fid/search-b/completion.json" ]]; then
    run_stage --no-plot sana-midpoint-fid400-select "$midpoint_fid/selection.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$midpoint_driver" select
fi
if [[ -s "$midpoint_fid/selection.json" ]]; then
    budget_fid=results/reports/sana_budget_fid_v1
    if [[ -s "$budget_fid/implementation.json" ]]; then
        run_stage --no-plot sana-midpoint-equal-budget-crossfit "$budget_fid/midpoint.json" \
            "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_budget_fid_study.py" midpoint
    fi
    run_stage --no-plot sana-midpoint-native-bf16-fid400 "$midpoint_fid/completion.json" \
        "${velocity_env[@]}" "$py" "$midpoint_driver" confirm
fi
if [[ -s "$midpoint_fid/completion.json" ]]; then
    run_stage sana-midpoint-native-bf16-fid400-verify "$midpoint_fid/verified.sha256" \
        verify_native_comparison "$midpoint_fid" sana_midpoint_image_fid.py 2
fi
midpoint_final=results/sana/midpoint_history_final5000_v1
if [[ -s "$midpoint_fid/verified.sha256" && -s "$midpoint_final/protocol.json" ]]; then
    run_stage --no-plot sana-midpoint-final5000-gate "$midpoint_final/decision.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_midpoint_final5000.py" gate
fi
if [[ -s "$midpoint_final/decision.json" && -s "$public_final/verified.sha256" ]] &&
    "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$midpoint_final/decision.json"; then
    run_stage --no-plot sana-midpoint-final5000 "$midpoint_final/completion.json" \
        "${velocity_env[@]}" OPENBLAS_NUM_THREADS=4 "$py" "$dir/sana_midpoint_final5000.py" run
fi
if [[ -s "$midpoint_final/completion.json" ]]; then
    run_stage sana-midpoint-final5000-verify "$midpoint_final/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 "$py" "$dir/sana_midpoint_final5000.py" verify
fi

if [[ -s "$blend_fid/smoke.json" && -s "$blend_fid/holdout_protocol.json" ]]; then
    run_stage --no-plot sana-terminal-blend-first400 "$blend_fid/search-a/completion.json" \
        "${velocity_env[@]}" "$py" "$blend_search" search-a
fi
if [[ -s "$blend_fid/search-a/completion.json" ]]; then
    run_stage --no-plot sana-terminal-blend-repeat400 "$blend_fid/search-b/completion.json" \
        "${velocity_env[@]}" "$py" "$blend_search" search-b
fi
if [[ -s "$blend_fid/search-b/completion.json" ]]; then
    run_stage --no-plot sana-terminal-blend-select "$blend_fid/selection.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$blend_search" select
fi
if [[ -s "$blend_fid/selection.json" ]]; then
    run_stage --no-plot sana-terminal-blend-verify-search "$blend_fid/selection.verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$blend_search" verify
fi
if [[ -s "$blend_fid/selection.verified.sha256" ]]; then
    run_stage --no-plot sana-terminal-blend-holdout400 "$blend_fid/completion.json" \
        "${velocity_env[@]}" "$py" "$blend_holdout" confirm
fi
if [[ -s "$blend_fid/completion.json" ]]; then
    run_stage sana-terminal-blend-verify400 "$blend_fid/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$blend_holdout" verify
fi
if [[ -s "$blend_fid/verified.sha256" ]]; then
    run_stage --no-plot sana-terminal-blend-final-gate "$blend_final/decision.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_blend_final5000.py" gate
fi
if [[ -s "$blend_final/decision.json" && -s "$public_final/verified.sha256" ]] &&
    "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$blend_final/decision.json"; then
    run_stage --no-plot sana-terminal-blend-final5000 "$blend_final/completion.json" \
        "${velocity_env[@]}" OPENBLAS_NUM_THREADS=4 "$py" "$dir/sana_blend_final5000.py" run
fi
if [[ -s "$blend_final/completion.json" ]]; then
    run_stage sana-terminal-blend-verify5000 "$blend_final/verified.sha256" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 "$py" "$dir/sana_blend_final5000.py" verify
fi

if [[ -s results/flux/extended_supervisor_holdout/confirmation.json ]]; then
    run_stage flux-final5000 results/flux/extended_final5000/completion.json \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_final5000.py"
fi

# A closed optimizer can still supply one absolute final5000 result for its incumbent.
for control_model in flux sana; do
    if [[ "$control_model" == sana ]]; then
        control_parent=results/sana/frozen_supervisor_final5000_v1
        control_pythonpath="artifacts/software/triton34:$PYTHONPATH"
    else
        control_parent=results/flux/extended_final5000
        control_pythonpath="$PYTHONPATH"
    fi
    control_output="results/$control_model/unified_native_final5000_v1"
    if [[ -s "$control_parent/completion.json" && -s "$control_output/implementation.json" ]]; then
        run_stage "$control_model-common-final5000" "$control_output/completion.json" \
            env -u MKL_NUM_THREADS PYTHONPATH="$control_pythonpath" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
            "$py" "$dir/unified_sana_flux_final5000.py" "$control_model" evaluate
    fi
done

sana_stable=results/sana/stable_search400
sana_radius=results/sana/radius_supervisor_verification2000_v1
if [[ -s results/sana/direct_fid_v1/selection.json && -s results/sana/deterministic_down_pilot16/design.json &&
      -s results/sana/deterministic_down_pilot16/layout_validation.json && -s results/fid_protocol/protocol.json ]]; then
    run_stage sana-supervisors results/sana/stable_search400/latency.json \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 \
        "$py" "$dir/fit_stable_search.py"
fi
# Stable runs first so radius can reuse its arms. Its driver also handles partial or missing donor banks.
if [[ -s "$sana_radius/protocol.json" && -s "$sana_stable/design.json" && -s results/sana/radius_supervisor_v1/selection.json ]]; then
    run_stage sana-frozen-supervisors-2000 results/sana/radius_supervisor_verification2000_v1/confirmation.json \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 \
        "$py" "$dir/sana_radius_holdout.py"
fi
if [[ -s results/sana/stable_search400/latency.json && -s results/sana/radius_supervisor_verification2000_v1/confirmation.json ]]; then
    run_stage sana-final5000 results/sana/frozen_supervisor_final5000_v1/completion.json \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 "$py" "$dir/sana_final5000.py"
fi

if [[ -s results/flux_dev/direct_fid_gains_v1/latency.json ]]; then
    run_stage flux-dev-final5000 results/flux_dev/direct_fid_final5000/completion.json \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_final5000.py"
fi
if [[ -s "$dev_pooled_final/selection.json" ]]; then
    run_stage flux-dev-pooled-final5000 "$dev_pooled_final/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_pooled_final5000.py" evaluate
fi
if [[ -s results/flux_dev/direct_fid_final5000/completion.json && -s "$dev_pooled_final/completion.json" &&
      -s results/flux_dev/unified_native_final5000_v1/implementation.json ]]; then
    run_stage flux-dev-common-final5000 results/flux_dev/unified_native_final5000_v1/completion.json \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_unified_final5000.py" evaluate
fi

if [[ -s "$ff_gradient/fit120/verified.json" ]]; then
    run_ff_gradient_stage eval gpu quality400 fit120/verified.json ordinary/generated.json
    run_ff_gradient_stage eval gpu clock400 ordinary/generated.json ordinary/clock.json
    run_ff_gradient_stage eval gpu score400 ordinary/clock.json confirmation.json
    run_ff_gradient_stage eval cpu verify400 confirmation.json eval_verified.json
fi

head_step=results/sana/physical_head_step_fid_v1
head_step_state=implementation.json
for spec in 'driver smoke smoke.json' 'driver base fit/base/render.json' 'score propose proposal.json' \
            'driver probe fit/probe/render.json' 'score select selection.json' 'driver confirm confirm/render.json' \
            'driver clock latency.json' 'score confirm confirmation.json'; do
    read -r program step output <<< "$spec"
    if [[ -s "$head_step/$head_step_state" ]]; then
        run_stage --no-plot "sana-weight-step-$program-$step" "$head_step/$output" \
            "${schnell_context_env[@]}" PYTHONPATH="$dir:$PYTHONPATH" "$py" "$dir/sana_head_step_$program.py" "$step"
    fi
    head_step_state="$output"
done

# Finish other ready 5,000-image comparisons and the smaller BF16 controls before new searches.
if [[ -s "$sana_kv/completion.json" && -s results/sana/masked_kv_final5000_v1/implementation.json ]]; then
    run_stage sana-masked-kv-final5000 results/sana/masked_kv_final5000_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_masked_kv_final5000.py" run
fi
if [[ -s results/pixart/validated_fid_step_v1/selection.json ]]; then
    run_stage pixart-fid-validated-step-confirm results/pixart/validated_fid_step_confirm800_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_validated_step.py" confirm
fi
if [[ -s results/pixart/fullpanel_up_confirm800_v1/completion.json &&
      -s results/pixart/terminal_scale_confirm800_v1/completion.json &&
      -s results/pixart/shrunk_up_confirm800_v1/completion.json &&
      -s results/pixart/validated_fid_step_confirm800_v1/completion.json ]]; then
    run_stage pixart-terminal-fid-final5000 results/pixart/terminal_fid_final5000_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_final_native_fid.py"
fi
if [[ -s "$error_grid/selection.json" && ! -s "$error_grid/completion.json" ]]; then
    if "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["winner"] != "stock")' "$error_grid/selection.json"; then
        # Rebuild closure if a process exited between writing selection and completion.
        run_stage --no-plot flux-error-grid-stock-completion "$error_grid/completion.json" \
            "${schnell_context_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_error_grid_score.py" select
    else
        run_error_grid_phase render gpu holdout-native selection.json holdout/native/generated.json
        run_error_grid_phase render gpu holdout-bf16 holdout/native/generated.json holdout/bf16/generated.json
        run_error_grid_phase score cpu feature-holdout holdout/bf16/generated.json holdout/banks.json
        run_error_grid_phase score cpu holdout holdout/banks.json holdout_fid.json
        run_error_grid_phase render gpu clock-native holdout_fid.json clock/native/timing.json
        run_error_grid_phase render gpu clock-bf16 clock/native/timing.json clock/bf16/timing.json
        run_error_grid_phase score cpu finish clock/bf16/timing.json completion.json
    fi
fi

for bf16_model in pixart sana flux; do
    case "$bf16_model" in
        pixart) bf16_parent=results/pixart/terminal_fid_final5000_v1 ;;
        sana) bf16_parent=results/sana/frozen_supervisor_final5000_v1 ;;
        flux) bf16_parent=results/flux/extended_final5000 ;;
    esac
    bf16_output="results/$bf16_model/common_bf16_final5000_v1"
    if [[ -s "$bf16_parent/completion.json" && -s "$bf16_output/protocol.json" ]]; then
        run_stage "$bf16_model-bf16-common5000" "$bf16_output/completion.json" \
            env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH="$dir:$PYTHONPATH" \
            "$py" "$dir/common_bf16_baselines.py" "$bf16_model" run
    fi
    if [[ -s "$bf16_output/completion.json" ]]; then
        run_stage "$bf16_model-bf16-common5000-verify" "$bf16_output/verified.sha256" \
            env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH="$dir:$PYTHONPATH" \
            "$py" "$dir/common_bf16_baselines.py" "$bf16_model" verify
    fi
done

recode_fid=results/pixart/activation_recode_fid_v1
if [[ -s "$recode_fid/protocol.json" && -s "$recode_smoke/completion.json" && ! -s "$recode_fid/implementation.json" ]] &&
    "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["advance"] is not True)' "$recode_smoke/completion.json"; then
    run_stage --no-plot pixart-stored-scale-bind "$recode_fid/implementation.json" \
        "${recode_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/pixart_recode_fid.py" bind
fi
if [[ -s "$recode_fid/implementation.json" ]]; then
    run_stage --no-plot pixart-stored-scale-fid200-first "$recode_fid/search-a/completion.json" \
        "${recode_env[@]}" "$py" "$dir/pixart_recode_fid.py" search-a
fi
if [[ -s "$recode_fid/search-a/completion.json" ]]; then
    run_stage --no-plot pixart-stored-scale-fid200-repeat "$recode_fid/search-b/completion.json" \
        "${recode_env[@]}" "$py" "$dir/pixart_recode_fid.py" search-b
fi
if [[ -s "$recode_fid/search-b/completion.json" ]]; then
    run_stage --no-plot pixart-stored-scale-fid200-select "$recode_fid/selection.json" \
        "${recode_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/pixart_recode_fid.py" select
fi
if [[ -s "$recode_fid/selection.json" ]]; then
    run_stage pixart-stored-scale-fid400 "$recode_fid/completion.json" \
        "${recode_env[@]}" "$py" "$dir/pixart_recode_fid.py" confirm
fi
if [[ -s "$recode_fid/completion.json" ]]; then
    run_stage pixart-stored-scale-fid400-verify "$recode_fid/verified.json" \
        "${recode_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/pixart_recode_fid.py" verify
fi
dev_dyadic=results/flux_dev/text_ff_dyadic_fid_v1
dev_dyadic_env=(env -u MKL_NUM_THREADS PYTHONPATH="$dir:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4)
if [[ -s "$dev_dyadic/implementation.json" && -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage flux-dev-dyadic-fid128 "$dev_dyadic/selection.json" \
        "${dev_dyadic_env[@]}" "$py" "$dir/flux_dev_dyadic_fid.py" fit
fi
if [[ -s "$dev_dyadic/selection.json" ]]; then
    run_stage flux-dev-dyadic-fid256 "$dev_dyadic/completion.json" \
        "${dev_dyadic_env[@]}" "$py" "$dir/flux_dev_dyadic_fid.py" confirm
fi
if [[ -s "$dev_dyadic/completion.json" ]]; then
    verify_dev_dyadic() {
        "${dev_dyadic_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_dev_dyadic_fid.py" verify &&
            sha256sum "$dev_dyadic/completion.json" > "$dev_dyadic/verified.sha256.tmp" &&
            mv "$dev_dyadic/verified.sha256.tmp" "$dev_dyadic/verified.sha256"
    }
    run_stage flux-dev-dyadic-verify "$dev_dyadic/verified.sha256" verify_dev_dyadic
fi
official_int4=results/sana/official_int4_comparator_v1
official_int4_env=(env PYTHONPATH="$dir:$PYTHONPATH" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2)
if [[ -s "$official_int4/protocol.json" && -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage sana-official-int4-smoke "$official_int4/smoke.json" \
        "${official_int4_env[@]}" "$py" "$dir/sana_official_int4_fid.py" smoke
fi
if [[ -s "$official_int4/smoke.json" ]]; then
    run_stage sana-official-int4-fid400 "$official_int4/completion.json" \
        "${official_int4_env[@]}" "$py" "$dir/sana_official_int4_fid.py" run
fi
if [[ -s "$official_int4/completion.json" ]]; then
    run_stage sana-official-int4-verify400 "$official_int4/verified.sha256" \
        "${official_int4_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_official_int4_fid.py" verify
fi
rank_fid=results/pixart/archive_rank_fid_v1/direct_fid_v1
if [[ -s "$rank_fid/protocol.json" && -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage pixart-mixed-rank-fid100-and-fid400 "$rank_fid/completion.json" \
        env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH="$dir:$PYTHONPATH" "$py" "$dir/pixart_rank_fid.py" run
fi
lattice_fid=results/pixart/rank32_lattice_direct_fid_v1
if [[ -s "$lattice_smoke/completion.json" && -s "$lattice_fid/implementation.json" && ! -s "$lattice_fid/selection.json" ]] &&
    "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["advance"] is not True)' "$lattice_smoke/completion.json"; then
    run_stage pixart-hybrid-native-fid200 "$lattice_fid/selection.json" \
        "${lattice_env[@]}" "$py" "$dir/pixart_lattice_direct_fid.py" search
fi
if [[ -s "$lattice_fid/selection.json" ]]; then
    run_stage pixart-hybrid-native-factorial400 "$lattice_fid/completion.json" \
        "${lattice_env[@]}" "$py" "$dir/pixart_lattice_direct_fid.py" confirm
fi
if [[ -s "$lattice_fid/completion.json" ]]; then
    run_stage pixart-hybrid-native-factorial400-verify "$lattice_fid/verified.json" \
        "${lattice_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/pixart_lattice_direct_fid.py" verify
fi

cfg_image=results/sana/public_cfg_image_fid_v1
if [[ -s "$cfg_image/protocol.json" && -s "$velocity_fid/search-a/completion.json" &&
      -s "$velocity_fid/search-b/completion.json" ]]; then
    run_stage --no-plot sana-cfg-image-fid400-first "$cfg_image/search-a/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_cfg_image_fid.py" search-a
fi
if [[ -s "$cfg_image/search-a/completion.json" ]]; then
    run_stage --no-plot sana-cfg-image-fid400-repeat "$cfg_image/search-b/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_cfg_image_fid.py" search-b
fi
if [[ -s "$cfg_image/search-b/completion.json" ]]; then
    run_stage --no-plot sana-cfg-image-select "$cfg_image/selection.json" \
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_cfg_image_fid.py" select
fi
if [[ -s "$cfg_image/selection.json" ]]; then
    run_stage sana-cfg-native-bf16-holdout400 "$cfg_image/completion.json" \
        "${velocity_env[@]}" "$py" "$dir/sana_cfg_image_fid.py" confirm
fi
if [[ -s "$cfg_image/completion.json" ]]; then
    verify_cfg_image() {
        "${velocity_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/sana_cfg_image_fid.py" verify &&
            sha256sum "$cfg_image/completion.json" > "$cfg_image/verified.sha256.tmp" &&
            mv "$cfg_image/verified.sha256.tmp" "$cfg_image/verified.sha256"
    }
    run_stage sana-cfg-native-bf16-verify400 "$cfg_image/verified.sha256" verify_cfg_image
fi
sana_depth=results/sana/depth_fid_v1
if [[ -s results/pixart/masked_kv_final5000_v1/completion.json && -s "$sana_depth/initialization.json" ]]; then
    run_stage sana-depth-fid100 "$sana_depth/fit_selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_depth_search.py" fit
fi
if [[ -s "$sana_depth/fit_selection.json" ]]; then
    run_stage sana-depth-fid160 "$sana_depth/line_selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_depth_search.py" line
fi
# Both optimizers use these confirmation prompts. Freeze both choices before revealing either FID400.
if [[ -s "$sana_null/selection.json" && -s "$sana_depth/line_selection.json" ]]; then
    run_stage sana-null-value-fid400 "$sana_null/completion.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_null_value_fid.py" confirm
fi
sana_null_local="$sana_null/local_comparison400"
if [[ -s "$sana_null/selection.json" && -s "$sana_null_local/implementation.json" ]]; then
    run_stage sana-null-local-selection "$sana_null_local/selection.json" \
        env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" "$dir/sana_null_local_comparison.py" select
fi
if [[ -s "$sana_null_local/selection.json" && -s "$sana_null/completion.json" && -s "$sana_depth/line_selection.json" ]]; then
    run_stage sana-null-local-fid400 "$sana_null_local/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" "$dir/sana_null_local_comparison.py" confirm
fi
if [[ -s "$sana_depth/line_selection.json" && -s "$sana_depth/confirmation_protocol.json" &&
      ( ! -s "$sana_null/fid_protocol.json" || -s "$sana_null/selection.json" ) ]]; then
    run_stage sana-depth-fid400 "$sana_depth/completion.json" \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_depth_confirm.py" run
fi
if [[ -s "$sana_depth/line_selection.json" && -s "$sana_depth/gradient_audit/protocol.json" ]]; then
    run_stage sana-depth-gradient-audit "$sana_depth/gradient_audit/line.json" \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_depth_gradient_audit.py" line
fi
if [[ -s results/pixart/gptq_transfer400_v1/state_binding.json ]]; then
    run_stage pixart-gptq-fid-transfer400 results/pixart/gptq_transfer400_v1/completion.json \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" "$dir/pixart_gptq_transfer400.py" run
fi
if [[ -s results/pixart/gptq_transfer400_v1/completion.json ]]; then
    run_stage pixart-gptq-fid-transfer400-verify results/pixart/gptq_transfer400_v1/verified.sha256 \
        verify_native_comparison results/pixart/gptq_transfer400_v1 pixart_gptq_transfer400.py 1
fi
if [[ -s "$sana_null/selection.json" && -s "$sana_null/ordinary_repeat128/protocol.json" ]]; then
    run_stage sana-null-v-ordinary-repeat128 "$sana_null/ordinary_repeat128/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" "$dir/sana_null_value_repeat.py" run
fi
if [[ -s results/pixart/masked_kv_final5000_v1/completion.json && -s results/pixart/reround_fid_v1/protocol.json ]]; then
    run_stage pixart-fid-reround results/pixart/reround_fid_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/pixart_reround_fid.py" run
fi
if [[ -s results/pixart/reround_fid_v1/completion.json && -s results/pixart/reround_ordinary400_v1/implementation.json ]]; then
    run_stage pixart-reround-ordinary400 results/pixart/reround_ordinary400_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/pixart_reround_ordinary400.py" run
fi
flux_terminal=results/flux/terminal_gain_fid_v1
if [[ -s results/pixart/masked_kv_final5000_v1/completion.json && -s "$flux_terminal/fit/implementation.json" &&
      -s "$flux_terminal/confirm_implementation.json" ]]; then
    run_stage flux-terminal-gain-fid128 "$flux_terminal/fit/selection.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_terminal_fit.py" run
fi
if [[ -s "$flux_terminal/fit/selection.json" && -s "$flux_terminal/confirm_implementation.json" ]]; then
    run_stage flux-terminal-gain-fid400 "$flux_terminal/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_terminal_confirm.py" run
fi
flux_terminal_final=results/flux/terminal_gain_final5000_v1
if [[ -s "$flux_terminal/completion.json" && -s "$flux_terminal_final/implementation.json" ]]; then
    run_stage flux-terminal-final-gate "$flux_terminal_final/selection.json" \
        env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_terminal_final5000.py" gate
fi
dev_steps=results/flux_dev/step8_fid_fidelity_v1
if [[ -s results/pixart/masked_kv_final5000_v1/completion.json && -s "$dev_steps/implementation.json" ]]; then
    run_stage flux-dev-eight-step-fid "$dev_steps/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_step8_fidelity.py" run
fi
dev_v=results/flux_dev/v_row_gain_fid_v1
if [[ -s results/pixart/masked_kv_final5000_v1/completion.json && -s "$dev_v/implementation.json" ]]; then
    run_stage flux-dev-v-row-fid128 "$dev_v/selection.json" \
        env -u MKL_NUM_THREADS PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
            "$py" "$dir/flux_dev_v_row_fid.py" fit
fi
if [[ -s "$dev_v/selection.json" ]]; then
    run_stage flux-dev-v-row-fid256 "$dev_v/completion.json" \
        env -u MKL_NUM_THREADS PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
            "$py" "$dir/flux_dev_v_row_fid.py" confirm
fi
dev_floor=results/flux_dev/text_ff_floor_fid_v1
dev_floor_trajectory=results/flux_dev/text_ff_floor_trajectory_v1
dev_floor_final=results/flux_dev/text_ff_floor_final5000_v1
dev_floor_env=(env -u MKL_NUM_THREADS PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4)
verify_dev_floor_output() {
    local script=$1 folder=$2
    "${dev_floor_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/$script" verify &&
        sha256sum "$folder/completion.json" > "$folder/verified.sha256.tmp" &&
        mv "$folder/verified.sha256.tmp" "$folder/verified.sha256"
}
if [[ -s "$dev_floor/protocol.json" && -s "$dev_floor/implementation.json" && -s "$dev_floor_trajectory/protocol.json" ]]; then
    run_stage flux-dev-text-floor-trajectory "$dev_floor_trajectory/completion.json" \
        "${dev_floor_env[@]}" "$py" "$dir/flux_dev_floor_trajectory.py" run
fi
if [[ -s "$dev_floor_trajectory/completion.json" ]]; then
    run_stage flux-dev-text-floor-trajectory-verify "$dev_floor_trajectory/verified.sha256" \
        verify_dev_floor_output flux_dev_floor_trajectory.py "$dev_floor_trajectory"
fi
if [[ -s results/pixart/masked_kv_final5000_v1/completion.json && -s "$dev_floor/implementation.json" ]]; then
    run_stage flux-dev-text-floor-fid128 "$dev_floor/selection.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_floor_fid.py" fit
fi
if [[ -s "$dev_floor/selection.json" ]]; then
    run_stage flux-dev-text-floor-fid256 "$dev_floor/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_floor_fid.py" confirm
fi
if [[ -s "$dev_floor/completion.json" && -s "$dev_floor_final/implementation.json" ]]; then
    run_stage flux-dev-text-floor-final-gate "$dev_floor_final/selection.json" \
        "${dev_floor_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_dev_floor_final5000.py" gate
fi
dev_v_final=results/flux_dev/v_row_gain_final5000_v1
if [[ -s "$dev_v/completion.json" && -s "$dev_v_final/implementation.json" ]]; then
    run_stage flux-dev-v-row-final-gate "$dev_v_final/selection.json" \
        env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
            "$py" "$dir/flux_dev_v_row_final5000.py" gate
fi

# Frozen physical winners and the studies that supply the four-model final panel.
kv_images=results/pixart/masked_kv_fid_v1
trajectory=results/pixart/trajectory_gain_fid_v1
physical_final=results/pixart/trajectory_physical_final5000_v1
line_final=results/pixart/trajectory_physical_line_final5000_v1
if [[ -s "$physical_final/selection.json" && -s "$line_final/selection.json" && -s "$kv_images/completion.json" &&
      -s results/pixart/masked_kv_final5000_v1/protocol.json ]]; then
    run_stage pixart-masked-kv-final5000 results/pixart/masked_kv_final5000_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$py" "$dir/pixart_kv_final5000.py"
fi
# Wait for an active grid run so full can inherit its three measured controls.
if [[ -s "$physical_final/selection.json" && -s "$line_final/selection.json" && -s "$trajectory/confirm/completion.json" &&
      -s results/pixart/trajectory_gain_final5000_v1/protocol.json &&
      ( ! -s results/pixart/masked_kv_final5000_v1/execution.json || -s results/pixart/masked_kv_final5000_v1/completion.json ) ]]; then
    run_stage pixart-trajectory-gain-final5000 results/pixart/trajectory_gain_final5000_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_trajectory_final5000.py"
fi

# Extra final candidates use the native controls from their completed common studies.
if [[ -s "$flux_terminal_final/selection.json" && -s results/flux/unified_native_final5000_v1/completion.json ]]; then
    run_stage flux-terminal-final5000 "$flux_terminal_final/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_terminal_final5000.py" run
fi
if [[ -s "$flux_terminal_final/completion.json" ]]; then
    verify_flux_terminal_final() {
        env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
            "$py" "$dir/flux_terminal_final5000.py" verify &&
            sha256sum "$flux_terminal_final/completion.json" > "$flux_terminal_final/verified.sha256.tmp" &&
            mv "$flux_terminal_final/verified.sha256.tmp" "$flux_terminal_final/verified.sha256"
    }
    run_stage flux-terminal-final-verify "$flux_terminal_final/verified.sha256" verify_flux_terminal_final
fi
if [[ -s "$dev_floor_final/selection.json" && ! -s "$dev_floor_final/completion.json" ]]; then
    if [[ -s results/flux_dev/unified_native_final5000_v1/completion.json ]]; then
        run_stage flux-dev-text-floor-final5000 "$dev_floor_final/completion.json" \
            "${dev_floor_env[@]}" "$py" "$dir/flux_dev_floor_final5000.py" run
    elif "$py" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["advance"] is not False)' "$dev_floor_final/selection.json"; then
        # Recover an interruption between freezing a closed gate and publishing its zero-image receipt.
        run_stage flux-dev-text-floor-final-close "$dev_floor_final/completion.json" \
            "${dev_floor_env[@]}" CUDA_VISIBLE_DEVICES='' "$py" "$dir/flux_dev_floor_final5000.py" gate
    fi
fi
if [[ -s "$dev_floor_final/completion.json" ]]; then
    run_stage flux-dev-text-floor-final-verify "$dev_floor_final/verified.sha256" \
        verify_dev_floor_output flux_dev_floor_final5000.py "$dev_floor_final"
fi
if [[ -s "$dev_v_final/selection.json" && -s results/flux_dev/unified_native_final5000_v1/completion.json ]]; then
    run_stage flux-dev-v-row-final5000 "$dev_v_final/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" "$dir/flux_dev_v_row_final5000.py" run
fi

run_stage terminal-gradient results/pixart/terminal_gradient_cpu_scorer/selection.json \
    "$py" "$dir/pixart_terminal_cpu_scorer.py"
run_stage pixart-bias results/pixart/fid_bias_v2/latency.json \
    "$py" "$dir/pixart_bias_search.py"
run_stage pixart-confirm results/pixart/terminal_gradient_confirm400/latency.json \
    "$py" "$dir/confirm_pixart_terminal.py" --require-scalar
packed_out=results/pixart/last_step_replay_v2
run_stage pixart-last-step-fit-v2 "$packed_out/selection.json" \
    env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_last_step_fit.py" --out "$packed_out"
if [[ -s "$packed_out/selection.json" ]]; then
    run_stage pixart-last-step-verification-v2 "$packed_out/independent/completion.json" \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_last_step_verify.py" --out "$packed_out"
fi
export OPENBLAS_NUM_THREADS=1
run_stage pixart-terminal-up-fit results/pixart/terminal_up_fid_v1/selection.json \
    env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_up_fit.py"
run_stage pixart-terminal-up-kid results/pixart/terminal_up_kid_v1/selection.json \
    env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_up_kid_fit.py"
if [[ -s results/flux/direct_fid_gains_v1/latency.json && -s results/flux/extended_supervisor_holdout/selection.json ]]; then
    run_stage flux-supervisors-256 results/flux/supervisor_comparison256/confirmation.json \
        "$py" "$dir/flux_supervisor_confirm256.py"
fi
if [[ -s results/pixart/terminal_up_fid_v1/selection.json ]]; then
    run_stage pixart-terminal-up-320 results/pixart/terminal_up_confirm/completion.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_up_confirm.py"
fi
if [[ -s results/pixart/terminal_up_kid_v1/selection.json ]]; then
    run_stage pixart-terminal-up-kid-320 results/pixart/terminal_up_kid_confirm/completion.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_up_confirm.py" --supervisor kid
fi
run_stage pixart-fullpanel-up-fid400 results/pixart/fullpanel_up_fid400_v1/selection.json \
    env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_fullpanel_fit.py"
if [[ -s results/sana/radius_supervisor_v1/selection.json ]]; then
    run_stage sana-radius-confirm256 results/sana/radius_supervisor_v1/confirmation.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/sana_radius_supervisor.py" confirm
fi
if [[ -s results/pixart/fullpanel_up_fid400_v1/selection.json ]]; then
    run_stage pixart-e4m3-scale-fid100 results/pixart/terminal_scale_fid100_v1/selection.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_scale_fit.py"
    run_stage pixart-fid-validated-step results/pixart/validated_fid_step_v1/selection.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_validated_step.py" fit
    run_stage pixart-shrunk-up-fid400 results/pixart/fullpanel_shrunk_fid400_v1/selection.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_shrunk_fid.py"
    run_stage pixart-fullpanel-up-confirm800 results/pixart/fullpanel_up_confirm800_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_fullpanel_confirm.py"
fi
if [[ -s results/pixart/terminal_scale_fid100_v1/selection.json ]]; then
    run_stage pixart-scale-confirm800 results/pixart/terminal_scale_confirm800_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_scale_confirm.py"
fi
if [[ -s results/pixart/fullpanel_shrunk_fid400_v1/selection.json ]]; then
    run_stage pixart-shrunk-up-confirm800 results/pixart/shrunk_up_confirm800_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_shrunk_confirm.py"
fi
if [[ -s results/pixart/shrunk_up_confirm800_v1/completion.json ]]; then
    run_stage pixart-shrink-forecast800 results/pixart/terminal_forecast800/shrunk_FID400_result.json \
        "$py" "$dir/pixart_forecast800.py" evaluate
fi
if [[ -s results/sana/large_real_supervisor_confirm256_v1/protocol.json ]]; then
    run_stage sana-large-reference-confirm256 results/sana/large_real_supervisor_confirm256_v1/confirmation.json \
        env OPENBLAS_NUM_THREADS=1 "$py" "$dir/sana_large_real_confirm.py"
fi
if [[ -s results/fid_protocol/real_fit2500/real_fit2500.json && -s results/pixart/large_real_shrunk_confirm800_v1/preregistration.json ]]; then
    run_stage pixart-large-reference-fid400 results/pixart/large_real_shrunk_fid400_v1/selection.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_large_real_fit.py"
fi
if [[ -s results/pixart/large_real_shrunk_fid400_v1/selection.json ]]; then
    run_stage pixart-fid-native-teacher-error results/pixart/terminal_teacher_error/fid_updates.json \
        "$py" "$dir/pixart_teacher_error.py"
fi
if [[ -s results/pixart/large_real_shrunk_fid400_v1/selection.json && -s results/pixart/shrunk_up_confirm800_v1/completion.json ]]; then
    run_stage pixart-large-reference-confirm800 results/pixart/large_real_shrunk_confirm800_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_reference_confirm.py"
fi
if [[ -s results/pixart/large_real_shrunk_kid400_v1/design.json && -s results/pixart/large_real_fid_kid_confirm400_v1/protocol.json ]]; then
    run_stage pixart-large-reference-kid400 results/pixart/large_real_shrunk_kid400_v1/selection.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_large_real_kid_fit.py"
fi
if [[ -s results/pixart/large_real_shrunk_kid400_v1/selection.json && -s results/pixart/large_real_shrunk_fid400_v1/selection.json ]]; then
    run_stage pixart-reconstruction-constraint results/pixart/terminal_reconstruction_ellipsoid_v1/diagnostic.json \
        "$py" "$dir/pixart_reconstruction_ellipsoid.py"
    run_stage pixart-kid-native-teacher-error results/pixart/terminal_teacher_error/including_kid.json \
        "$py" "$dir/pixart_teacher_error.py" --include-kid
    run_stage pixart-large-reference-headtohead results/pixart/large_real_fid_kid_confirm400_v1/completion.json \
        env OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_fid_kid_confirm400.py"
fi
if [[ -s results/pixart/terminal_reconstruction_ellipsoid_v1/image_replay/design.json ]]; then
    run_stage pixart-constrained-image-replay results/pixart/terminal_reconstruction_ellipsoid_v1/image_replay/scores.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_constrained_replay.py"
fi
if [[ -s results/pixart/terminal_reconstruction_ellipsoid_v1/image_replay/scores.json && -s results/pixart/large_real_fid_kid_confirm400_v1/completion.json ]]; then
    run_stage pixart-constrained-ordinary400 results/pixart/terminal_reconstruction_ellipsoid_v1/ordinary_confirm400/completion.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_constrained_confirm.py"
fi
if [[ -s results/pixart/large_real_fid_kid_confirm400_v1/completion.json && -s results/pixart/fid_kid_scope_baselines400_v1/implementation.json ]]; then
    run_stage pixart-scope-baselines400 results/pixart/fid_kid_scope_baselines400_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_scope_baselines400.py"
fi
kv_fit=results/pixart/text_kv_fid_v1/calibration
if [[ -s "$kv_fit/protocol.json" && -s "$kv_images/implementation.json" ]]; then
    run_stage pixart-masked-kv-calibration "$kv_fit/completion.json" \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_text_kv_calibrate.py"
fi
if [[ -s "$kv_fit/completion.json" ]]; then
    run_stage pixart-masked-kv-fid200 "$kv_images/selection.json" \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_kv_fid_search.py" search
fi
if [[ -s "$kv_images/selection.json" ]]; then
    run_stage pixart-masked-kv-ordinary800 "$kv_images/completion.json" \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_kv_fid_search.py" confirm
fi
if [[ -s "$kv_images/completion.json" && -s results/pixart/masked_kv_fid_forecast800/forecast.json ]]; then
    run_stage pixart-masked-kv-forecast800 results/pixart/masked_kv_fid_forecast800/outcome.json \
        "$py" "$dir/pixart_kv_fid_forecast.py" compare
fi
if [[ -s "$kv_images/completion.json" && -s "$trajectory/implementation.json" ]]; then
    run_stage pixart-trajectory-gain-pilot "$trajectory/pilot/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_trajectory_gain.py" pilot
fi
if [[ -s "$trajectory/pilot/completion.json" ]]; then
    run_stage pixart-trajectory-gain-fit "$trajectory/fit/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_gain_layer_contributions.py" fit
fi
layer_fit=results/pixart/trajectory_gain_layer_contributions_v1
if [[ -s "$trajectory/fit/completion.json" && -s "$layer_fit/analysis_protocol.json" ]]; then
    run_stage pixart-fid-block-contributions "$layer_fit/ste_geometry.json" \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_fid_layer_geometry.py" ste
fi
secant=results/pixart/trajectory_gain_finite_difference_v1
if [[ -s "$kv_images/completion.json" && -s "$secant/implementation.json" ]]; then
    run_stage pixart-trajectory-secant-fit "$secant/fit/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_gain_finite_difference.py" fit
fi
if [[ -s "$secant/fit/completion.json" && -s "$trajectory/fit/completion.json" ]]; then
    run_stage pixart-trajectory-secant-comparison "$secant/fit/ste_comparison.json" \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_gain_finite_difference.py" compare
fi
if [[ -s "$secant/fit/completion.json" && -s results/pixart/trajectory_gain_context_v1/design.json ]]; then
    run_stage pixart-physical-fid-context results/pixart/trajectory_gain_context_v1/result.json \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_gain_fid_context.py" analyze
fi
if [[ -s "$secant/fit/ste_comparison.json" && -s results/pixart/trajectory_gain_slope_error_v1/design.json ]]; then
    run_stage pixart-trajectory-gain-slope-errors results/pixart/trajectory_gain_slope_error_v1/result.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_gain_slope_error.py" analyze
fi
if [[ -s "$secant/fit/ste_comparison.json" && -s results/pixart/secant_trajectory_v1/design.json ]]; then
    run_stage pixart-trajectory-secant-latents results/pixart/secant_trajectory_v1/result.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_secant_trajectory.py" analyze
fi
local_kv=results/pixart/trajectory_local_kv_secant_v1
line=results/pixart/trajectory_physical_line_v1
poll=results/pixart/trajectory_poll_winner_v1
if [[ -s "$poll/fit.json" && -s "$line/implementation.json" ]]; then
    run_stage pixart-physical-line-fit "$line/fit.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_physical_line_search.py" fit
fi
group_v=results/pixart/gradient_group_fid_v1
if [[ -s "$group_v/implementation.json" && -s "$line/fit.json" ]]; then
    run_stage pixart-group-v-fit "$group_v/fit.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_group_v_fit.py" fit
fi
# Replay physical training scores before a candidate can consume held-out images.
run_group_panel() {
    local stage=$1
    [[ -s "$group_v/fit.json" ]] &&
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 \
            "$py" "$dir/pixart_group_v_fit.py" fit &&
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 \
            "$py" "$dir/pixart_group_v_panels.py" "$stage"
}
if [[ -s "$group_v/fit.json" && -s "$group_v/panel_implementation.json" ]]; then
    group_advance=$("$py" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["advance"]))' "$group_v/fit.json")
    if [[ "$group_advance" == 0 || -s "$poll/search/selection.json" ]]; then
        run_stage pixart-group-v-search "$group_v/search/selection.json" \
            run_group_panel search
    fi
    if [[ -s "$group_v/search/selection.json" ]]; then
        group_advance=$("$py" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["advance"]))' "$group_v/search/selection.json")
        if [[ "$group_advance" == 0 || -s "$poll/confirm/completion.json" ]]; then
            run_stage pixart-group-v-confirm "$group_v/confirm/completion.json" \
                run_group_panel confirm
        fi
    fi
fi
if [[ -s "$secant/fit/ste_comparison.json" && -s "$local_kv/fit_implementation.json" ]]; then
    run_stage pixart-local-output-fid-fit-shared-backward "$local_kv/fit.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_local_secant_fit.py" fit
fi
cache_pilot=results/pixart/fixed_kv_cache_pilot_v1
if [[ -s "$line/fit.json" && -s "$cache_pilot/protocol.json" ]]; then
    run_stage pixart-fixed-kv-query-speed "$cache_pilot/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_fixed_kv_cache_pilot.py" run
fi
if [[ -s "$local_kv/fit.json" ]]; then
    run_stage pixart-fid-directions-plot results/reports/direct_fid/pixart_fid40_local_directions.json \
        env CUDA_VISIBLE_DEVICES='' "$py" "$dir/plot_pixart_fid_directions.py"
fi
if [[ -s "$local_kv/fit.json" && -f "$dir/pixart_trajectory_fit_cost.py" ]]; then
    run_stage pixart-fid-fit-cost results/pixart/trajectory_fit_cost_v1/fit.json \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_trajectory_fit_cost.py"
fi
if [[ -s "$local_kv/fit.json" && -s results/pixart/trajectory_gain_slope_error_v1/result.json ]]; then
    run_stage pixart-local-fid-block-contributions "$layer_fit/local_geometry.json" \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_fid_layer_geometry.py" local
fi
if [[ -s "$local_kv/fit.json" && -s "$local_kv/evaluation_protocol.json" && ! -s "$local_kv/confirm/completion.json" ]] &&
    "$py" -c 'import json,sys; sys.exit(bool(json.load(open(sys.argv[1]))["advance"]))' "$local_kv/fit.json"; then
    run_stage pixart-local-output-fid-search "$local_kv/search/selection.json" \
        "$py" "$dir/pixart_local_secant_evaluate.py" search
    if [[ -s "$local_kv/search/selection.json" ]]; then
        run_stage pixart-local-output-fid-confirm "$local_kv/confirm/completion.json" \
            "$py" "$dir/pixart_local_secant_evaluate.py" confirm
    fi
fi
run_stage flux-dev-round2-confirm results/flux_dev/direct_fid_gains_v1/latency.json \
    "$py" "$dir/search_flux_gains.py" --model dev --train-base official \
    --search-count 128 --confirm-count 256 --rounds 2 --output results/flux_dev/direct_fid_gains_v1
if [[ -s results/flux_dev/direct_fid_gains_v1/rounds/1.json && -s results/flux_dev/round2_fid_forecast_v1/dev_forecast.json ]]; then
    run_stage flux-dev-forecast-check results/flux_dev/round2_fid_forecast_v1/dev_outcome.json \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 "$py" "$dir/flux_round2_fid_forecast.py" dev evaluate
fi
if [[ -s "$trajectory/fit/completion.json" ]]; then
    run_stage pixart-trajectory-gain-search "$trajectory/search/selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_trajectory_gain.py" search
fi
if [[ -s "$trajectory/search/selection.json" && -s "$secant/fit/completion.json" ]]; then
    run_stage pixart-trajectory-secant-search "$secant/search/selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_gain_finite_difference.py" search
fi
if [[ -s "$poll/fit.json" && -s "$secant/search/selection.json" ]]; then
    run_stage pixart-fid-observed-endpoint-search "$poll/search/selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_poll_winner.py" search
fi
if [[ -s "$line/fit.json" && -s "$poll/search/selection.json" ]]; then
    run_stage pixart-physical-line-search "$line/search/selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_physical_line_search.py" search
fi
pooled=results/pixart/trajectory_pooled_fid_v1
if [[ -s "$pooled/implementation.json" && -s "$line/search/selection.json" ]]; then
    run_stage pixart-pooled-physical-fid140 "$pooled/selection.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_pooled_physical_fid.py" select
fi
if [[ -s "$local_kv/fit.json" && -s "$local_kv/evaluation_protocol.json" && -s "$secant/search/selection.json" ]]; then
    run_stage pixart-local-output-fid-search "$local_kv/search/selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_local_secant_evaluate.py" search
fi
coordinate=results/pixart/pooled_coordinate_fid_v1
if [[ -s "$coordinate/implementation.json" && -s "$pooled/selection.json" ]]; then
    run_stage pixart-direct-pooled-k-fit "$coordinate/fit.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_pooled_coordinate.py" fit
fi
two_seed=results/pixart/trajectory_seed_fid_v1
if [[ -s "$two_seed/implementation.json" && -s "$pooled/selection.json" ]]; then
    run_stage pixart-two-seed-fit "$two_seed/fit/selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_two_seed_fid.py" fit
fi
if [[ -s "$two_seed/fit/selection.json" && -s "$two_seed/attribution_design.json" ]]; then
    run_stage pixart-two-seed-attribution "$two_seed/attribution.json" \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_seed_attribution.py"
fi
if [[ -s "$trajectory/search/selection.json" ]]; then
    for gain_role in full terminal; do
        run_stage "pixart-export-fid-$gain_role" "artifacts/calibration/pixart/fid_kv_$gain_role/export.json" \
            env CUDA_VISIBLE_DEVICES='' "$py" "$dir/export_pixart_kv.py" --role "$gain_role"
    done
fi
if [[ -s "$secant/search/selection.json" ]]; then
    run_stage pixart-export-fid-physical artifacts/calibration/pixart/fid_kv_physical/export.json \
        env CUDA_VISIBLE_DEVICES='' "$py" "$dir/export_pixart_kv.py" --role physical
fi
if [[ -s "$poll/search/selection.json" ]]; then
    run_stage pixart-export-fid-poll artifacts/calibration/pixart/fid_kv_poll/export.json \
        env CUDA_VISIBLE_DEVICES='' "$py" "$dir/export_pixart_kv.py" --role poll
fi
if [[ -s "$line/search/selection.json" ]]; then
    run_stage pixart-export-fid-line artifacts/calibration/pixart/fid_kv_line/export.json \
        env CUDA_VISIBLE_DEVICES='' "$py" "$dir/export_pixart_kv.py" --role line
fi
if [[ -s "$pooled/selection.json" ]]; then
    run_stage pixart-export-fid-pooled artifacts/calibration/pixart/fid_kv_pooled/export.json \
        env CUDA_VISIBLE_DEVICES='' "$py" "$dir/export_pixart_kv.py" --role pooled
fi
if [[ -s "$coordinate/fit.json" ]]; then
    run_stage pixart-export-fid-coordinate artifacts/calibration/pixart/fid_kv_coordinate/export.json \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" "$py" "$dir/export_pixart_kv.py" --role coordinate
fi
if [[ -s "$local_kv/search/selection.json" && ! -s artifacts/calibration/pixart/fid_kv_local/export.json ]] &&
    "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "measured")' "$local_kv/search/selection.json"; then
    run_stage pixart-export-fid-local artifacts/calibration/pixart/fid_kv_local/export.json \
        env CUDA_VISIBLE_DEVICES='' "$py" "$dir/export_pixart_kv.py" --role local
fi
if [[ -s "$trajectory/search/selection.json" ]]; then
    run_stage pixart-trajectory-gain-confirm "$trajectory/confirm/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_trajectory_gain.py" confirm
fi
ref_choice=results/pixart/search_reference_choice_v1
export_smoke=results/pixart/full_export_ordinary_check_v1
if [[ -s "$export_smoke/inputs.json" && -s "$trajectory/confirm/completion.json" ]]; then
    run_stage pixart-export-ordinary-and-bf16-timing "$export_smoke/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_full_export_smoke.py" run
fi
if [[ -s "$trajectory/confirm/completion.json" && -s "$ref_choice/selection.json" ]]; then
    run_stage pixart-search-reference-ordinary400 "$ref_choice/confirm/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_search_reference_choice.py" confirm
fi
pairing=results/pixart/trajectory_gain_search_transfer_v1/pairing
if [[ -s "$ref_choice/confirm/completion.json" && -s "$pairing/search.json" ]]; then
    run_stage pixart-paired-reference-replication "$pairing/confirm.json" \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_cross_reference_fid.py" confirm
fi
if [[ -s "$ref_choice/confirm/completion.json" && -f "$dir/pixart_reference_final5000.py" ]]; then
    run_stage pixart-search-reference-final-gate "$ref_choice/final5000/selection.json" \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_reference_final5000.py" select
fi
timed_k=results/pixart/time_contrast_fid_v1
if [[ -s "$timed_k/implementation.json" && -s "$timed_k/fresh400.json" ]]; then
    run_stage pixart-time-contrast-fit "$timed_k/fit/selection.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_time_contrast_fid.py" fit
fi
if [[ -s "$trajectory/confirm/completion.json" && -s "$secant/search/selection.json" ]]; then
    run_stage pixart-trajectory-secant-confirm "$secant/confirm/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_gain_finite_difference.py" confirm
fi
if [[ -s "$poll/search/selection.json" && -s "$secant/confirm/completion.json" ]]; then
    run_stage pixart-fid-observed-endpoint-confirm "$poll/confirm/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_poll_winner.py" confirm
fi
oas=results/reports/oas_fid_selection
if [[ -s "$oas/pixart_choice.json" && -s "$oas/sana.json" && -s "$oas/flux.json" &&
      -s "$secant/confirm/completion.json" && -s "$poll/confirm/completion.json" ]]; then
    run_stage pixart-oas-fid-heldout "$oas/outcome.json" \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/oas_fid_outcome.py" outcome
fi
if [[ -s "$two_seed/fit/selection.json" && -s "$trajectory/confirm/completion.json" && -s "$poll/confirm/completion.json" ]]; then
    run_stage pixart-two-seed-ordinary400 "$two_seed/confirmation.json" \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_two_seed_fid.py" evaluate
fi
joint400=results/pixart/joint_ordinary400_v1
if [[ -s "$joint400/protocol.json" && -s "$trajectory/confirm/completion.json" && -s "$ref_choice/confirm/completion.json" &&
      -s "$secant/confirm/completion.json" && -s "$poll/confirm/completion.json" ]]; then
    run_stage pixart-joint-ordinary400 "$joint400/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_joint_ordinary400.py" run
fi
if [[ -s "$sana_depth/completion.json" && -s results/sana/masked_kv_final5000_v1/completion.json &&
      -s results/sana/depth_final5000_v1/protocol.json ]]; then
    run_stage sana-depth-final5000 results/sana/depth_final5000_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_depth_final5000.py" run
fi
if [[ -s "$sana_centered/completion.json" && -s results/sana/masked_kv_final5000_v1/completion.json &&
      -s results/sana/centered_key_final5000_v1/implementation.json ]]; then
    run_stage sana-centered-key-final5000 results/sana/centered_key_final5000_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 "$py" "$dir/sana_centered_key_final5000.py" run
fi
if [[ -s "$line/search/selection.json" && -s "$poll/confirm/completion.json" ]]; then
    run_stage pixart-physical-line-confirm "$line/confirm/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_physical_line_search.py" confirm
fi
if [[ -s "$pooled/selection.json" && -s "$line/confirm/completion.json" ]]; then
    run_stage pixart-pooled-physical-confirm "$pooled/confirm/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_pooled_physical_fid.py" confirm
fi
if [[ -s "$local_kv/search/selection.json" && -s "$secant/confirm/completion.json" ]]; then
    run_stage pixart-local-output-fid-confirm "$local_kv/confirm/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_local_secant_evaluate.py" confirm
fi
if [[ -s "$coordinate/fit.json" ]]; then
    coordinate_advance=$("$py" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["advance"]))' "$coordinate/fit.json")
    if [[ "$coordinate_advance" == 0 || -s "$poll/confirm/completion.json" ]]; then
        run_stage pixart-direct-pooled-k-confirm "$coordinate/confirm/completion.json" \
            env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_pooled_coordinate_confirm.py"
    fi
fi
if [[ -s "$coordinate/fit.json" && -s "$coordinate/final5000/implementation.json" ]] &&
    [[ "$coordinate_advance" == 0 || -s "$coordinate/confirm/completion.json" ]]; then
    run_stage pixart-direct-pooled-k-final-gate "$coordinate/final5000/selection.json" \
        env CUDA_VISIBLE_DEVICES='' PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_pooled_coordinate_final5000.py" select
fi
if [[ -s "$timed_k/fit/selection.json" && -s "$timed_k/confirm_protocol.json" ]]; then
    run_stage pixart-time-contrast-fresh400 "$timed_k/confirm/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$py" "$dir/pixart_time_contrast_confirm.py" confirm
fi
if [[ -s "$line_final/implementation.json" && -s "$line/confirm/completion.json" ]]; then
    run_stage pixart-physical-line-final-selection "$line_final/selection.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_line_final5000.py" select
fi
if [[ -s "$physical_final/implementation.json" && -s "$trajectory/confirm/completion.json" &&
      -s "$secant/confirm/completion.json" && -s "$poll/confirm/completion.json" &&
      -s "$local_kv/confirm/completion.json" ]]; then
    run_stage pixart-physical-fid-final-selection "$physical_final/selection.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_physical_final5000.py" select
fi
dev_category=results/flux_dev/category_fid_v1
if [[ -s "$dev_pooled/selection.json" && -s "$dev_category/choice.json" ]]; then
    run_stage flux-dev-category-FID-replication "$dev_category/outcome.json" \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 "$py" "$dir/flux_dev_category_fid.py" evaluate
fi
if [[ -s "$physical_final/selection.json" && -s results/pixart/masked_kv_final5000_v1/completion.json &&
      -s results/pixart/trajectory_gain_final5000_v1/completion.json ]]; then
    run_stage pixart-physical-fid-final5000 "$physical_final/completion.json" \
        env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$py" "$dir/pixart_physical_final5000.py" evaluate
fi
if [[ -s "$ref_choice/final5000/selection.json" && -s "$physical_final/completion.json" &&
      -s results/pixart/masked_kv_final5000_v1/completion.json &&
      -s results/pixart/trajectory_gain_final5000_v1/completion.json ]]; then
    run_stage pixart-reference-choice-final5000 "$ref_choice/final5000/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_reference_final5000.py" evaluate
fi
if [[ -s "$coordinate/final5000/selection.json" && -s "$physical_final/completion.json" &&
      -s results/pixart/masked_kv_final5000_v1/completion.json &&
      -s results/pixart/trajectory_gain_final5000_v1/completion.json ]]; then
    run_stage pixart-coordinate-final5000 "$coordinate/final5000/completion.json" \
        env PYTHONPATH="artifacts/software/triton34:$PYTHONPATH" OPENBLAS_NUM_THREADS=4 "$py" "$dir/pixart_pooled_coordinate_final5000.py" evaluate
fi
if [[ -s "$line_final/selection.json" && -s "$physical_final/completion.json" &&
      -s results/pixart/masked_kv_final5000_v1/completion.json && -s results/pixart/trajectory_gain_final5000_v1/completion.json ]]; then
    run_stage pixart-physical-line-final5000 "$line_final/completion.json" \
        env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$py" "$dir/pixart_line_final5000.py" evaluate
fi
if [[ -s results/pixart/large_real_oof_fid_step_v1/preflight.json && -s results/pixart/oof_step_ordinary400_v1/protocol.json ]]; then
    run_stage pixart-cross-fitted-fid-step results/pixart/large_real_oof_fid_step_v1/comparison160.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_oof_fid_step.py"
fi
if [[ -s results/pixart/large_real_oof_fid_step_v1/fit_selection.json && -s results/pixart/oof_step_ordinary400_v1/implementation.json ]]; then
    run_stage pixart-cross-fitted-ordinary400 results/pixart/oof_step_ordinary400_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_oof_confirm400.py"
fi
if [[ -s results/pixart/validated_fid_step_confirm800_v1/completion.json ]]; then
    run_stage pixart-validation-step-forecast800 results/pixart/terminal_forecast800/validation_step_result.json \
        "$py" "$dir/pixart_forecast800.py" evaluate
fi
if [[ -s results/pixart/fullpanel_scale_fid400_v1/design.json ]]; then
    run_stage pixart-e4m3-scale-fid400 results/pixart/fullpanel_scale_fid400_v1/selection.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_scale_fullpanel.py"
fi
if [[ -s results/pixart/fullpanel_scale_fid400_v1/selection.json && -s results/pixart/tied_scale_fid400_v1/design.json ]]; then
    run_stage pixart-output-tied-scale-fid400 results/pixart/tied_scale_fid400_v1/comparison160.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_tied_scale_fit.py"
fi
if [[ -s results/pixart/tied_scale_fid400_v1/comparison160.json && -s results/pixart/tied_scale_confirm400_v1/protocol.json ]]; then
    run_stage pixart-tied-scale-confirm400 results/pixart/tied_scale_confirm400_v1/completion.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_tied_scale_confirm400.py"
fi
run_stage flux-schnell results/flux/direct_fid_gains_v1/latency.json \
    "$py" "$dir/search_flux_gains.py" --model schnell --train-base custom \
    --custom-source results/flux/search1024/custom_svd_iter_r32/config.json \
    --search-count 128 --confirm-count 256 --rounds 2 --output results/flux/direct_fid_gains_v1
run_stage pixart-verification results/pixart/registered_panels_v1/verification2000/outcome.json \
    "$py" "$dir/promote_pixart.py" verification2000
if [[ -s results/flux/extended_supervisor_holdout/confirmation.json && -s results/reports/category_weighted_gain_transfer/selection.json ]]; then
    run_stage category-FID-heldout2000 results/reports/category_weighted_gain_transfer/verification2000.json \
        env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 "$py" "$dir/category_gain_transfer.py" verify2000
fi
if [[ -s "$packed_out/independent/completion.json" ]]; then
    run_stage pixart-paired-last-step-2000 results/pixart/paired_last_step_verification2000/completion.json \
        env OPENBLAS_NUM_THREADS=2 "$py" "$dir/pixart_last_step_paired2000.py"
fi
run_stage pixart-final results/pixart/registered_panels_v1/final5000/outcome.json \
    "$py" "$dir/promote_pixart.py" final5000
if [[ -s results/flux_dev/direct_fid_gains_v1/latency.json && -s results/flux_dev/bf16_confirm256_v1/protocol.json ]]; then
    run_stage flux-dev-bf16-confirm256 results/flux_dev/bf16_confirm256_v1/completion.json \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$dir/flux_dev_bf16_256.py" measure
fi

# The standalone 50-step BF16 control takes about 33 GPU hours.
dev_bf16=results/flux_dev/common_bf16_final5000_v1
if [[ -s "$dev_bf16/protocol.json" && -s results/flux_dev/unified_native_final5000_v1/completion.json &&
      -s results/pixart/masked_kv_final5000_v1/completion.json ]]; then
    run_stage flux-dev-bf16-common5000 "$dev_bf16/completion.json" \
        env -u MKL_NUM_THREADS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH="$dir:$PYTHONPATH" \
        "$py" "$dir/flux_dev_bf16_common5000.py" run
fi
if [[ -s "$dev_bf16/completion.json" ]]; then
    run_stage flux-dev-bf16-common5000-verify "$dev_bf16/verified.sha256" \
        env -u MKL_NUM_THREADS CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH="$dir:$PYTHONPATH" \
        "$py" "$dir/flux_dev_bf16_common5000.py" verify
fi
