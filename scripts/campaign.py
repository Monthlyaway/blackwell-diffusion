"""Resumable single-GPU research stages; commands and failures remain reviewable.

This driver never calls a task finished merely because its scripts ran. Final
quality selection and subsequent research iteration remain explicit stages.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"


def capture_compatible(destination, prompts, resolution, spatial_tokens, model="pixart"):
    manifest = destination / "manifest.json"
    if not manifest.exists():
        return False
    saved = json.loads(manifest.read_text())
    metadata = saved["metadata"]
    expected = {"model": model, "resolution": resolution, "denoising_steps": 4 if model == "flux" else 20,
                "tokens": 2048, "spatial_tokens": spatial_tokens, "prompts": prompts,
                "encoder_provenance": json.loads((ROOT/f"artifacts/embeddings/{model}/provenance.json").read_text())}
    expected["runtime_sha256"] = {name: hashlib.sha256((ROOT/"src/blackwell_quant"/name).read_bytes()).hexdigest()
                                  for name in ("runtime.py", "quantizer.py", "native.py", "flux_fused.py", "artifacts.py")}
    return (all(metadata.get(key) == value for key, value in expected.items())
            and len(saved.get("layers", {})) == {"pixart":280,"sana":200,"flux":418}[model]
            and all((destination / (name+".pt")).is_file() for name in saved["layers"]))


def run(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'vendor/deepcompressor'}",
                       HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    cmd = [str(PYTHON), *map(str,args)]
    print("RUN", cmd, flush=True)
    with log.open("a") as stream:
        stream.write("\nCOMMAND " + json.dumps(cmd) + "\n")
        stream.flush()
        result = subprocess.run(cmd, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {log}")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare-pixart", "generate-pixart-search"])
    parser.add_argument("--methods",nargs="+",default=["naive_unsmoothed","naive","naive_gptq","svd_iter_r32","svd_iter_r32+gptq","i1_error","i1_activation","i1_combined",
                         "i2_ridge","i3_four_over_six","i3_weight_mse","i3_output_mse","i4_token","i4_group",
                         "i5_magnitude","i5_temporal","i5_correlation","i6_spatial"])
    parser.add_argument("--search-count",type=int,default=32)
    parser.add_argument("--resolution",type=int,default=1024)
    parser.add_argument("--spatial-tokens",type=int,default=32768)
    parser.add_argument("--encoder-override")
    args=parser.parse_args()
    logs=ROOT/"artifacts/logs"
    if args.stage=="prepare-pixart":
        calibration=json.loads((ROOT/"artifacts/data/calibration.json").read_text())[:16]
        search=json.loads((ROOT/"artifacts/data/search.json").read_text())[:args.search_count]
        manifest=ROOT/"artifacts/data/pixart_encode_exploration.json"
        manifest.write_text(json.dumps(calibration+search,ensure_ascii=False,indent=2))
        encode_args = ["scripts/run_experiments.py","encode","--model","pixart","--manifest",manifest]
        encoder_record = ROOT/"artifacts/embeddings/pixart/provenance.json"
        if args.encoder_override is None and encoder_record.exists():
            args.encoder_override = json.loads(encoder_record.read_text()).get("encoder_override")
        if args.encoder_override:
            encode_args.extend(["--encoder-override", args.encoder_override])
        run(encode_args,logs/"pixart_encode.log")
        for label,offset in [("activations",0),("heldout_activations",8)]:
            dest=ROOT/"artifacts/calibration/pixart"/label
            capture_output = ROOT/"results/pixart"/f"capture_{label}_{args.resolution}"
            if not capture_compatible(dest, calibration[offset:offset+8], args.resolution, args.spatial_tokens):
                stamp = str(time.time_ns())
                if dest.exists():
                    dest.rename(dest.with_name(dest.name+".stale_"+stamp))
                if capture_output.exists():
                    capture_output.rename(capture_output.with_name(capture_output.name+".stale_"+stamp))
                run(["scripts/run_experiments.py","capture","--model","pixart","--manifest","artifacts/data/calibration.json",
                     "--limit",8,"--offset",offset,"--resolution",args.resolution,"--spatial-tokens",args.spatial_tokens,"--activation-dir",dest,
                     "--output",capture_output],logs/f"pixart_capture_{label}.log")
        run(["scripts/run_experiments.py","generate","--model","pixart","--manifest","artifacts/data/search.json",
             "--limit",args.search_count,"--resolution",args.resolution,"--output",f"results/pixart/search{args.resolution}/bf16"],logs/"pixart_search_bf16.log")
    else:
        for method in args.methods:
            run(["scripts/run_experiments.py","generate","--model","pixart","--manifest","artifacts/data/search.json",
                 "--limit",args.search_count,"--resolution",args.resolution,"--backend","native",
                 "--state-dir",f"artifacts/calibration/pixart/{method}",
                 "--output",f"results/pixart/search{args.resolution}/{method}"],logs/f"pixart_search_{method}.log")


if __name__=="__main__":
    main()
