"""Check the delivered full-trajectory PixArt checkpoint and benchmark ordinary generation."""
import argparse
import fcntl
import gc
import hashlib
from pathlib import Path
from statistics import median
import time

from PIL import Image
import torch

from blackwell_quant.native import NativeQuantLinear
from blackwell_quant.runtime import generate_one, load_pipeline, replace_layers, target_layers
import export_pixart_kv as exporter
import pixart_search_reference_choice as choice
from pixart_terminal_gradient import record
from search_fid_features import digest
from single_image_io import atomic_save_png

parent = choice.parent
ROOT, grid = parent.ROOT, choice.grid
OUT = parent.OUT.parent/"full_export_ordinary_check_v1"
STATE = ROOT/"artifacts/calibration/pixart/fid_kv_full"
ARMS = ("exported_full","bf16")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def file_info(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path))


def rgb_digest(image):
    require(image.mode=="RGB" and image.size==(1024,1024), "Expected a 1024-square RGB image")
    return hashlib.sha256(image.tobytes()).hexdigest()


def cpu_inputs():
    spec,panels = parent.load()
    selection = parent.OUT/"search/selection.json"
    selected = choice.read(selection)
    winner = selected["winners"]["full"]
    require((STATE/"export.json").is_file(), "Missing disk-exported full-trajectory model")
    exported = exporter.export("full",STATE)  # Existing-export branch checks the directory fingerprint and 56 packed ups.
    require(exported["selection_sha256"]==digest(selection) and exported["packed_kv_sha256"]==selected["physical"][winner]
            and exported["gains"]==selected["points"][winner] and (exported["layer_count"],exported["kv_projections"])==(280,56),
            "Export is not the measured physical full-trajectory winner")
    rows = panels["confirm"]
    _,report,_,done = choice.fd.verified_peer("confirm",spec,rows,choice.embedding_receipt(rows))
    end = choice.read(done)
    original_clock = parent.OUT/"confirm/latency.json"
    arms = list(dict.fromkeys(end["roles"].values()))
    grid.validate_timing(choice.read(original_clock),arms,rows,end["run"],grid.timing_order(rows,arms))
    require(len(rows)==report["n"]==400 and len(arms)==5 and end["roles"]["full"]==winner
            and set(report["feature_sha256"])==set(arms)|{"reference"} and end["selection"]==digest(selection)
            and end["latency"]==digest(original_clock) and end["seconds"]==choice.read(original_clock)["median_seconds"],
            "Expected the completed 400-prompt, five-configuration ordinary deployment")
    first = panels["search"][0]
    folder = parent.OUT/"search"
    source = folder/"images"/winner/(first["filename"]+".png")
    logged = folder/"rows"/(first["filename"]+".json")
    row_receipt = choice.read(logged)
    execution = folder/"execution.json"
    ex = choice.read(execution)
    order = grid.orders(panels["search"],list(dict.fromkeys(selected["aliases"].values())),"masked-kv/search")
    require((row_receipt["id"],row_receipt["seed"])==(first["id"],first["seed"])
            and row_receipt["images"][winner]==digest(source) and row_receipt["order"]==order[first["id"]]
            and row_receipt["run"]==selected["run"]==digest(execution) and ex["deterministic_reduction"]
            and ex["physical"]==selected["physical"] and ex["embeddings"]==choice.embedding_receipt(panels["search"])
            and ex["manifest"]==spec["panels"]["search"]["manifest"],
            "Changed fixed-reduction search prompt, image or deployment")
    with Image.open(source) as image:
        archived_rgb = rgb_digest(image)
    model_files = choice.read(grid.OUT/"implementation.json")["model_files"]
    require(all(digest(ROOT/"artifacts/models/pixart"/k)==v for k,v in model_files.items()), "Changed PixArt model files")
    layer_file = exporter.CONFIG.parent/"layer_metadata.json"
    info = dict(program=file_info(Path(__file__).resolve()),normal_entry=file_info(ROOT/"scripts/run_experiments.py"),
                runtime=file_info(ROOT/"src/blackwell_quant/runtime.py"),native=file_info(ROOT/"src/blackwell_quant/native.py"),
                deterministic_down=file_info(ROOT/"src/blackwell_quant/research/deterministic_down.py"),model_files=model_files,
                export=file_info(STATE/"export.json"),state_fingerprint=exported["state_fingerprint"],
                layer_metadata=file_info(layer_file),kv_packed_sha256=exported["packed_kv_sha256"],physical_arm=winner,
                gains=exported["gains"],selection=file_info(selection),search_execution=file_info(execution),
                row=first,embedding=file_info(ROOT/"artifacts/embeddings/pixart"/(parent.encoder_cache_key(first)+".pt")),
                source_row=file_info(logged),source_png=file_info(source),source_rgb_sha256=archived_rgb,
                ordinary400=dict(source=file_info(done),execution=file_info(parent.OUT/"confirm/execution.json"),
                                 unique_prompts=len(rows),arms=arms,rendered_images=len(arms)*len(rows),
                                 features=report["feature_sha256"],fid=end["scores"][winner]["fid"],
                                 timing=file_info(original_clock),median_seconds=end["seconds"][winner]),
                timing_rows=[dict(id=r["id"],seed=r["seed"]) for r in rows[:13]],settings=spec["settings"])
    return info,choice.read(layer_file),rows


def device_state(transformer):
    cores = {n:m for n,m in transformer.named_modules() if isinstance(m,parent.SVDQW4A4Linear)}
    hashes = {n:parent.sha_tensor(cores[n+".native"].proj_up.detach().cpu()) for n in grid.KV}
    return cores,hashes


def load_native(expected, plan):
    pipe = load_pipeline("pixart",native_checkpoint=None)
    installed = replace_layers(pipe.transformer,STATE,"native")
    require(installed==expected and len(installed)==280, "Normal entry installed different native projection metadata")
    cores,hashes = device_state(pipe.transformer)
    require(set(cores)=={n+".native" for n in expected} and
            all(isinstance(pipe.transformer.get_submodule(n),NativeQuantLinear) for n in expected) and
            all(m.precision=="nvfp4" and m.rank==32 and m.qweight.is_cuda and m.proj_down.is_cuda and m.proj_up.is_cuda
                and m.proj_up.dtype==m.proj_down.dtype==torch.bfloat16 for m in cores.values()),
            "Normal entry did not install 280 native on-device NVFP4 projections")
    signature = choice.objhash(hashes)
    require(signature==plan["kv_packed_sha256"], f"Normal-entry physical K/V mismatch: loaded {signature}")
    proof = dict(layer_count=len(cores),kv_projections=len(hashes),kv_packed_sha256=signature,up_hashes=hashes,
                 gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                 torch=str(torch.__version__),cuda=torch.version.cuda)
    return pipe,proof


def smoke(plan, expected, run):
    pipe,proof = load_native(expected,plan)
    cores,_ = device_state(pipe.transformer)
    original = {k:v.quantize for k,v in cores.items()}
    control = parent.FixedPixArtDown(pipe.transformer)
    with control.enabled():
        fixed = generate_one(pipe,"pixart",plan["row"],1024,20)
    require(not control.active and all(c.quantize==original[k] for k,c in cores.items()), "Fixed-down override remained installed")
    fixed_rgb = rgb_digest(fixed)
    if fixed_rgb!=plan["source_rgb_sha256"]:
        atomic_save_png(fixed,OUT/"fixed_mismatch.png")
        raise ValueError(f"All 56 loaded packed K/V weights match, but the fixed-down RGB hash {fixed_rgb} differs "
                         f"from {plan['source_rgb_sha256']} for {plan['row']['id']} seed {plan['row']['seed']}. "
                         "Saved fixed_mismatch.png for prompt, RNG and rendering diagnostics.")
    ordinary = generate_one(pipe,"pixart",plan["row"],1024,20)
    out = OUT/"ordinary.png"
    atomic_save_png(ordinary,out)
    rgb = rgb_digest(ordinary)
    result = dict(run=run,n_prompts=1,deploy=proof,fixed_rgb_sha256=fixed_rgb,ordinary_rgb_sha256=rgb,
                  ordinary_png=file_info(out),ordinary_equals_fixed=rgb==fixed_rgb)
    record(OUT/"smoke.json",result,immutable=True)


def benchmark(rows, expected, plan, run):
    native,proof = load_native(expected,plan)
    bf16 = load_pipeline("pixart",native_checkpoint=None)
    layers = target_layers(bf16.transformer)
    require(set(layers)==set(expected) and len(layers)==280 and not any(isinstance(m,NativeQuantLinear)
            for m in bf16.transformer.modules()) and all(isinstance(m,torch.nn.Linear) and m.weight.is_cuda
            and m.weight.dtype==torch.bfloat16 for m in layers.values()), "BF16 baseline does not contain 280 original CUDA linears")
    streams = {"bf16":bf16,"exported_full":native}
    samples = {a:[] for a in ARMS}
    warmups = {a:[] for a in ARMS}
    order = grid.timing_order(rows,list(ARMS))
    for i,row in enumerate(rows[:13]):
        for name in order[row["id"]]:
            grid.exclusive()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            image = generate_one(streams[name],"pixart",row,1024,20)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-t0
            require(image.mode=="RGB" and image.size==(1024,1024), "Timing call returned invalid RGB output")
            del image
            (warmups if i<3 else samples)[name].append(dict(id=row["id"],seed=row["seed"],seconds=seconds))
    raw = dict(run=run,warmup=3,timed=10,order=order,warmup_samples=warmups,samples=samples,
               median_seconds={k:median(r["seconds"] for r in v) for k,v in samples.items()},
               native=proof,bf16_target_count=len(layers))
    grid.validate_timing(raw,list(ARMS),rows,run,order)
    record(OUT/"latency.json",raw,immutable=True)


def check_proof(proof,plan):
    require(proof["layer_count"]==280 and proof["kv_projections"]==56 and set(proof["up_hashes"])==set(grid.KV)
            and proof["kv_packed_sha256"]==choice.objhash(proof["up_hashes"])==plan["kv_packed_sha256"]
            and proof["capability"]==[12,0] and "5090" in proof["gpu"], "Changed delivered-checkpoint device readback")


def result(plan,rows,run):
    one,clock = OUT/"smoke.json",OUT/"latency.json"
    sample,raw = choice.read(one),choice.read(clock)
    check_proof(sample["deploy"],plan)
    check_proof(raw["native"],plan)
    grid.validate_timing(raw,list(ARMS),rows,run,grid.timing_order(rows,list(ARMS)))
    require(set(raw["warmup_samples"])==set(ARMS) and
            all([(x["id"],x["seed"]) for x in v]==[(r["id"],r["seed"]) for r in rows[:3]]
                and all(0<x["seconds"]<float("inf") for x in v) for v in raw["warmup_samples"].values()),
            "Changed warmup ids, seeds or timings")
    out = OUT/"ordinary.png"
    with Image.open(out) as im:
        rgb = rgb_digest(im)
    require(sample["run"]==run and sample["n_prompts"]==1 and sample["ordinary_png"]==file_info(out)
            and rgb==sample["ordinary_rgb_sha256"] and sample["fixed_rgb_sha256"]==plan["source_rgb_sha256"]
            and sample["ordinary_equals_fixed"]==(rgb==sample["fixed_rgb_sha256"]) and raw["bf16_target_count"]==280,
            "Changed exported-model replay or BF16 benchmark")
    secs = raw["median_seconds"]
    return dict(status="verified",registration=run,smoke=file_info(one),timing=file_info(clock),
                checkpoint=plan["export"],kv_packed_sha256=plan["kv_packed_sha256"],ordinary_png=sample["ordinary_png"],
                median_seconds=secs,bf16_over_native=secs["bf16"]/secs["exported_full"],
                previous_ordinary400_native_seconds=plan["ordinary400"]["median_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","run","verify"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,expected,rows = cpu_inputs()
        registration = OUT/"inputs.json"
        done = OUT/"completion.json"
        if not registration.is_file() and args.stage=="verify":
            raise FileNotFoundError(registration)
        record(registration,plan,immutable=True)
        run = digest(registration)
        if args.stage=="register":
            print(registration,run)
            return
        if args.stage=="run" and not done.exists():
            parent.runtime()
            if not (OUT/"smoke.json").is_file():
                smoke(plan,expected,run)
                gc.collect()
                torch.cuda.empty_cache()
            if not (OUT/"latency.json").is_file():
                benchmark(rows,expected,plan,run)
            record(done,result(plan,rows,run),immutable=True)
        require(choice.read(done)==result(plan,rows,run), "Completion differs from archived device/timing result")
        print(done,choice.read(done)["bf16_over_native"])


if __name__=="__main__":
    main()
