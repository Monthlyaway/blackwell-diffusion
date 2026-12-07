"""Choose a two-phase native PixArt K gain using the realized 100-image matched FID."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_file
import torch

from confirm_pixart_terminal import policy
from audit_next_round_data import lexical
import pixart_gain_finite_difference as fd
from pixart_physical_line_search import embedding_receipt
from pixart_two_seed_fid import commit_image
from pixart_gain_fid_context import array_sha, checked_feature
from pixart_last_step_paired2000 import objhash
from pixart_poll_winner import store_result
from pixart_terminal_gradient import digest, record
from search_fid_features import cache_features, fid_terms

parent,grid=fd.parent,fd.grid
ROOT=parent.ROOT
OUT=parent.OUT.parent/"time_contrast_fid_v1"
DESIGN="3ab6d87bcf68108dac29d095cce81b75a36ac3970872559f608c7fb4a509ce21"
K0,V0=.75,.5031512379646301
STATIC,BASE="static",parent.BASE
POS,NEG="plus","minus"
VALUES={STATIC:0.,POS:.125,NEG:-.125,"plus_double":.25,"minus_double":-.25}
PERIODS=("first4","last16")
read=parent.read


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def proof(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path))


def phase_points(u):
    require(u in VALUES.values(),"Unregistered time contrast")
    return dict(first4=[K0+u,V0],last16=[K0-u/4,V0])


def weights():
    points={BASE:[0.,0.],parent.CENTER:[.5,.5],STATIC:[K0,V0]}
    maps={STATIC:dict.fromkeys(PERIODS,STATIC),BASE:dict.fromkeys(PERIODS,BASE)}
    for arm,u in VALUES.items():
        if u:
            maps[arm]={k:arm+"_"+k for k in PERIODS}
            points.update({maps[arm][k]:p for k,p in phase_points(u).items()})
    bank,aliases,physical=parent.packed_weights(points)
    require(all(a==b for a,b in aliases.items()) and len(set(physical.values()))==len(points),
            "Distinct scheduled physical K/V banks alias")
    return bank,maps,physical


def scheduled_identity(arm,maps,hashes):
    phases={k:hashes[a] for k,a in maps[arm].items()}
    sequence=[phases["first4"]]*4+[phases["last16"]]*16
    return phases,objhash(sequence)


class ScheduledDeployment:
    """The static controls run the original forward. Each candidate call installs on-device K twice."""
    def __init__(self,core,roles,static=STATIC):
        self.core,self.native,self.roles,self.static=core,core.native,roles,static
        self.role=None
        self.keys=[k for k in core.target if k.endswith("to_k")]
        self.values=[k for k in core.target if k.endswith("to_v")]
        require(self.keys and self.values and len(self.keys)==len(self.values) and
                len(core.target)==len(self.keys)+len(self.values),"Expected only calibrated K and V projections")
        self.same_v={label for pair in roles.values() for label in pair[:2] if label!=BASE}
        self.same_v.add(static)
        for label in self.same_v:
            require(all(torch.equal(core.weights[label][k],core.weights[static][k]) for k in self.values),
                    "Time contrast must keep every V matrix fixed")

    @torch.no_grad()
    def activate(self,role):
        self.role=None
        first,_,dynamic=self.roles[role]
        try:
            if dynamic:
                if self.core.current not in self.same_v:
                    self.core.current=None
                    for k in self.values:
                        self.core.target[k].copy_(self.core.weights[first][k])
            else:
                self.core.activate(first)
        except BaseException:
            self.core.current=None
            self.core.activate(self.static)
            raise
        self.role=role

    @torch.no_grad()
    def install_k(self,label):
        self.core.current=None
        for k in self.keys:
            self.core.target[k].copy_(self.core.weights[label][k])
        self.core.current=label

    def image(self,role,row):
        require(self.role==role,"Call activate before rendering the scheduled role")
        first,last,dynamic=self.roles[role]
        if not dynamic:
            return self.core.image(first,row)
        calls=0
        def before(_module,_args):
            nonlocal calls
            calls+=1
            if calls==5:
                self.install_k(last)
        try:
            self.install_k(first)
            with self.native.transformer.register_forward_pre_hook(before):
                image=grid.generate_one(self.native,"pixart",row,1024,20)
            require(calls==20,f"Expected 20 denoiser calls, observed {calls}")
            return image
        except BaseException:
            self.role=None
            self.core.current=None
            self.core.activate(self.static)
            raise


def runtime(bank,maps,selected=None):
    names=tuple(VALUES) if selected is None else ("candidate",)
    roles={a:(maps[a]["first4"],maps[a]["last16"],False) for a in (STATIC,BASE)}
    if selected is None:
        roles["equivalence"]=(STATIC,STATIC,True)
    for a in names:
        if a!=STATIC:
            p=maps[a if selected is None else selected]
            roles[a]=p["first4"],p["last16"],True
    used={n for first,last,_ in roles.values() for n in (first,last)}
    core=grid.Deployment({n:b for n,b in bank.items() if n in used},mixed=False)
    return ScheduledDeployment(core,roles)


def confirmation_manifest():
    path=OUT/"fresh400.json"
    lock=OUT/"confirm_protocol.json"
    if not (path.is_file() and lock.is_file()):
        raise FileNotFoundError("Freeze the independent 400-prompt manifest and registration before fitting")
    locked=read(lock)
    rows=read(path)
    counts=Counter(r["category"] for r in rows)
    require(locked["manifest_sha256"]==digest(path) and len(rows)==len({r["id"] for r in rows})==400 and
            len({lexical(r["prompt"]) for r in rows})==400 and len(counts)==10 and set(counts.values())=={40},
            "Changed fresh category-balanced confirmation manifest")
    return proof(path),proof(lock)


def register():
    plan=read(OUT/"design.json")
    require(digest(OUT/"design.json")==DESIGN and all(digest(ROOT/k)==v for k,v in plan["sources"].items()),
            "Time contrast design or registered inputs changed")
    manifest,cohort=confirmation_manifest()
    spec,panels=parent.load()
    rows=panels["search"]
    fresh=read(ROOT/manifest["path"])
    previous=sum(panels.values(),[])
    require(not {r["id"] for r in previous}.intersection(r["id"] for r in fresh) and
            not {lexical(r["prompt"]) for r in previous}.intersection(lexical(r["prompt"]) for r in fresh),
            "Fresh manifest overlaps the original trajectory fit, search or confirmation")
    require(len(rows)==100 and spec["scorer"]==policy() and spec["settings"]==dict(resolution=1024,steps=20,guidance=4.5,
            batch=1,generation_matmul_tf32=False,generation_cudnn_tf32=True),"Changed PixArt schedule, panel or feature policy")
    parent_impl=read(parent.OUT/"implementation.json")
    cfg=read(parent.CONFIG)
    model_files=read(grid.OUT/"implementation.json")["model_files"]
    require(parent_impl["protocol"]==digest(parent.OUT/"protocol.json") and
            all(digest(ROOT/k)==h for k,h in parent_impl["sources"].items()) and parent_impl["native_config"]==digest(parent.CONFIG)
            and parent.state_fingerprint(parent.STATE)==parent_impl["state"] and
            all(digest(ROOT/"src/blackwell_quant"/k)==v for k,v in cfg["runtime_sha256"].items()) and
            all(digest(ROOT/"artifacts/models/pixart"/k)==v for k,v in model_files.items()),"Changed native deployment or model")
    bank,maps,physical=weights()
    emb=embedding_receipt(rows)
    banks,report,_,peer=fd.verified_peer("search",spec,rows,emb)
    old=read(peer)
    prior=read(parent.OUT.parent/"trajectory_gain_final5000_v1/selection.json")
    require(old["winners"]==parent.choose(old["points"],old["aliases"],old["scores"]) and
            old["winners"]["full"]==prior["winner"]=="full_0" and old["points"]["full_0"]==prior["gain"]==plan["prior"]["static_base"]==[K0,V0]
            and old["physical"]["full_0"]==prior["weights_sha256"]["full_0"]==physical[STATIC]
            and old["physical"][BASE]==prior["weights_sha256"][BASE]==physical[BASE],"Changed confirmed static checkpoint")
    slope=read(parent.OUT.parent/"trajectory_gain_slope_error_v1/result.json")["horizon_stats"]
    last,whole=(slope[str(k)]["versus_physical"]["summed"][0] for k in (16,20))
    require(np.allclose((last,whole,whole-last),[plan["prior"][k] for k in ("last16_k","full20_k","first4_k")],rtol=0,atol=1e-6),
            "Registered FID cotangent evidence changed")
    ref=peer.parent/"features/reference.npz"
    anchor=peer.parent/"features/full_0.npz"
    require(report["feature_sha256"]["full_0"]==digest(anchor) and report["feature_sha256"]["reference"]==digest(ref)
            and abs(fid_terms(banks["full_0"],banks["reference"])["fid"]-report["scores"]["full_0"]["fid"])<1e-7,
            "Static measured search FID changed")
    scripts=[Path(__file__).resolve(),Path(parent.__file__),Path(grid.__file__),Path(fd.__file__),
             Path(__file__).with_name("pixart_two_seed_fid.py"),Path(__file__).with_name("pixart_gain_fid_context.py"),
             Path(__file__).with_name("pixart_physical_line_search.py"),ROOT/"scripts/search_fid_features.py"]
    binding=dict(design=DESIGN,confirmation_manifest=manifest,confirmation_registration=cohort,search=proof(parent.OUT/"search.json"),
         search_selection=proof(peer),reference=proof(ref),static_features=proof(anchor),static_score=report["scores"]["full_0"],
         static_png=proof(peer.parent/"images/full_0"/(rows[0]["filename"]+".png")),physical=physical,phase_labels=maps,
         values=VALUES,embeddings=emb,settings=spec["settings"],scorer=spec["scorer"],base_model=model_files,
         row_keys=[dict(id=r["id"],filename=r["filename"],seed=r["seed"]) for r in rows],
         sources={str(p.relative_to(ROOT)):digest(p) for p in scripts})
    marker=OUT/"implementation.json"
    if marker.exists():
        require(read(marker)==binding,"Changed time-contrast implementation or input binding")
    else:
        require(not (OUT/"fit").exists(),"Unregistered training already exists")
        record(marker,binding,immutable=True)
    return spec,rows,banks["reference"],binding,bank,maps,physical


def neighbor_winner(scores):
    require(set(scores)=={STATIC,POS,NEG} and all(np.isfinite(v) for v in scores.values()),"Invalid neighbor FID100 scores")
    return min((STATIC,POS,NEG),key=scores.__getitem__)


def export_weights(root,mapping,banks,phase_hashes,replay):
    evidence={}
    for key in PERIODS:
        label=mapping[key]
        tensors=banks[label]
        expected=phase_hashes[label]
        path=root/"weights"/(expected+".safetensors")
        if not path.exists():
            if replay:
                raise FileNotFoundError(path)
            path.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                staging=Path(tmp)/"weights.safetensors"
                save_file({k:x.contiguous() for k,x in tensors.items()},str(staging))
                staging.replace(path)
        actual=load_file(str(path),device="cpu")
        require(actual.keys()==tensors.keys() and all(torch.equal(actual[k],x) and actual[k].dtype==x.dtype for k,x in tensors.items())
                and objhash({k:parent.sha_tensor(v) for k,v in actual.items()})==expected,"Exported packed checkpoint differs")
        evidence[key]=dict(**proof(path),physical=expected)
    return evidence


def selected_metadata(arm,maps,hashes):
    physical,points,sequence={},{},{}
    for role,a in (("candidate",arm),(STATIC,STATIC),(BASE,BASE)):
        physical[role],sequence[role]=scheduled_identity(a,maps,hashes)
        points[role]=dict.fromkeys(PERIODS,[0.,0.]) if a==BASE else phase_points(VALUES[a])
    return dict(physical=physical,points=points,schedule_sha256=sequence)


def deployment(selection):
    """Ordinary native deployment for confirmed roles. Packed copies for the candidate happen inside image()."""
    bank,maps,hashes=weights()
    arm=selection["winner"]
    meta=selected_metadata(arm,maps,hashes)
    require(selection["design"]==DESIGN and selection["u"]==VALUES[arm] and selection["advance"]==(arm!=STATIC)
            and all(selection[k]==v for k,v in meta.items()),"Selection and re-created phase maps disagree")
    archived=export_weights(OUT/"fit",maps[arm],bank,hashes,True)
    require(archived==selection["packed_exports"],"Changed selected weight export")
    return runtime(bank,maps,arm)


def bind_execution(path,identity,replay):
    if path.exists():
        require(read(path)==identity,f"Changed execution identity at {path}")
    else:
        if replay or (path.parent.exists() and any(path.parent.iterdir())):
            raise ValueError(f"Missing execution identity at {path}")
        record(path,identity,immutable=True)
    return digest(path)


class FitRuntime:
    def __init__(self,bank,maps,replay):
        self.bank,self.maps,self.replay=bank,maps,replay
        self.engine,self.control,self.evaluator=None,None,None
        self.started=False

    def start(self):
        if self.replay:
            raise ValueError("Missing artifact in completed training")
        if not self.started:
            parent.runtime()
            self.started=True

    def generator(self):
        self.start()
        if self.engine is None:
            self.engine=runtime(self.bank,self.maps)
            self.control=parent.FixedPixArtDown(self.engine.native.transformer)
            original=read(fd.OUT/"fit/completion.json")["native_validation"]
            require(all(self.control.validation[k]==v for k,v in original.items() if k not in ("native_vs_fp64","triton_vs_fp64")),
                    "Registered fixed-order NVFP4 layout differs from training")
        return self.engine,self.control.enabled()

    def inception(self):
        self.start()
        if self.evaluator is None:
            self.evaluator=grid.ImageEvaluator(device="cuda",batch_size=8)
        return self.evaluator


def verify_static(root,rows,bind,session,hw,signature):
    directory=root/"equivalence"
    engine,context=(None,nullcontext()) if directory.exists() else hw.generator()
    with context:
        png,receipt=commit_image(directory,rows[0],"equivalence",session,signature,engine)
    orig=ROOT/bind["static_png"]["path"]
    require(digest(orig)==bind["static_png"]["sha256"],"Parent equivalence PNG changed")
    with Image.open(orig) as p,Image.open(png) as q:
        require(p.mode==q.mode=="RGB" and p.size==q.size==(1024,1024) and np.array_equal(np.asarray(p),np.asarray(q)),
                "Zero contrast through both boundary writes differs from fixed-order full_0")
    return dict(id=rows[0]["id"],seed=rows[0]["seed"],original=proof(orig),repeated=proof(png),pixel_exact=True,
                receipt_sha256=receipt,schedule_sha256=signature)


def measure(root,arms,rows,real,bind,session,hw,maps,hashes,previous):
    marker=root/"scores.json"
    completed=marker.is_file() or hw.replay
    ex=root/"execution.json"
    phase={a:scheduled_identity(a,maps,hashes)[0] for a in arms}
    signatures={a:scheduled_identity(a,maps,hashes)[1] for a in arms}
    identity=dict(run=session,order=list(arms),physical=phase,schedule_sha256=signatures,
                  previous=previous,reference=bind["reference"],u={a:VALUES[a] for a in arms})
    run=bind_execution(ex,identity,completed)
    order=grid.orders(rows,arms,"time-contrast/"+root.name)
    source_paths={a:[] for a in arms}
    receipts={a:[] for a in arms}
    def sample_dir(r,a):
        return root/"observations"/a/r["filename"]
    missing=any(not sample_dir(r,a).exists() for a in arms for r in rows)
    engine,context=(None,nullcontext()) if completed or not missing else hw.generator()
    with context:
        for r in rows:
            for a in order[r["id"]]:
                png,h=commit_image(sample_dir(r,a),r,a,run,signatures[a],engine)
                source_paths[a].append(png)
                receipts[a].append(h)
    scores,sources={},{}
    for a in arms:
        dest=root/"features"/(a+".npz")
        meta=dict(run=run,arm=a,schedule_sha256=signatures[a],physical=phase[a],ordered_receipts_sha256=objhash(receipts[a]))
        if not dest.exists():
            if completed:
                raise FileNotFoundError(dest)
            evaluator=hw.inception()
            with grid.score_precision():
                cache_features(dest,evaluator,rows,source_paths[a],bind["scorer"],meta)
        archive=proof(dest)
        mat=checked_feature(dest,rows,archive["sha256"],dict(bind["scorer"],**meta,image_hashes=[digest(p) for p in source_paths[a]]))
        scores[a]=fid_terms(mat,real)
        sources[a]=dict(archive=archive,array_sha256=array_sha(mat),receipt_sha256=objhash(receipts[a]),
                        observations=str((root/"observations"/a).relative_to(ROOT)))
    result=dict(run=run,arms=arms,scores=scores,sources=sources,schedule_sha256=signatures,physical=phase,
                n=len(rows),new_images=len(rows)*len(arms),order_sha256=objhash(order))
    if hw.replay and not marker.is_file():
        raise FileNotFoundError(marker)
    store_result(marker,result)
    return read(marker)


def fit(*,replay=False):
    root=OUT/"fit"
    target=root/"selection.json"
    if not (OUT/"implementation.json").is_file() or (replay and not target.is_file()):
        raise FileNotFoundError(target if replay else OUT/"implementation.json")
    replay=replay or target.exists()
    spec,rows,real,bind,bank,maps,hashes=register()
    impl=digest(OUT/"implementation.json")
    identity=dict(implementation=impl,design=DESIGN,manifest=bind["search"],embeddings=bind["embeddings"],
                  row_hash=objhash(bind["row_keys"]),fixed_down=True,reference=bind["reference"],
                  confirm_manifest=bind["confirmation_manifest"],static=bind["static_features"],scorer=spec["scorer"])
    session=bind_execution(root/"execution.json",identity,replay)
    hw=FitRuntime(bank,maps,replay)
    eq=verify_static(root,rows,bind,session,hw,scheduled_identity(STATIC,maps,hashes)[1])
    pair=measure(root/"neighbors",[POS,NEG],rows,real,bind,session,hw,maps,hashes,None)
    scores={STATIC:bind["static_score"],**pair["scores"]}
    sources={STATIC:dict(archive=bind["static_features"],source=bind["search_selection"]),
             **pair["sources"]}
    first=neighbor_winner({a:v["fid"] for a,v in scores.items()})
    arms={a:scheduled_identity(a,maps,hashes)[0] for a in scores}
    winner=first
    phases=[proof(root/"neighbors/scores.json")]
    if first!=STATIC:
        far=first+"_double"
        trial=measure(root/"continuation",[far],rows,real,bind,session,hw,maps,hashes,phases[0])
        scores.update(trial["scores"])
        sources.update(trial["sources"])
        arms[far]=scheduled_identity(far,maps,hashes)[0]
        require(np.isfinite(scores[far]["fid"]),"Invalid continuation FID")
        if scores[far]["fid"]<scores[first]["fid"]:
            winner=far
        phases.append(proof(root/"continuation/scores.json"))
    else:
        require(not (root/"continuation").exists(),"Unexpected continuation for a retained static anchor")
    meta=selected_metadata(winner,maps,hashes)
    exports=export_weights(root,maps[winner],bank,hashes,replay)
    result=dict(status="selected",design=DESIGN,implementation=impl,run=session,confirmation_manifest=bind["confirmation_manifest"],
                search=bind["search"],real_reference=bind["reference"],n=len(rows),new_images=1+(len(scores)-1)*len(rows),
                equivalence_images=1,trial_images=(len(scores)-1)*len(rows),reused_static_images=len(rows),
                seed_rows=bind["row_keys"],equivalence=eq,scores=scores,sources=sources,trial_phase_hashes=arms,phases=phases,
                neighbor_winner=first,winner=winner,u=VALUES[winner],advance=winner!=STATIC,packed_exports=exports,**meta)
    store_result(target,result)
    return read(target)


def verify_fit():
    return fit(replay=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","fit","verify"))
    stage=parser.parse_args().stage
    torch.set_num_threads(2)
    with (OUT/".fit.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=="register":
            register()
            print("Registered",digest(OUT/"implementation.json"),flush=True)
        else:
            result=fit(replay=stage=="verify")
            print("FID100",result["u"],result["scores"][result["winner"]]["fid"],"new images",result["new_images"],flush=True)


if __name__=="__main__":
    main()
