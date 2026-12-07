"""Read independent outcomes for the two frozen class-balanced vs ordinary NVFP4 gain selectors."""
import argparse
import fcntl
from pathlib import Path

import category_gain_transfer_fit as fit
from atomic_metadata import atomic_write_text
from pixart_poll_winner import store_result
from search_flux_gains import save

NAMES={"sana":"SANA-1.6B","flux":"FLUX.1-schnell"}


def verify_policy_results(frozen,report,n):
    policies=frozen["gains"]
    if set(report["policies"])!=set(policies):
        raise ValueError("Outcome reader omitted a frozen selection")
    for p,g in policies.items():
        result=report["policies"][p]
        if result["gains"]!=g:
            raise ValueError("Outcome gain differs from the frozen selection")
        if n==2000 and not frozen["selected_verification_roles"][p] and result["status"]!="absent":
            raise ValueError("Unregistered gain presented as an original FID2000 arm")
    if policies["ordinary"]==policies["balanced"]:
        a,b=report["policies"]["ordinary"],report["policies"]["balanced"]
        keys=("status","fid","median_seconds","feature_sha256","reference_sha256","timing_sha256")
        if any(a.get(k)!=b.get(k) for k in keys):
            raise ValueError("Identical selected gains have inconsistent independent measurements")


def summarize(selection,reports):
    lines=["# 十类等权 FID 对实际 NVFP4 增益的选择","",
           "对每个模型的五个原生增益配置，使用同一批 128 个 prompt 的实际生成特征，与独立的 2,500 个真实特征计算 FID。"
           "普通目标给每个生成样本相同权重，加权目标给每类生成图像 10% 的总权重。增益顺序为注意力、前馈。",
           "",f"两种目标在两个模型上的选择于 {selection['frozen_utc']} 同时冻结。冻结时已有普通部署 FID256，两个模型的 FID2000 结果均未产生。",
           "", "| 模型 | 训练目标 | 选中增益 | 训练 FID（128/2,500）| 回顾性 FID256 | 同次计时（秒/图）| 普通 FID2000 |",
           "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for m,name in NAMES.items():
        frozen=selection["models"][m]
        for p,label in (("ordinary","普通"),("balanced","类别等权")):
            g=frozen["gains"][p]
            s=next(s[p] for s in frozen["scores"] if s["gains"]==g)
            old=reports[m]["256"]["policies"][p]
            future=reports[m]["2000"]["policies"][p]
            small=f"{old['fid']:.4f}" if old["status"]=="measured" else "缺少实测"
            sec=f"{old['median_seconds']:.4f}" if old["status"]=="measured" else "—"
            if future["status"]=="measured":
                final=f"{future['fid']:.4f}（{future['median_seconds']:.4f} 秒/图）"
            elif future["status"]=="absent":
                final="现有预注册面板未包含"
            else:
                final="已登记，待实测"
            lines.append(f"| {name} | {label} | {g} | {s:.4f} | {small} | {sec} | {final} |")
    lines.append("")
    for m,name in NAMES.items():
        sub=reports[m]["256"]
        if "unit_control" in sub and sub["policies"]["balanced"]["status"]=="measured":
            q=sub["unit_control"]
            delta=sub["policies"]["balanced"]["fid"]-q["fid"]
            lines.extend([f"{name} 同一 FID256 面板的单位增益为 {q['fid']:.4f}，类别等权选中配置相对单位增益的 ΔFID 为 {delta:+.4f}。",""])
    for m,name in NAMES.items():
        frozen=selection["models"][m]
        if frozen["gains"]["ordinary"]==frozen["gains"]["balanced"]:
            roles=frozen["selected_verification_roles"]["balanced"]
            scope=("现有 FID2000 面板中对应 "+", ".join(f"`{r}`" for r in roles)+"。") if roles else "现有 FID2000 协议没有登记该物理配置。"
            lines.extend([f"{name} 的两种目标选中同一份权重，表中 FID256 与延迟沿用同一次实测。{scope}",""])
    lines+=["这次选参新增图像为零。五组原始分数及权重和特征来源见选择回执。","",
            "[选择回执](selection.json) · [评测来源](report.json) · [训练代码](../../../scripts/fid_research/category_gain_transfer_fit.py) · "
            "[核验代码](../../../scripts/fid_research/category_gain_outcomes.py)",""]
    atomic_write_text(fit.OUT/"README.md","\n".join(lines))


def run(finalize=False):
    import category_gain_outcomes as outcome
    path=fit.OUT/"selection.json"
    if not path.is_file():
        raise FileNotFoundError("Freeze both gain choices before inspecting an outcome")
    selected=fit.selection()
    per_model={}
    complete=True
    sources=[]
    for m,v in selected["models"].items():
        roles,proof=outcome.registered_arms(m)
        for p,g in v["gains"].items():
            if (g in roles.values())!=bool(v["selected_verification_roles"][p]):
                raise ValueError("Physical gain coverage differs from its frozen FID2000 registration")
        sources.extend(proof)
        reports={}
        for n in (256,2000):
            result=outcome.inspect(m,n,v["gains"],roles)
            verify_policy_results(v,result,n)
            if n==256 and result["status"]=="measured":
                unit=outcome.inspect(m,n,{p:list(fit.prior.BASE) for p in v["gains"]},roles)["policies"]["ordinary"]
                if unit["status"]=="measured":
                    if unit["reference_sha256"]!=result["policies"]["balanced"]["reference_sha256"]:
                        raise ValueError("Unit gain comparison uses a different ordinary reference")
                    result["unit_control"]=unit
            reports[str(n)]=result
            if n==2000:
                for p,q in result["policies"].items():
                    if v["selected_verification_roles"][p] and q["status"]!="measured":
                        complete=False
        per_model[m]=reports
    provenance=dict(selection_sha256=fit.digest(path),sources=fit.bindings([*sources,Path(__file__).resolve(),
                    Path(outcome.__file__).resolve()]),n_new_images=0)
    save(fit.OUT/"report.json",dict(**provenance,panels=per_model,all_registered_2000_measured=complete))
    summarize(selected,per_model)
    if finalize:
        if not complete:
            raise FileNotFoundError("Awaiting the registered FID2000 features and measured native timing")
        store_result(fit.OUT/"verification2000.json",dict(**provenance,panels={m:q["2000"] for m,q in per_model.items()}))
    for m,q in per_model.items():
        print(NAMES[m],{n:r["status"] for n,r in q.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("report","verify2000"))
    stage=parser.parse_args().stage
    with (fit.OUT/".report.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(stage=="verify2000")
