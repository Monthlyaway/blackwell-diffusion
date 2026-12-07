"""Publish a single jointly timed SANA BF16, mixed, native baseline and FID-winner panel."""
from contextlib import ExitStack
from unittest.mock import patch

from plot_sana_masked_kv import frozen
import sana_scope400 as scope

PANEL="sana_scope400"
TITLE="SANA · BF16, text K/V protection and FID-selected rank32 weights on 400 prompts"
DISPLAY={scope.BF16:("BF16","bf16"),scope.MIXED:("SVD32, BF16 text K/V","other"),
         scope.BASE:("SVD32","svd"),scope.MASKED:("FID-selected K/V","gain"),scope.CENTERED:("FID-selected centered K","stable")}


def collect(plot,points,intervals,pending):
    root=scope.OUT
    done=root/"completion.json"
    if not done.is_file():
        pending.append(dict(model="sana",study=root.name,missing=[plot.rel(done)]))
        return
    with ExitStack() as stack:
        for m in (scope,scope.study,scope.centered):
            stack.enter_context(patch.object(m,"record",frozen))
        report=scope.run("verify")
    rows=plot.read(scope.PARENT/"confirm400.json")
    selection=root/"selection.json"
    choice=plot.read(selection)
    score=root/"confirmation.json"
    timed=root/"latency.json"
    clock=plot.read(timed)
    manifest=plot.digest(scope.PARENT/"confirm400.json")
    ids=[r["id"] for r in rows]
    for a in choice["arms"]:
        cov=report["coverage"][a]
        roles=[k for k,v in choice["roles"].items() if a==v]
        label,style=DISPLAY[a]
        source=report["sources"][a]
        arm=plot.Arm(plot.ROOT/source["feature"],source["sha256"],report["scores"][a]["fid"],
            dict(median_seconds=clock["median_seconds"][a],samples=clock["samples"][a]),
            dict(gains=choice["gains"].get(a),physical=choice["physical"][a],native_projections=cov["native"],
                 total_projections=cov["total"],trajectory="ordinary"),roles,a,label,style)
        point=plot.development_row("sana",PANEL,arm,len(rows),ids,manifest,20,score,timed,selection)
        points.append(dict(point,feature_path=source["feature"],feature_sha256=source["sha256"],
                           native_projection_count=cov["native"],total_projection_count=cov["total"],
                           speedup_vs_bf16=report["speedup_vs_bf16"][a]))
    for key,c in report["contrasts"].items():
        intervals.append(dict(model="sana",protocol=PANEL,candidate=c["candidate"],baseline=c["control"],contrast=key,
                              primary=c["candidate"]==choice["roles"][scope.CENTERED] and c["control"]==scope.MIXED,
                              difference=c["delta"],approximate_t95=c["approximate_t95"],groups=10,
                              group_hash=report["group_assignments_sha256"],source=plot.rel(score),source_sha256=plot.digest(score)))
