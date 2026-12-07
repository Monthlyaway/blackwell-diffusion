"""CPU checks of equally supported local/FID choices and matched-image reuse."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch

import numpy as np

import sana_local_vs_fid_confirm as study


def local_fixture():
    plan = dict(parent_implementation_sha256='parent',candidates=[list(p) for p in study.parent.PROBES])
    data = dict(parent_implementation_sha256='parent',n=250,generated_images=0,
                layers={n:{'0.0':1.,'0.5':.75,'1.0':1.} for n in study.NAMES},
                local_scores={study.parent.label(p):(.75 if p==study.parent.HALF else 1.) for p in study.parent.PROBES},
                winner=study.parent.label(study.parent.HALF),gains=[.5,.5])
    return plan,data


class ObjectiveTests(TestCase):
    def test_recompute_local_loss_per_layer_and_reject_changed_winner(self):
        plan,data = local_fixture()
        self.assertEqual(study.checked_local(plan,data),study.parent.HALF)
        for changed in [dict(data,gains=list(study.parent.FULL)),dict(data,generated_images=128),
                        dict(data,local_scores=dict(data['local_scores'],k2_v2=.7))]:
            with self.assertRaises(ValueError):
                study.checked_local(plan,changed)

    def test_distinguish_search_winners_and_count_baseline_ties(self):
        p=study.parent
        ids={p.label(v):'w'+p.label(v) for v in p.GRID}
        scores={h:{'fid':100.} for h in ids.values()}
        scores[ids[p.label(p.VALUE)]]['fid']=81.
        scores[ids[p.label((.25,.75))]]['fid']=80.
        out=study.assignments(p.HALF,{'gains':[.25,.75]},{'physical_sha256':ids},scores)
        self.assertEqual(out,dict(baseline='k0_v0',local='k2_v2',five_fid='k0_v4',adaptive='k1_v3'))
        for v in scores.values():
            v['fid']=100.
        self.assertEqual(study.assignments(p.HALF,{'gains':[0.,0.]},{'physical_sha256':ids},scores)['five_fid'],'k0_v0')

    def test_freeze_refuses_to_publish_first_assignment_after_fid400(self):
        with TemporaryDirectory() as tmp, patch.object(study,'PARENT',Path(tmp)),patch.object(study,'OUT',Path(tmp)/'comparison'):
            study.record(Path(tmp)/'confirmation.json',{})
            with self.assertRaisesRegex(ValueError,'before FID400'):
                study.freeze([],{},study.parent.HALF)

    def test_confirmation_reuses_identity_and_times_each_unique_arm_once(self):
        for coincident in (True,False):
            with self.subTest(coincident=coincident), TemporaryDirectory() as tmp, ExitStack() as s:
                parent=Path(tmp)/'parent'
                out=Path(tmp)/'self'
                s.enter_context(patch.object(study,'PARENT',parent))
                s.enter_context(patch.object(study,'OUT',out))
                s.enter_context(patch.object(study.parent,'ROOT',Path(tmp)))
                rows=[dict(id=str(i),category=str(i%10)) for i in range(100)]
                rng=np.random.default_rng(84)
                real=rng.normal(size=(100,3))
                labels=dict(baseline='k0_v0',local='k2_v2',five_fid='k0_v4',adaptive='k1_v3')
                if coincident:
                    labels.update(local=labels['baseline'],five_fid=labels['adaptive'])
                ids={k:'sha'+v for k,v in labels.items()}
                native_ids={v:ids[k] for k,v in labels.items()}
                impl={'physical_sha256':native_ids}
                choice=dict(parent_selection_sha256='old',physical=ids,roles=labels,search_scores={})
                old=dict(complete=True,selection_sha256='old',roles=dict(selected=labels['adaptive'],baseline=labels['baseline']))
                study.record(parent/'confirmation.json',old)
                study.record(parent/'completion.json',dict(status='measured',n=100,selection_sha256='old',
                            confirmation_sha256=study.digest(parent/'confirmation.json')))
                for path in (parent/'fid_implementation.json',out/'selection.json',out/'implementation.json'):
                    study.record(path,{})
                def fake_measure(arms):
                    banks={'reference':real}
                    for arm in arms:
                        banks[arm]=real+(int(arm[1])+int(arm[4]))/10
                    score={a:study.parent.fid_terms(banks[a],real) for a in arms}
                    return banks,dict(scores=score,run='r',feature_sha256={a:a for a in arms})
                previous=[labels['baseline'],labels['adaptive']]
                ex=dict(selection_sha256='old',physical={a:native_ids[a] for a in previous},
                        gpu='gpu',embeddings_sha256='em',references_sha256='r')
                banks,report=fake_measure(previous)
                s.enter_context(patch.object(study.shared,'execution',return_value=(ex,banks,report)))
                s.enter_context(patch.object(study.shared,'matches'))
                s.enter_context(patch.object(study.shared,'device_binding',return_value={}))
                s.enter_context(patch.object(study.parent,'NativeSANA'))
                panel=s.enter_context(patch.object(study.parent,'panel',side_effect=lambda _f,_rows,arms,*_:fake_measure(arms)))
                def bench(path,dep,rows,timed,run):
                    study.record(path/'latency.json',{})
                    self.assertEqual(len(set(timed)),len(timed))
                    self.assertEqual(set(timed),set(labels.values()))
                    return {a:i+1. for i,a in enumerate(timed)}
                s.enter_context(patch.object(study.parent,'benchmark',side_effect=bench))
                study.confirm_fid(rows,None,impl,choice)
                result=study.read(out/'confirmation.json')
                self.assertEqual(panel.call_count,0 if coincident else 1)
                self.assertEqual(result['additional_confirmation_images'],0 if coincident else 200)
                self.assertEqual(set(result['contrasts']),{a+'_minus_'+b for a,b in study.PAIRS})
                for a,b in study.PAIRS:
                    self.assertAlmostEqual(result['contrasts'][a+'_minus_'+b]['full']['delta']['fid'],
                                           result['scores'][a]['fid']-result['scores'][b]['fid'],places=8)


if __name__=='__main__':
    main()
