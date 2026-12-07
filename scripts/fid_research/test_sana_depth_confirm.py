"""CPU regression tests of independent SANA four-band FID confirmation."""
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import sana_depth_confirm as f


def physical(_,point):
    return sha256(repr(tuple(float(v) for v in point)).encode()).hexdigest()


def selected():
    points = dict(anchor=[0.]*5, u125=[.125]*4+[0.], group125=[0.,.125,-.125,0.,0.])
    return dict(points=points,physical={k:physical(None,v) for k,v in points.items()},
                fids=dict(anchor=10.,u125=9.,group125=8.),winners=dict(anchor='anchor',uniform='u125',grouped='group125',global_='group125'))


def inputs():
    s=selected()
    s['winners']['global']=s['winners'].pop('global_')
    return s


class ConfirmTests(TestCase):
    def test_aliases_preserve_label_and_frozen_global(self):
        s=inputs()
        with patch.object(f.weights,'physical_hash',side_effect=physical):
            a=f.roles_from_selection(s,None,physical(None,f.BASE))
            self.assertEqual(a['physical_arms'],['baseline','uniform','grouped'])
            self.assertEqual(a['roles']['anchor'],'baseline')
            self.assertEqual(a['roles']['selected'],'grouped')
            s['points']['u125']=s['points']['group125']
            s['physical']['u125']=s['physical']['group125']
            b=f.roles_from_selection(s,None,physical(None,f.BASE))
            self.assertEqual(b['physical_arms'],['baseline','uniform'])
            self.assertEqual(b['roles']['selected'],'uniform')
            self.assertEqual(b['logical_winners']['selected'],'group125')

    def test_different_weight_and_changed_v_fail(self):
        with patch.object(f.weights,'physical_hash',side_effect=physical):
            for invalid in ('physical','v','missing_point'):
                s=inputs()
                if invalid=='physical':
                    s['physical']['u125']='wrong weights'
                elif invalid=='v':
                    s['points']['group125'][4]=.25
                    s['physical']['group125']=physical(None,s['points']['group125'])
                else:
                    s['winners']['global']='unregistered'
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    f.roles_from_selection(s,None,physical(None,f.BASE))

    def test_gate_requires_novel_frozen_winner_improving_both_controls(self):
        alias={r:r for r in f.ORDER}|{'selected':'grouped'}
        physicals=dict(alias)
        # Unselected uniform has the best FID400 and is never substituted for the FID160 winner.
        scores={k:{'fid':v} for k,v in dict(baseline=10.,anchor=9.,uniform=5.,grouped=8.).items()}
        times={k:1. for k in f.ORDER}
        times['grouped']=1.05
        self.assertTrue(f.advance(alias,physicals,scores,times))
        for old in ('baseline','anchor'):
            self.assertFalse(f.advance(alias,dict(physicals,selected=physicals[old]),scores,times))
        self.assertFalse(f.advance(alias,physicals,dict(scores,grouped={'fid':9.}),times))
        self.assertFalse(f.advance(alias,physicals,scores,dict(times,grouped=1.05001)))
        with self.assertRaises(ValueError):
            f.advance(alias,physicals,scores,dict(times,grouped=float('nan')))

    def test_each_positive_and_aliased_pair_matches_independent_paired_fid(self):
        rng=np.random.default_rng(52)
        reference=rng.normal(size=(40,5))
        labels=np.array(list(range(10))*4)
        role={'baseline':'b','anchor':'b','uniform':'u','grouped':'g','selected':'g'}
        banks={'b':reference+1.2,'u':rng.normal(size=reference.shape),'g':reference-.2}
        measured=f.differences(banks,reference,labels,role)
        for left,right in f.CONTRASTS:
            expected=f.parent.paired_estimates(banks[role[left]],banks[role[right]],reference,labels)
            actual=measured['contrasts'][left+'_minus_'+right]
            f.verify_numbers(expected['full']['delta'],actual['full']['delta'])
            f.verify_numbers([x['delta'] for x in expected['leave_group_out']],actual['leave_group_out'])
            f.verify_numbers(expected['intervals'],actual['intervals'])
        identical=measured['contrasts']['anchor_minus_baseline']
        self.assertEqual(identical['intervals']['fid']['approximate_t95'],[0.,0.])
        with self.assertRaises(ValueError):
            f.differences(banks,reference,labels*0,role)

    def test_mocked_measurement_then_cpu_replay_catches_changed_frozen_selection(self):
        s=inputs()
        rows=[dict(id=str(i),filename=str(i),seed=i,prompt='prompt '+str(i),category=str(i%10)) for i in range(20)]
        labels=np.arange(20)%10
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            out=root/'results'
            cache=root/'artifacts/embeddings/sana'
            cache.mkdir(parents=True)
            for row in rows:
                (cache/(f.parent.encoder_cache_key(row)+'.pt')).write_bytes(row['prompt'].encode())
            stack.enter_context(patch.object(f,'ROOT',root))
            stack.enter_context(patch.object(f,'OUT',out))
            stack.enter_context(patch.object(f.weights,'physical_hash',side_effect=physical))
            stack.enter_context(patch.object(f,'load_proposals',return_value={}))
            spec=dict(baseline_sha256=physical(None,f.BASE),design_sha256='design',ordered_rows_sha256=f.objhash(rows),
                      manifest_sha256='manifest',references_sha256='refs',scorer={},groups_sha256=f.objhash(labels.tolist()))
            stack.enter_context(patch.object(f,'register',return_value=(rows,labels,spec)))
            for name,body in [('confirmation_protocol',spec),('line_selection',s),('fit_selection',{}),('search_implementation',{})]:
                f.record(out/(name+'.json'),body)
            api=SimpleNamespace(__file__=__file__,load_line=lambda:s)
            stack.enter_context(patch.dict(sys.modules,{'sana_depth_search':api}))
            stack.enter_context(patch.object(f.parent,'exclusive'))
            stack.enter_context(patch.object(f.parent,'encode_manifest',return_value=cache))
            stack.enter_context(patch.object(f.torch.cuda,'get_device_capability',return_value=(12,0)))
            stack.enter_context(patch.object(f.torch.cuda,'get_device_name',return_value='NVIDIA GeForce RTX 5090'))
            def deploy(proposals,points,stable):
                self.assertIs(stable,False)
                return SimpleNamespace(stable=False,physical={k:physical({},v) for k,v in points.items()},enabled=nullcontext)
            device=stack.enter_context(patch.object(f.weights,'DepthDeployment',side_effect=deploy))
            def measure(folder,rows,arms,run,scorer,deployment):
                ref=np.arange(len(rows)*3,dtype=float).reshape(-1,3)/100
                banks={a:ref+(3-i) for i,a in enumerate(arms)}
                scores={a:f.fid_terms(x,ref) for a,x in banks.items()}
                return dict(banks,reference=ref),dict(n=len(rows),scores=scores,run=run)
            def timing(folder,deployment,rows,arms,run):
                seconds={a:1. for a in arms}
                f.record(folder/'latency.json',dict(run=run,median_seconds=seconds),immutable=True)
                return seconds
            stack.enter_context(patch.object(f,'measure',side_effect=measure))
            stack.enter_context(patch.object(f,'benchmark',side_effect=timing))
            f.execute('run')
            self.assertTrue(f.read(out/'completion.json')['advance'])
            self.assertEqual(f.read(out/'confirmation.json')['selected'],'group125')
            f.execute('verify')
            self.assertEqual(device.call_count,1)
            f.record(out/'line_selection.json',dict(s,winners=dict(s['winners'],uniform='anchor')))
            with self.assertRaisesRegex(ValueError,'completed receipt'):
                f.execute('verify')


if __name__=='__main__':
    main()
