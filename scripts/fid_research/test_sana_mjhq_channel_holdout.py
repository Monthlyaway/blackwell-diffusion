"""CPU checks of the data-dependent ordinary confirmation, FID reporting and latency gate."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import sana_mjhq_channel_holdout as run


class HoldoutTest(unittest.TestCase):
    def test_strict_quality_and_inclusive_latency(self):
        fids = dict(native_selected=8.,native_stock=9.,bf16_selected=3.,bf16_stock=5.)
        times = dict(native_selected=1.05,native_stock=1.,bf16_selected=3.,bf16_stock=2.)
        gate = run.decision(fids,times,1.05)
        self.assertTrue(gate['promoted'])
        self.assertEqual(gate['timing_ratio'],dict(native=1.05,bf16=1.5))
        self.assertEqual(gate['native_speedup']['stock'],2.)
        self.assertFalse(run.decision(dict(fids,native_stock=8.),times,1.05)['promoted'])
        self.assertFalse(run.decision(fids,dict(times,native_selected=1.05000001),1.05)['promoted'])
        self.assertTrue(run.decision(dict(fids,bf16_selected=10.),times,1.05)['promoted'])
        for bad in (0.,-1.,np.inf,np.nan):
            with self.assertRaises(ValueError):
                run.decision(fids,dict(times,bf16_stock=bad),1.05)

    def test_verified_selection_rejects_relabeling_and_keeps_stock_on_ties(self):
        with TemporaryDirectory() as td, ExitStack() as stack:
            root=Path(td)
            stack.enter_context(patch.object(run,'ROOT',root))
            stack.enter_context(patch.object(run,'OUT',root))
            optimizer=root/'optimizer_protocol.json'
            stock=root/'stock_fid.json'
            optimizer.write_text('{}')
            stock.write_text('{}')
            gradients=[[1.]*32]*120
            regen=run.opt.proposals(gradients)
            props=dict(**regen,per_prompt=gradients,protocol=run.digest(optimizer),stock=run.digest(stock))
            proposal_path=root/'proposals.json'
            proposal_path.write_text(json.dumps(props))
            scores={a:1. for a in reversed(regen['arms'])}
            self.assertGreater(len(scores),1)
            choice=dict(selected='stock',gains=[0.]*32,roles=regen['roles'],scores=scores,
                        feature_sha256=dict.fromkeys(scores,'same'),protocol_sha256=run.digest(optimizer),
                        proposals_sha256=run.digest(proposal_path),stock_sha256=run.digest(stock),count=120,
                        native_prefix_count=120,candidate_decodes=120*(len(scores)-1))
            plan=dict(train_n=120,optimizer_sha256=run.digest(optimizer))
            path=root/'selection.json'
            marker=root/'selection.verified.sha256'
            def seal():
                path.write_text(json.dumps(choice))
                marker.write_text(run.digest(path)+'  selection.json\n')
            seal()
            self.assertEqual(run.chosen(plan,verify=False),choice)
            marker.write_text('wrong hash\n')
            with self.assertRaisesRegex(ValueError,'verified image-FID120'):
                run.chosen(plan,verify=False)
            alt=next(a for a in scores if a!='stock')
            choice.update(selected=alt,gains=regen['arms'][alt])
            seal()
            with self.assertRaisesRegex(ValueError,'winner or gains'):
                run.chosen(plan,verify=False)
            choice['scores'][alt]=0.9
            seal()
            self.assertEqual(run.chosen(plan,verify=False)['selected'],alt)

    @contextmanager
    def fake_fitting(self,root,rows,spec,selected,gains):
        with ExitStack() as stack:
            stack.enter_context(patch.object(run,'ROOT',root))
            stack.enter_context(patch.object(run,'OUT',root))
            stack.enter_context(patch.object(run,'register',return_value=(rows,spec)))
            stack.enter_context(patch.object(run,'implementation',return_value='impl'))
            stack.enter_context(patch.object(run,'chosen',return_value=dict(selected=selected,gains=gains,
                                                                           scores={selected:1.})))
            for name in ('holdout_protocol.json','holdout_implementation.json','selection.json'):
                (root/name).write_text('{}')
            yield

    def test_stock_spends_zero_and_replay_rejects_contamination(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            with self.fake_fitting(root,[],dict(optimizer_sha256='fit'),'stock',[0.]*32), \
                    patch.object(run,'measured',side_effect=AssertionError('unexpected measurements')) as measure:
                run.run('confirm')
                run.run('verify')
                measure.assert_not_called()
                end=run.read(root/'holdout_completion.json')
                result=run.read(root/'holdout_result.json')
                self.assertEqual(end['status'],'stock_selected')
                self.assertFalse(end['promoted'])
                self.assertEqual((result['n'],result['new_quality_images'],result['warmups'],result['timed_calls']),(0,0,0,0))
                self.assertEqual((root/'holdout.verified.sha256').read_text().split()[0],run.digest(root/'holdout_completion.json'))
                (root/'confirm').mkdir()
                with self.assertRaisesRegex(ValueError,'Stock selection'):
                    run.run('verify')

    def test_open_branch_reconstructs_paired_statistics_and_preserves_frozen_evidence(self):
        with TemporaryDirectory() as td, ExitStack() as stack:
            root=Path(td)
            gains=[-.5,.5]*16
            rng=np.random.default_rng(83913)
            real=rng.normal(size=(20,3))
            banks={'reference':real,'native_stock':real+1.,'native_selected':real+.5,
                   'bf16_stock':real+0.25,'bf16_selected':real+0.125}
            rows=[{'id':str(i)} for i in range(20)]
            spec=dict(optimizer_sha256='fit',order_sha256='order',scorer={},latency_bound=1.05,
                      confirm=dict(ordered_rows_sha256='rows',references_sha256='refs',groups_sha256='groups'))
            clock=dict(native_stock=1.,native_selected=1.05,bf16_stock=2.,bf16_selected=2.25)
            stack.enter_context(self.fake_fitting(root,rows,spec,'raw_0.5',gains))
            stack.enter_context(patch.object(run.cap.midpoint,'prepare_device'))
            stack.enter_context(patch.object(run.head.panels,'embeddings',return_value='embeddings'))
            live=stack.enter_context(patch.object(run.deploy,'Deployment')).return_value
            stack.enter_context(patch.object(run.observed,'ObservedImages',return_value='traces'))
            stack.enter_context(patch.object(run.observed,'observations',return_value={'n':80}))
            stack.enter_context(patch.object(run.deploy,'expected_trace',return_value={'terminal':True}))
            stack.enter_context(patch.object(run.study,'groups',return_value=np.arange(20)%10))
            scores={a:{'fid':run.gaussian_fid(banks[a],real)} for a in run.ARMS}
            measured=stack.enter_context(patch.object(run.study,'measure',return_value=(
                banks,dict(n=20,order_sha256='order',scores=scores))))
            def benchmark(folder,deployment,panel,arms,origin):
                if deployment is not None:
                    (folder/'latency.json').write_text(json.dumps(clock))
                return run.read(folder/'latency.json')
            stack.enter_context(patch.object(run.study,'benchmark',side_effect=benchmark))
            run.run('confirm')
            run.run('verify')
            self.assertEqual(measured.call_args_list[0].args[-1],'traces')
            self.assertIsNone(measured.call_args_list[1].args[-1])
            live.restore.assert_called_once_with()
            live.timing.assert_called_once_with()
            result=run.read(root/'holdout_result.json')
            self.assertTrue(result['promoted'])
            self.assertEqual((result['n'],result['new_quality_images'],result['warmups'],result['timed_calls']),(20,80,12,40))
            self.assertEqual(run.read(root/'confirm/execution.json')['roles']['bf16_selected'],['bf16',gains])
            for k,value in [('native_selected_minus_stock',-.75*3),('bf16_selected_minus_stock',-(.25**2-.125**2)*3),
                            ('quantization_interaction',(-.75+.25**2-.125**2)*3)]:
                contrast=result['contrasts'][k]
                self.assertAlmostEqual(contrast['value'],value,places=8)
                self.assertEqual(len(contrast['deleted']),10)
                np.testing.assert_allclose(contrast['t95'],[value,value],atol=1e-8)
            (root/'holdout_report.md').write_text('edited')
            with self.assertRaisesRegex(ValueError,'Published report differs'):
                run.run('verify')


if __name__=='__main__':
    unittest.main()
