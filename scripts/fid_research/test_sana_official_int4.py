"""CPU regression checks for official SANA INT4 authentication, transport, and smoke gating."""
from copy import deepcopy
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import numpy as np

import sana_official_int4_fid as module


class OfficialINT4(unittest.TestCase):
    def test_packed_int4_cannot_be_confused_with_nvfp4(self):
        sig = module.audit.signature()
        for group,(n,k) in module.audit.fp4.PROJECTIONS.items():
            self.assertEqual(sig[group+'.qweight'],('I8',[n,k//2]))
            self.assertEqual(sig[group+'.wscales'],('BF16',[k//64,n]))
            self.assertNotIn(group+'.wcscales',sig)

    def test_disassembly_requires_executed_code_on_target(self):
        rows = 'code for sm_120a:\n EF_CUDA_SM120\n Function : kernel\n /*1200*/ IMMA.16832.S8.S8 R16,R4,R7,R16;\n /*1240*/ EXIT ;\n'
        self.assertEqual(module.audit.check_instructions(rows)['mma'],{'IMMA.16832.S8.S8':1})
        for bad in (rows.replace('IMMA','HMMA'),rows.replace('EXIT','BPT.TRAP'),rows.replace('sm_120a','sm_89')):
            with self.assertRaises(ValueError):
                module.audit.check_instructions(bad)

    def test_wrong_projections_and_fp4_backend_fail(self):
        names = ['gemm_w4a4_kernel<Default>']*100+['gemm_w4a4_kernel<EpilogueLiteLA>']*20
        trace = module.kernel_summary(names)
        self.assertEqual((trace['int4_gemm_launches'],trace['int4_litela_launches'],trace['fp4_gemm_launches']),(120,20,0))
        for bad in (names[1:],names+['gemm_w4a4_fp4_kernel<>'],names[:100]+[names[0]]*20):
            with self.assertRaises(ValueError):
                module.kernel_summary(bad)

    def test_absent_smoke_rejects_quality_and_retains_child_failure(self):
        row = dict(id='p',seed=123)
        with TemporaryDirectory() as temp, patch.object(module,'OUT',Path(temp)):
            def abort(*_,stdout,**kw):
                stdout.write(b'native assert\n')
                return Mock(returncode=-6)
            with patch.object(module.subprocess,'run',side_effect=abort):
                with self.assertRaises(RuntimeError):
                    module.smoke(row,'run')
            receipt = module.read(module.OUT/'smoke_failure.json')
            self.assertEqual(receipt['returncode'],-6)
            self.assertEqual(receipt['log_sha256'],module.digest(module.OUT/'smoke.log'))
            with patch.object(module,'prepare',return_value=([row],{})), patch.object(module,'donor_banks') as donor:
                module.freeze(module.OUT/'protocol.json',{})
                with self.assertRaises(FileNotFoundError):
                    module.execute('run')
                donor.assert_not_called()
            self.assertFalse((module.OUT/'ordinary').exists())

    def test_report_keeps_three_comparisons_and_identifies_historical_clock(self):
        rng = np.random.default_rng(52)
        real = rng.normal(size=(40,8))
        banks = {a:real+.3*rng.normal(size=real.shape) for a in module.ARMS}
        result = module.stock.scope.statistics(banks,real,np.arange(len(real))%10)
        result.update(interleaved_arms=module.TIMED,historical_arm=module.HALF,ordinary={'scores':result['scores']})
        module.report_match(result,deepcopy(result))
        self.assertEqual(set(result['contrasts']),{'public_nvfp4_minus_official_int4','exact_half_minus_official_int4','exact_half_minus_public_nvfp4'})
        for key in ('interleaved_arms','historical_arm','contrasts','scores','deleted_fids'):
            corrupted = deepcopy(result)
            if key=='interleaved_arms':
                corrupted[key].append(module.HALF)
            elif key=='historical_arm':
                corrupted[key]=module.INT4
            elif key=='contrasts':
                pair=next(iter(corrupted[key].values()))
                pair['candidate'],pair['control']=pair['control'],pair['candidate']
            elif key=='scores':
                corrupted[key][module.INT4]['fid']+=1
            else:
                corrupted[key][module.INT4][0]+=1
            with self.assertRaises(ValueError):
                module.report_match(result,corrupted)

    def test_completion_then_replay_and_reference_mismatch_on_fixture(self):
        rng = np.random.default_rng(71)
        real = rng.normal(size=(400,8))
        values = {a:real+rng.normal(size=real.shape)*.1 for a in module.ARMS}
        labels = np.arange(400)%10
        summary = module.stock.scope.statistics(values,real,labels)
        rows = [dict(id=str(i),seed=i) for i in range(400)]
        plan = dict(binding={},physical=dict.fromkeys(module.ARMS,'weights'),scorer={},
                    donor_historical_latency_sha256={module.HALF:'historical'})
        with TemporaryDirectory() as temp, ExitStack() as scope:
            root = Path(temp)
            for name, path in [('ROOT',root),('OUT',root/'fresh'),('EXACT',root/'exact')]:
                scope.enter_context(patch.object(module,name,path))
            scope.enter_context(patch.object(module.stock,'OUT',root/'public'))
            module.freeze(module.OUT/'protocol.json',plan)
            for label, donor, arm in [(module.HALF,module.EXACT,'half'),(module.stock.PUBLIC,module.stock.OUT,module.stock.PUBLIC)]:
                module.freeze(donor/'confirmation.json',dict(scores={arm:summary['scores'][label]},
                                                              deleted_fids={arm:summary['deleted_fids'][label]}))
            for name, val in [('prepare', (rows,plan)), ('smoke_digest','success'), ('donor_banks',
                    ({a:values[a] for a in module.ARMS[1:]},real,.55)),('Deployment',Mock(pipes={}))]:
                scope.enter_context(patch.object(module,name,return_value=val))
            scope.enter_context(patch.object(module.stock.joint.shared,'device_binding'))
            scope.enter_context(patch.object(module.stock,'load_public'))
            scope.enter_context(patch.object(module.torch.cuda,'empty_cache'))
            scope.enter_context(patch.object(module.study,'groups',return_value=labels))
            measured = {module.INT4:values[module.INT4],'reference':real}
            measure = scope.enter_context(patch.object(module.study,'measure',return_value=(measured,dict(scores={module.INT4:summary['scores'][module.INT4]}))))

            def clock(*args):
                module.freeze(module.OUT/'latency.json',dict(median_seconds={a:.4 for a in module.TIMED}))
                return {a:.4 for a in module.TIMED}

            scope.enter_context(patch.object(module.study,'benchmark',side_effect=clock))
            module.execute('run')
            module.execute('verify')
            report = module.read(module.OUT/'confirmation.json')
            self.assertEqual((report['new_images'],report['reused_images'],report['n']),(400,800,400))
            self.assertEqual(report['median_seconds'][module.HALF],.55)
            self.assertTrue((module.OUT/'verified.sha256').is_file())
            self.assertIsNone(measure.call_args.args[-1])
            measured['reference'] = real+.01
            with self.assertRaisesRegex(ValueError,'reference feature'):
                module.execute('verify')


if __name__=='__main__':
    unittest.main()
