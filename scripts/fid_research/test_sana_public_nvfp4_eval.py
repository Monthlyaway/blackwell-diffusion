"""CPU checks for the external checkpoint gate and matched comparator."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock,patch

import numpy as np

import sana_public_nvfp4_eval as study


class PublicBaselineTests(TestCase):
    def test_kernel_gate_checks_full_native_path(self):
        qkv='gemm_w4a4_fp4_kernel<EpilogueLiteLA>'
        plain='gemm_w4a4_fp4_kernel<EpilogueDefault>'
        events=[qkv]*20+[plain]*100+['linearattn_vk_mul_q','quantize_w4a4_act_fuse_lora']
        self.assertEqual(study.kernel_summary(events)['fp4_gemm_launches'],120)
        for bad in ([plain]*120,events[1:],events+['gemm_w4a4_kernel<integer>']):
            with self.assertRaises(ValueError):
                study.kernel_summary(bad)

    def test_smoke_crash_writes_diagnostic_and_blocks_generation(self):
        row=dict(id='a',seed=7)
        with TemporaryDirectory() as root,patch.object(study,'OUT',Path(root)),patch.object(study.subprocess,'run') as run:
            def abort(*args,stdout,**kwargs):
                stdout.write(b'native failure in test\n')
                return Mock(returncode=-6)
            run.side_effect=abort
            with self.assertRaises(RuntimeError):
                study.smoke(row,'run')
            receipt=study.read(study.OUT/'smoke_failure.json')
            self.assertEqual(receipt['returncode'],-6)
            self.assertIn('native failure in test',receipt['tail'])
            with self.assertRaises(FileNotFoundError):
                study.checked_smoke(row,'run')
            self.assertFalse((study.OUT/'completion.json').exists())

    def test_release_identity_checks_every_file_and_rejects_another_archive(self):
        expected={'a':(10,'valid')}
        with TemporaryDirectory() as root,patch.object(study,'OUT',Path(root)),patch.object(study.release,'FILES',expected),patch.object(study.release,'verify') as verify:
            evidence=dict(repo=study.release.REPO,revision=study.release.REV,files={'a':dict(bytes=10,sha256='valid')},
                scope=dict(blocks=20,rank=32,microscale_group_size=16,packed_groups=140,pag_disabled_active_groups=120,
                           pag_only_groups=20,cross_attention_kv='BF16',outer_loaded='BF16'),
                comparison={'effective_ff_width':{'local':5632,'public_native':5632}},source_sha256={})
            path=study.OUT/'weights.json'
            study.record(path,evidence)
            self.assertEqual(len(study.release_identity()),64)
            verify.assert_called_once_with(study.release.MODELDIR/'a')
            evidence['files']['a']['sha256']='different'
            study.record(path,evidence)
            with self.assertRaises(ValueError):
                study.release_identity()
            evidence['revision']='different'
            study.record(path,evidence)
            with self.assertRaises(ValueError):
                study.release_identity()

    def test_no_score_publication_before_evidence_and_paired_direction(self):
        rng=np.random.default_rng(17)
        real=rng.normal(size=(40,5))
        samples={a:real*(1+i*.05)+i*.1 for i,a in enumerate(study.ARMS)}
        report=study.scope.statistics(samples,real,np.arange(40)%10)
        report['median_seconds']={a:1+.1*i for i,a in enumerate(study.ARMS)}
        table=study.comparison_rows(report)
        self.assertEqual([r['arm'] for r in table],study.ARMS)
        self.assertIsNone(table[0]['delta_vs_public'])
        for row in table[1:]:
            self.assertAlmostEqual(row['delta_vs_public'],row['fid']-table[0]['fid'])
            self.assertLessEqual(row['interval_low'],row['delta_vs_public'])
            self.assertGreaterEqual(row['interval_high'],row['delta_vs_public'])
        with self.assertRaises(KeyError):
            study.comparison_rows({})
        with TemporaryDirectory() as root,patch.object(study,'OUT',Path(root)):
            study.figures(report)
            self.assertGreater((study.OUT/'fid_latency.png').stat().st_size,1000)
            self.assertEqual(len((study.OUT/'fid_latency.csv').read_text().splitlines()),6)


if __name__=='__main__':
    main()
