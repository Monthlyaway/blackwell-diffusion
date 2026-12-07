import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import pixart_lattice_direct_fid as study


class DummyDeploy:
    def __init__(self, fail_at=None):
        self.calls = []
        self.fail_at = fail_at

    def activate(self, arm):
        self.current = arm

    def image(self, arm, row):
        assert arm==self.current
        self.calls.append(arm)
        if len(self.calls)==self.fail_at:
            raise ValueError('injected interruption')
        return Image.new('RGB',(1024,1024),(len(self.calls), ord(arm), 37))


def mock_layout(choices, weights):
    return dict(single_pipeline=True,
                engine=dict(total=280,snapped=252,fixed=28,gauge_manifest_sha256=weights['gauge_sha256'],
                            layout=dict(analytic_offsets_equal_empirical=True)),
                arms={a:dict(backend=b,candidate=w,up_sha256=weights['signatures'][b][w],
                             layer_sha256=weights['layer_sha256'][b][w]) for a,(b,w) in choices.items()})


class DirectFIDTest(unittest.TestCase):
    def test_pending_or_closed_smoke_before_accelerator_or_new_fid(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            with patch.object(study.smoke,'OUT',p), patch.object(study,'OUT',p/'study'), patch.object(study,'accelerator') as gpu:
                for stage in ('gate','search','confirm','verify'):
                    with self.assertRaisesRegex(RuntimeError,'pending'):
                        study.execute(stage)
                study.freeze(p/'protocol.json',{})
                study.freeze(p/'implementation.json',{})
                study.freeze(p/'completion.json',dict(status='measured',run=study.sha(p/'implementation.json'),
                    protocol_sha256=study.sha(p/'protocol.json'),new_fid_images=0,paired_image_count=8,
                    layers=280,snapped=252,fixed=28,advance=False))
                for stage in ('gate','search','confirm','verify'):
                    with self.assertRaisesRegex(RuntimeError,'closed'):
                        study.execute(stage)
                gpu.assert_not_called()
                self.assertFalse((p/'study').exists())

    def test_interrupted_pair_requires_whole_row_one_session(self):
        choices = {'a':['release','svd32'],'b':['hybrid','svd32']}
        weights = dict(signatures={k:{'svd32':k} for k in study.stats.BACKENDS},
                       gauge_sha256='g',layer_sha256={k:{'svd32':{'kv':k}} for k in study.stats.BACKENDS})
        row = dict(id='id1',filename='first',category='animals',seed=123)
        run = 'run'
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            def session(dep, pid):
                dep.validation = mock_layout(choices,weights)
                with patch.object(study.smoke,'identity',return_value=dict(boot='x',pid=pid,start_ticks=str(pid))):
                    return study.new_session(p,dep,run,choices,weights)
            bad = DummyDeploy(fail_at=2)
            t1 = session(bad,1)
            with self.assertRaisesRegex(ValueError,'interruption'):
                study.render_rows(p,[row],choices,run,weights,bad,t1)
            self.assertFalse((p/'rows/first.json').exists())
            good = DummyDeploy()
            t2 = session(good,2)
            proof = study.render_rows(p,[row],choices,run,weights,good,t2)
            receipt = study.read(p/'rows/first.json')
            self.assertEqual(proof['session_sha256'],[t2])
            self.assertEqual(receipt['session'],t2)
            self.assertEqual(good.calls,receipt['order'])
            self.assertEqual(proof,study.render_rows(p,[row],choices,run,weights))
            (p/'images/a/first.png').write_bytes(b'corruption')
            with self.assertRaisesRegex(ValueError,'corrupt'):
                study.render_rows(p,[row],choices,run,weights)
            good.calls.clear()
            self.assertEqual(proof,study.render_rows(p,[row],choices,run,weights,good,t2))
            self.assertEqual(good.calls,receipt['order'])
            (p/'sessions'/(t2+'.json')).write_text('{}')
            with self.assertRaisesRegex(ValueError,'content hash'):
                study.render_rows(p,[row],choices,run,weights)

    def test_choose_shared_historical_real_bank_and_historical_tie_order(self):
        shared = np.zeros((4,2),np.float32)
        other = np.full_like(shared,4)
        points = list(study.kv.POINTS)
        banks = {a:shared.copy()+offset for a,offset in zip(points,[5.,1.,1.,4.,3.],strict=True)}
        banks['reference'] = other
        sig = {a:a for a in points}
        ctx = dict(ref=shared,weights=dict(aliases=sig,signatures={b:sig for b in study.stats.BACKENDS}),
                   donor=dict(original_selection=dict(order_sha256='ord')), protocol=dict(search=dict(common_reference_feature_sha256='archived')))
        def staged(*args,**kwargs):
            report = dict(order_sha256='ord',scores={a:study.kv.fid_terms(banks[a],other) for a in points})
            return banks,report,None
        with tempfile.TemporaryDirectory() as td, patch.object(study,'OUT',Path(td)), patch.object(study,'stage_data',side_effect=staged):
            selection = study.search_winner(ctx,'gate','cache',True)
            self.assertEqual(selection['winner'], 'keys')
            self.assertEqual(selection['scores']['keys']['fid'],selection['scores']['values']['fid'])
            self.assertEqual(selection['new_extraction_scores']['keys_values']['fid'],0.)
            self.assertEqual(selection['selection_reference_feature_sha256'],'archived')
            self.assertEqual(study.search_winner(ctx,'gate','cache'),selection)

    def test_open_smoke_replays_sessions_tiles_pixels_and_clock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root/'smoke'
            rows = [dict(id=f'id{i}',filename=f'file{i}',seed=800+i) for i in range(16)]
            study.freeze(root/'artifacts/data/calibration.json',rows)
            spec = dict(timing_ids=[r['id'] for r in rows[:13]],calibration_confirm_ids=[r['id'] for r in rows[8:]],probes=['layer'])
            spec_sha = study.freeze(out/'protocol.json',spec)
            run = study.freeze(out/'implementation.json',{})
            pixels = Image.new('RGB',(1024,1024),'green')
            source = root/'fixture.png'
            pixels.save(source)
            pixel_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
            file_hash = study.sha(source)
            modes = study.smoke.MODES
            sessions = {}
            for name in ('a','b'):
                folder = out/'attempts'/name
                folder.mkdir(parents=True)
                images = []
                for i,r in enumerate(rows[8:]):
                    order = list(modes[i%3:]+modes[:i%3])
                    pngs = {}
                    for arm in order:
                        path = folder/(r['filename']+'-'+arm+'.png')
                        os.link(source,path)
                        pngs[arm] = dict(file=str(path.relative_to(root)),sha256=file_hash,rgb=pixel_hash)
                    images.append(dict(id=r['id'],seed=r['seed'],order=order if name=='a' else order[::-1],pngs=pngs))
                proof = dict(run=run,stage=name,attempt=name,process={'pid':name},images=images,
                             layout=dict(total=280,snapped=252,fixed=28))
                if name=='a':
                    raw = {'bw_rank32_lattice':252,'quantize_w4a4_fuse_lora_kernel':28,'_project':28,'gemm_w4a4_fp4_kernel':280}
                    trace = study.smoke.kernel_counts([k for k,n in raw.items() for _ in range(n)])
                    tile = dict(repeats=8,partial_words=80,plain_relative_l2=1e-6,exact_hidden_sha256='a'*64)
                    study.freeze(folder/'tiles/layer.json',tile)
                    proof.update(trace=trace,trace_sha256=study.freeze(folder/'trace_events.json',raw),tiles={'layer':tile})
                else:
                    path = folder/'latency.json'
                    med = dict(release=1.,plain=.99,hybrid=1.05)
                    samples = {m:[dict(id=r['id'],seed=r['seed'],seconds=sec) for r in rows[3:13]] for m,sec in med.items()}
                    clock = dict(run=run,warmup=3,timed=10,order=study.kv.timing_order(rows,list(modes)),samples=samples,median_seconds=med)
                    clock_sha = study.freeze(path,clock)
                    proof['timing'] = dict(file=str(path.relative_to(root)),sha256=clock_sha)
                sessions[name] = study.freeze(out/(name+'.json'),proof)
            done = dict(status='measured',run=run,protocol_sha256=spec_sha,new_fid_images=0,paired_image_count=8,
                        layers=280,snapped=252,fixed=28,advance=True,session_sha256=sessions,kernel_counts=trace['counts'],
                        timing_sha256=clock_sha,median_seconds=med,cross_process_pixel_matches={m:8 for m in modes},hybrid_release_ratio=1.05)
            complete = study.freeze(out/'completion.json',done)
            with patch.object(study,'ROOT',root),patch.object(study.smoke,'OUT',out):
                self.assertEqual(study.smoke_gate(),complete)
                (out/'attempts/a/tiles/layer.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'integer-oracle proof'):
                    study.smoke_gate()

    def test_wrong_live_readback_rejected(self):
        choices = {'a':['hybrid','keys']}
        w = dict(gauge_sha256='g',signatures={'hybrid':{'keys':'sig'}},layer_sha256={'hybrid':{'keys':{'n':'word'}}})
        s = dict(choices=choices,process=dict(boot='a',pid=8,start_ticks='4'),run='r',validation=mock_layout(choices,w))
        study.validate_session(s,'r',choices,w)
        s['validation']['arms']['a']['up_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError,'readback'):
            study.validate_session(s,'r',choices,w)
