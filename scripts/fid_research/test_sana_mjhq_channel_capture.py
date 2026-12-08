from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import sana_mjhq_channel_capture as cap
from test_sana_blend_image_search import Decoder, Processor, generate
from test_sana_midpoint_image_deploy import TestPipe


class MJHQCaptureTests(unittest.TestCase):
    def test_balanced_choice_and_reference_exclusion(self):
        pool=[dict(category=str(k),id=f'{k}-{i}') for k in range(10) for i in range(40)]
        a=cap.choose_rows(pool)
        self.assertEqual(a,cap.choose_rows(list(reversed(pool))))
        self.assertEqual([12]*10,sorted(cap.Counter(r['category'] for r in a).values()))
        with self.assertRaises(ValueError):
            cap.choose_rows(pool[:-1])
        one=dict(id='a',filename='a',seed=1,prompt='green door')
        two=dict(id='b',filename='b',seed=8,prompt='blue door')
        with self.assertRaises(ValueError):
            cap.head.panels.no_overlap(cap.head.panels.identities([one],['same']),
                cap.head.panels.identities([two],['same']),'identical JPEG')

    def test_full_pipeline_saved_state_vjp_authentication_and_retry(self):
        pipe=TestPipe()
        pipe.vae,pipe.image_processor=Decoder(),Processor()
        pipe.scheduler.set_timesteps(20)
        row=dict(id='one',filename='one',seed=541)
        with TemporaryDirectory() as temp, patch.object(cap,'OUT',Path(temp)), patch.object(cap,'CAPTURE',Path(temp)/'capture'), \
                patch.object(cap,'generate_one',generate):
            cap.freeze(cap.OUT/'train120.json',[row])
            spec=dict(timesteps=pipe.scheduler.timesteps.tolist(),sigmas=pipe.scheduler.sigmas.tolist(),
                      panel_sha256=cap.digest(cap.OUT/'train120.json'))
            cap.freeze(cap.OUT/'capture_protocol.json',spec)
            origin=cap.freeze
            def interrupted(path,value):
                if path==cap.receipt_path(row):
                    raise InterruptedError
                origin(path,value)
            with patch.object(cap,'freeze',interrupted), self.assertRaises(InterruptedError):
                cap.capture_row(pipe,row,spec,'fixture',smoke=True)
            self.assertFalse(cap.receipt_path(row).exists())
            self.assertTrue(cap.tensor_path(row).exists())
            cap.capture_row(pipe,row,spec,'fixture',smoke=True)
            state=cap.load_state(row,'cpu')
            self.assertEqual(len(pipe.transformer.fields),40)
            self.assertFalse(pipe.transformer._forward_pre_hooks)
            with torch.enable_grad():
                a=torch.zeros(32,requires_grad=True)
                output=cap.replay_latent(state,a)
                g,=torch.autograd.grad(output.sum(),a)
            self.assertTrue(torch.equal(state['stock_latent'].view(torch.int32),output.view(torch.int32)))
            expected=-pipe.scheduler.sigmas[-2]*(state['previous_velocity']-state['current_velocity']).sum((0,2,3))
            torch.testing.assert_close(g,expected,atol=1e-4,rtol=2e-5)
            rec=cap.read(cap.receipt_path(row))
            pipe.scheduler=cap.SanaTerminalChannelScheduler.from_scheduler(pipe.scheduler,cap.SMOKE_GAINS)
            independent=generate(pipe,'sana',row,1024,20)
            self.assertEqual(rec['smoke']['rgb_sha256'],cap.rgb_hash(independent))
            self.assertEqual(len(pipe.transformer.fields),60)
            with self.assertRaises(ValueError):
                cap.load_state(dict(row,seed=0))
            with cap.tensor_path(row).open('ab') as stream:
                stream.write(b'corrupt')
            with self.assertRaisesRegex(ValueError,'capture'):
                cap.load_state(row)

    def test_lossless_matched_scorer_uses_cuda_batch_eight_ieee_and_returns_fid(self):
        class Evaluator:
            def __init__(self,device,batch_size):
                self.settings=device,batch_size
            def fid_features(self,paths):
                assert self.settings==('cuda',8)
                assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
                x=np.zeros((len(paths),2048),dtype=np.float32)
                for i,p in enumerate(paths):
                    with Image.open(p) as im:
                        x[i,0]=im.getpixel((0,0))[0]
                return x
        with TemporaryDirectory() as tmp, patch.object(cap,'OUT',Path(tmp)), patch.object(cap,'ImageEvaluator',Evaluator):
            rows,paths=[],[]
            for i in range(2):
                ref=Path(tmp)/f'{i}.jpg'
                out=Path(tmp)/f'{i}.png'
                Image.new('RGB',(1024,1024),(i+1,0,0)).save(out)
                Image.new('RGB',(1024,1024),(i+2,0,0)).save(ref)
                rows.append(dict(id=str(i),reference_image=str(ref)))
                paths.append(out)
            cap.freeze(cap.OUT/'train120.json',rows)
            cap.freeze(cap.OUT/'capture_protocol.json',dict(panel_sha256=cap.digest(cap.OUT/'train120.json'),
                       scorer=cap.baseline.study.policy(),references_sha256=[cap.digest(Path(r['reference_image'])) for r in rows]))
            x,y,fid=cap.score_paths(rows,paths)
            self.assertEqual(fid,cap.fid_terms(x,y)['fid'])
            with self.assertRaises(ValueError):
                cap.score_paths(rows,paths[:1])
            with self.assertRaises(ValueError):
                cap.score_paths(rows[::-1],[Path(r['reference_image']) for r in rows])


if __name__=='__main__':
    unittest.main()
