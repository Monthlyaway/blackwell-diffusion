"""Run the installed SANA pipeline and scheduler loop on CPU to exercise the five-way suffix replay."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from blackwell_quant.research.sana_terminal_blend import SanaTerminalBlendScheduler
import sana_blend_image_replay as replay
import sana_blend_image_search as search
from test_sana_midpoint_image_deploy import TestPipe


class Decoder:
    dtype = torch.bfloat16
    config = SimpleNamespace(scaling_factor=0.73)
    def decode(self, x, return_dict):
        return (x[:,:3],)


class Processor:
    def postprocess(self, x, output_type):
        pixels = ((x[0].float().permute(1,2,0)*85).sin()*90+127).round().byte().numpy()
        return [Image.fromarray(pixels).resize((1024,1024),Image.Resampling.NEAREST)]


def generate(pipe, model, row, resolution, steps):
    embeds = torch.tensor([[[.1875]]])
    mask = torch.ones(1,1,dtype=torch.long)
    return pipe(prompt_embeds=embeds, negative_prompt_embeds=-embeds,
                prompt_attention_mask=mask,negative_prompt_attention_mask=mask,
                guidance_scale=4.5,height=resolution,width=resolution,num_inference_steps=steps,
                use_resolution_binning=False,output_type='pil').images[0]


class BlendImageSearchTests(unittest.TestCase):
    def test_verified_selection_is_consumed_by_factorial_holdout(self):
        import sana_blend_image_holdout as holdout

        with TemporaryDirectory() as temp:
            root = Path(temp)
            out = root/'study'
            actual = search.read(search.OUT/'protocol.json')
            spec = {**actual,'alphas':actual['weights']}
            search.freeze(out/'protocol.json',actual)
            search.freeze(out/'implementation.json',{'mock':'process test'})
            rec = {}
            for index, stage in enumerate(search.PASSES):
                # The best single-pass scores pick different arms. The arithmetic
                # mean and the registered tie order choose half overall.
                scores = {a:20. for a in search.ARMS}
                scores.update(stock=10.+index*2,half=11.-index,quarter=14.-index*3)
                rec[stage] = dict(process=['boot',100+index,123456],embeddings='same',independent_fid=scores)
                search.freeze(out/stage/'completion.json',rec[stage])

            def panel(stage, rows, protocol, *, verify):
                self.assertTrue(verify)
                return {'reference':np.zeros((400,2))},rec[stage]

            with (patch.object(search,'OUT',out),patch.object(search,'measure',panel),
                  patch.object(search,'bind',return_value=search.digest(out/'implementation.json')),
                  patch.object(holdout,'OUT',out),patch.object(holdout,'ROOT',root)):
                search.select([None]*400,actual)
                path=out/'selection.json'
                (out/'selection.verified.sha256').write_text(search.digest(path)+'  study/selection.json\n')
                result, processes = holdout.chosen(spec)
                self.assertEqual((result['winner_alpha'],result['nonstock_alpha']),(.5,.5))
                self.assertEqual(processes,[rec[p]['process'] for p in search.PASSES])

                rec['search-b']['process'] = rec['search-a']['process']
                with self.assertRaisesRegex(ValueError,'shared generation process'):
                    search.select([None]*400,actual)

    def test_replay_matches_five_complete_cpu_pipeline_deployments(self):
        pipe = TestPipe()
        pipe.vae,pipe.image_processor = Decoder(),Processor()
        pipe.scheduler.set_timesteps(20)
        spec=dict(timesteps=pipe.scheduler.timesteps.tolist(),sigmas=pipe.scheduler.sigmas.tolist())
        with patch.object(replay,'generate_one',generate):
            outputs,trace=replay.render_row(pipe,{},list(search.ARMS),search.WEIGHTS,spec,check_deployment=True)
        search.validate_trace(trace,spec,deployed=True)
        self.assertEqual(len(pipe.transformer.fields),20)
        self.assertFalse(pipe.transformer._forward_pre_hooks)
        base=pipe.scheduler
        for key,alpha in search.WEIGHTS.items():
            with self.subTest(alpha=alpha):
                pipe.scheduler = base if alpha==0 else SanaTerminalBlendScheduler.from_scheduler(base,alpha)
                expected=generate(pipe,'sana',{},1024,20)
                np.testing.assert_array_equal(outputs[key],expected)
        self.assertGreater(len(set(trace['latent_sha256'].values())),1)

    def test_zero_must_reproduce_unmodified_RGB(self):
        pipe = TestPipe()
        pipe.vae,pipe.image_processor = Decoder(),Processor()
        pipe.scheduler.set_timesteps(20)
        spec=dict(timesteps=pipe.scheduler.timesteps.tolist(),sigmas=pipe.scheduler.sigmas.tolist())
        with patch.object(replay,'generate_one',generate), patch.object(replay,'decode',return_value=Image.new('RGB',(1024,1024))):
            with self.assertRaisesRegex(ValueError,'Zero replay'):
                replay.render_row(pipe,{},list(search.ARMS),search.WEIGHTS,spec,check_deployment=True)
        self.assertFalse(pipe.transformer._forward_pre_hooks)

    def test_selection_uses_mean_and_exact_tie_order(self):
        a={k:20. for k in search.ARMS}
        b={k:20. for k in search.ARMS}
        a.update(stock=8,minus_half=7,quarter=5)
        b.update(stock=10,minus_half=11,quarter=15)
        scores=dict(zip(search.PASSES,(a,b),strict=True))
        decision=search.decisions(scores)
        self.assertEqual((decision['winner'],decision['nonstock']),('stock','minus_half'))
        self.assertEqual((decision['winner_alpha'],decision['nonstock_alpha']),(0.,-.5))
        b['quarter']=9.01
        self.assertEqual(search.decisions(scores)['winner'],'quarter')
        b['stock']=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            search.decisions(scores)


if __name__=='__main__':
    unittest.main()
