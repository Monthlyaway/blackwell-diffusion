import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

import sana_blend_image_holdout as hold
from test_sana_midpoint_image_deploy import TestPipe, local_generate


class TestTerminalHoldout(unittest.TestCase):
    def setUp(self):
        self.roles = hold.roles_for(.25)
        self.pipes = {b:TestPipe() for b in ('native','bf16')}
        base=self.pipes['native'].scheduler
        base.set_timesteps(20)
        self.spec=dict(timesteps=base.timesteps.tolist(),sigmas=base.sigmas.tolist(),
                       alphas=hold.ALPHAS,stock_transformer='nvfp4',
                       bf16_transformer={'weights_sha256':'bf16'})
        self.live = hold.deploy.Deployment(self.roles,self.spec,pipes=self.pipes)
        self.addCleanup(self.live.restore)
        changed = patch.object(hold.study,'generate_one',local_generate)
        changed.start()
        self.addCleanup(changed.stop)

    def test_measured_velocity_and_clean_timing_for_both_models(self):
        for arm,role in self.roles.items():
            self.live.activate(arm)
            quality=self.live.image(arm,{})
            self.assertEqual(self.live.trace,hold.deploy.expected_trace(self.spec,role))
            self.assertFalse(self.live.transformers[role[0]]._forward_pre_hooks)
            with self.live.timing():
                self.assertTrue(torch.equal(self.live.image(arm,{}),quality))
                self.assertIsNone(self.live.trace)
        with self.assertRaisesRegex(ValueError,'nonzero'):
            hold.roles_for(0.)

    def test_silently_ignored_terminal_velocity_is_rejected(self):
        a='native_selected'
        self.live.activate(a)
        with patch('blackwell_quant.research.sana_terminal_blend.blend_velocity',side_effect=lambda v,p,k:v):
            with self.assertRaisesRegex(ValueError,'applied terminal'):
                self.live.image(a,{})
        self.assertFalse(self.live.transformers['native']._forward_pre_hooks)
        self.assertIsNone(self.live.trace)

    def test_receipts_require_fresh_process_and_matched_actual_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            expected={'a':{'alpha':.25},'b':{'alpha':0.}}
            r=dict(id='r',filename='r',seed=32)
            class Stub:
                def activate(self,arm):
                    self.trace=expected[arm]
                def image(self,arm,row):
                    return Image.new('RGB',(1024,1024))
            live=Stub()
            live.expected=expected
            obs=hold.ObservedImages(live,folder,'run')
            for arm in expected:
                obs.activate(arm)
                dst=folder/'images'/arm/'r.png'
                dst.parent.mkdir(parents=True)
                obs.image(arm,r).save(dst)
            self.assertEqual(hold.observations(folder,[r],expected,'run',[])['n'],2)
            with self.assertRaisesRegex(ValueError,'share a generation process'):
                hold.observations(folder,[r],expected,'run',[obs.process])
            Image.new('RGB',(1024,1024),(1,1,1)).save(dst)
            with self.assertRaisesRegex(ValueError,'pixels'):
                hold.observations(folder,[r],expected,'run',[])


if __name__=='__main__':
    unittest.main()
