"""Exercise the float denoiser grid through ordinary cross-fit and final-5000 receipts on CPU."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import sana_mjhq_channel_final5000 as final
import sana_mjhq_crossfit_confirm as cross
import sana_mjhq_observed_steps as steps


class TraceDeployment:
    """Emit the recorded float tensor grid independently of the expected trace representation."""
    def __init__(self, roles, spec):
        self.expected = {a:cross.parent.deploy.expected_trace(spec, r) for a,r in roles.items()}
        self.measured = {}
        for a, role in roles.items():
            actual = steps.legacy_trace(spec,role)
            self.measured[a] = dict(actual,denoiser_timesteps=torch.tensor(actual['denoiser_timesteps'],
                                                                           dtype=torch.float32).tolist())

    def activate(self, arm):
        self.active = arm

    def image(self, arm, row):
        assert self.active == arm
        self.trace = self.measured[arm]
        return Image.new('RGB',(1024,1024),color=(row['seed'],0,0))

    def restore(self):
        pass


class FloatGrid(unittest.TestCase):
    def setUp(self):
        self.spec = cross.read(cross.PARENT/'holdout_protocol.json')
        self.row = dict(id='trace',filename='trace',category='fixture',seed=1)
        self.gains = [-.5,.5]*16

    def test_crossfit_portable_receipt_preserves_numeric_checks_and_hash_types(self):
        arm = cross.CROSS
        roles = {arm:('native',self.gains)}
        with TemporaryDirectory() as temp, patch.object(steps.parent.deploy,'expected_trace',steps.physical_trace):
            root = Path(temp)
            live = TraceDeployment(roles,self.spec)
            observer = cross.parent.observed.ObservedImages(live,root,'run')
            cross.row_images(root,self.row,[arm],'run',observer)
            trace = live.trace
            original = steps.legacy_trace(self.spec,roles[arm])
            self.assertEqual(original,trace)
            self.assertNotEqual(cross.cfg.objhash(original),cross.cfg.objhash(trace))
            self.assertTrue(all(type(t) is int for t in trace['timesteps']+trace['solver_timesteps']))
            self.assertTrue(all(type(t) is float for pair in trace['denoiser_timesteps'] for t in pair))
            measured,_ = cross.check_observations(root,[self.row],[arm],roles,self.spec,'run',read_pixels=True)
            (root/'images'/arm/'trace.png').unlink()
            replay,_ = cross.check_observations(root,[self.row],[arm],roles,self.spec,'run')
            self.assertEqual(measured,replay)
            with patch.object(steps.parent.deploy,'expected_trace',steps.legacy_trace), self.assertRaisesRegex(ValueError,'observed trace'):
                cross.check_observations(root,[self.row],[arm],roles,self.spec,'run')
            with self.assertRaisesRegex(ValueError,'observed trace'):
                cross.check_observations(root,[self.row],[arm],{arm:('native',[.25]*32)},self.spec,'run')

    def test_final_generation_and_replay_bind_the_float_grid_to_execution_and_pixels(self):
        rows = [dict(self.row,id=f'id{i}',filename=f'p{i}',seed=i) for i in range(10)]
        route = dict(gains=self.gains,selected='raw_0.5')
        bank = np.zeros((len(rows),4),np.float32)
        donor = dict(embeddings_sha256='text',stock_completion_sha256='stock',score={'fid':0.})
        def measure(folder, panel, arms, run, scorer, observer):
            for row in panel:
                cross.row_images(folder,row,arms,run,observer)
            return {'reference':bank,'selected':bank}, dict(scores={'selected':{'fid':0.}})

        with TemporaryDirectory() as temp, ExitStack() as ctx:
            root = Path(temp)
            ctx.enter_context(patch.object(final,'OUT',root))
            final.freeze(root/'protocol.json',{'fixture':True})
            final.freeze(root/'decision.json',route)
            ctx.enter_context(patch.object(final.reference.archived,'released',return_value=(bank,bank,donor)))
            ctx.enter_context(patch.object(final.head.panels,'embeddings',return_value='text'))
            ctx.enter_context(patch.object(final.holdout,'implementation',return_value=final.IMPL))
            ctx.enter_context(patch.object(final.holdout.cap.midpoint,'prepare_device'))
            ctx.enter_context(patch.object(final.holdout.deploy,'Deployment',side_effect=TraceDeployment))
            ctx.enter_context(patch.object(final.study,'measure',side_effect=measure))
            ctx.enter_context(patch.object(final,'estimates',return_value={'scores':{'stock':{'fid':0.},'selected':{'fid':0.}}}))
            args = (rows,self.spec,{},route,{'observed_calls':{'processes':[]}})
            with patch.object(steps.parent.deploy,'expected_trace',steps.physical_trace):
                final.quality(*args,replay=False)
                initial = cross.digest(root/'quality.json')
                final.quality(*args,replay=True)
                self.assertEqual(cross.digest(root/'quality.json'),initial)
                rec = cross.read(root/'quality.json')
                self.assertEqual(rec['observations']['n'],10)
                self.assertEqual(cross.read(root/'execution.json')['trace'],
                                 cross.cfg.objhash(rec['observations']['traces']))
            with self.assertRaisesRegex(ValueError,'Changed binding'):
                final.quality(*args,replay=True)


if __name__=='__main__':
    unittest.main()
