"""CPU tests for the physical scheduler, ordinary image receipts and synchronized clock boundaries."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel

import flux_error_grid_render as r


GRID = [1., .703125, .484375, .25, 0.]
HALF = [1., .7265625, .4921875, .25, 0.]


class Denoiser(torch.nn.Module):
    def forward(self, *, timestep):
        return torch.zeros_like(timestep)


class SmallPipe:
    def __init__(self):
        self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1., use_dynamic_shifting=False)
        self.transformer = Denoiser()
        self.calls = []
        self.fail_at = None
        self.corrupt_time = False

    def __call__(self, *, sigmas, generator, **kwargs):
        if len(self.calls) == self.fail_at:
            raise RuntimeError('interrupted')
        self.calls.append((generator.initial_seed(), len(self.transformer._forward_pre_hooks), kwargs))
        self.scheduler.set_timesteps(sigmas=sigmas, device='cpu')
        sample = torch.zeros((1,1,1), dtype=torch.bfloat16)
        for t in self.scheduler.timesteps:
            cast = (t.expand(1).to(torch.bfloat16)/1000)
            pred = self.transformer(timestep=cast + (1 if self.corrupt_time else 0))
            sample = self.scheduler.step(pred, t, sample, return_dict=False)[0]
        self.num_timesteps = len(self.scheduler.timesteps)
        return type('Output', (), dict(images=[Image.new('RGB', (1024,1024))]))()


class PhysicalRender(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.out = self.root/'results'
        self.out.mkdir()
        self.load_rows = [dict(id=f'id{i}', filename=f'name{i}', seed=103+i, embedding_sha256=f'e{i}')
                          for i in range(13)]
        self.pipe = SmallPipe()
        for name, value in dict(ROOT=self.root, OUT=self.out, LOCAL=self.root/'imgs',
                               TRAIN=self.root/'train.json', HOLD=self.root/'hold.json').items():
            self.stack.enter_context(patch.object(r, name, value))
        r.seal(r.TRAIN, self.load_rows[:3])
        r.seal(r.HOLD, self.load_rows)
        r.seal(self.out/'protocol.json', dict(assets={'train.json':r.digest(r.TRAIN),'hold.json':r.digest(r.HOLD)},
               original_nvfp4='official', bf16={'shard':'w'}))
        self.identity = dict(packages={'torch':'v','diffusers':'d','nunchaku':'n'})
        self.stack.enter_context(patch.object(r, 'implementation', return_value=self.identity))
        r.seal(self.out/'render_implementation.json', self.identity)
        self.raw = {}
        for key in ['native','repeat','bf16']:
            p = self.out/'calibration'/key/'complete.json'
            r.seal(p, {'key':key})
            self.raw[key] = r.digest(p)
        self.grids = dict(stock=r.STOCK, half=HALF, full=GRID)
        self.geometry(self.grids)
        self.stack.enter_context(patch.object(r,'quality_rows',side_effect=lambda k:
                                 self.load_rows[:3] if k=='train' else self.load_rows))
        self.stack.enter_context(patch.object(r,'cached_condition',return_value={}))
        self.load = self.stack.enter_context(patch.object(r.loader,'pipeline',side_effect=self.load_pipe))
        self.stack.enter_context(patch.object(torch.cuda,'synchronize'))

    def load_pipe(self, precision):
        runtime = dict(device='NVIDIA GeForce RTX 5090', torch='v', diffusers='d')
        if precision == 'native':
            runtime.update(nvfp4_modules=304, nunchaku='n', checkpoint_sha256='official',
                           base_sha256=r.public.BASE_FILES, encoder_provenance_sha256=r.public.ENCODER)
        else:
            runtime['checkpoint'] = {'shard':'w'}
        return self.pipe, runtime

    def geometry(self, grids):
        path = self.out/'geometry.json'
        path.unlink(missing_ok=True)
        r.seal(path, dict(protocol=r.digest(self.out/'protocol.json'), complete=self.raw, grids=grids))

    def choose(self, winner):
        r.seal(self.out/'selection.json', dict(protocol=r.digest(self.out/'protocol.json'),
               geometry=r.digest(self.out/'geometry.json'), winner=winner, grid=self.grids[winner]))

    def test_real_scheduler_float32_and_operating_bf16(self):
        row = self.load_rows[0]
        _, trace = r.measured_image(self.pipe, {}, row, r.STOCK)
        self.assertEqual(trace['timesteps'], [1000.,750.,500.,250.])
        self.assertEqual(trace['denoiser_timestep_bf16'], [1.,.75390625,.5,.25])
        _, changed = r.measured_image(self.pipe, {}, row, GRID)
        self.assertEqual(changed['sigmas'], GRID)
        self.assertNotEqual(changed['denoiser_timestep_bf16'], trace['denoiser_timestep_bf16'])
        seed, hooks, kwargs = self.pipe.calls[-1]
        self.assertEqual((seed,hooks), (row['seed'],1))
        self.assertEqual(kwargs, dict(height=1024,width=1024,num_inference_steps=4,guidance_scale=0.,
                                      max_sequence_length=256))

    def test_installed_flux_pipeline_default_and_explicit_sigmas(self):
        # A tiny CPU BF16 transformer and VAE run the installed upstream pipeline through RGB PIL.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            transformer = FluxTransformer2DModel(in_channels=16, num_layers=1, num_single_layers=1,
                         attention_head_dim=8, num_attention_heads=1, joint_attention_dim=16,
                         pooled_projection_dim=8, axes_dims_rope=(2,2,4)).bfloat16()
            vae = AutoencoderKL(block_out_channels=(8,), latent_channels=4, norm_num_groups=4,
                                shift_factor=0., scaling_factor=1.).bfloat16()
            pipe = FluxPipeline(self.pipe.scheduler, vae, None, None, None, None, transformer)
            pipe.set_progress_bar_config(disable=True)
            cond = dict(prompt_embeds=torch.randn(1,4,16).bfloat16(), pooled_prompt_embeds=torch.randn(1,8).bfloat16())
            frames = []
            for grid in (None, r.STOCK, GRID):
                with r.denoiser_trace(transformer) as calls:
                    image = pipe(**cond, height=16, width=16, num_inference_steps=4, guidance_scale=0.,
                                 sigmas=grid[:-1] if grid else None,
                                 generator=torch.Generator(device='cpu').manual_seed(73)).images[0]
                expected = r.expected_trace(grid or r.STOCK)
                self.assertEqual(pipe.scheduler.timesteps.tolist(),expected['timesteps'])
                self.assertEqual(pipe.scheduler.sigmas.tolist(),expected['sigmas'])
                self.assertEqual(torch.cat(calls).float().tolist(),expected['denoiser_timestep_bf16'])
                self.assertEqual((pipe.scheduler.step_index, image.mode, image.size), (4, 'RGB', (16,16)))
                frames.append(image.tobytes())
            self.assertEqual(frames[0],frames[1])
            self.assertNotEqual(frames[0],frames[2])

    def test_changed_forward_input_rejected_and_hook_removed(self):
        self.pipe.corrupt_time = True
        with self.assertRaisesRegex(ValueError, 'BF16 denoiser times'):
            r.measured_image(self.pipe, {}, self.load_rows[0], GRID)
        self.assertFalse(self.pipe.transformer._forward_pre_hooks)

    def test_aliases_and_frozen_geometry(self):
        self.geometry(dict(stock=r.STOCK, half=GRID, full=GRID))
        out = r.generation('fit','native')
        self.assertEqual(out['arms'], ['stock','half'])
        self.assertEqual(out['aliases']['full'], 'half')
        self.assertEqual(len(self.pipe.calls),6)
        self.geometry(self.grids)
        with self.assertRaisesRegex(ValueError,'execution provenance'):
            r.verify_generated('fit','native')
        with self.assertRaises(ValueError):
            r.physical_grids(dict(stock=r.STOCK,half=[1.,.70000000000001,.5,.25,0.],full=GRID))

    def test_stock_closes_holdout_and_clocks_before_loading(self):
        self.choose('stock')
        for fn in [lambda:r.generation('holdout','bf16'), lambda:r.clock('native')]:
            with self.assertRaisesRegex(ValueError,'Stock was selected'):
                fn()
        self.load.assert_not_called()

    def test_partial_row_resumes_and_sealed_damage_fails(self):
        self.pipe.fail_at = 4
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            r.generation('fit','native')
        first = self.out/'fit/native/rows/name0.json'
        original = r.digest(first)
        self.pipe.fail_at = None
        finished = r.generation('fit','native')
        self.assertEqual(r.digest(first),original)
        self.assertEqual(len(self.pipe.calls),4+6)
        self.assertEqual(finished['row_sha256'][0],original)
        self.assertEqual(r.verify_generated('fit','native')['n'],3)
        inputs = r.read(first)
        (self.root/inputs['images']['stock']['path']).write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'ordinary PNG'):
            r.generation('fit','native')
        self.assertEqual(self.load.call_count,2)

    def test_foreign_file_or_receipt_rejected(self):
        r.generation('fit','native')
        info = self.out/'fit/native/rows/name1.json'
        data = r.read(info)
        data['order'].reverse()
        info.unlink()
        r.seal(info, data)
        with self.assertRaisesRegex(ValueError,'row or arm population'):
            r.verify_generated('fit','native')

    def test_clock_roundtrip_and_tamper(self):
        self.choose('full')
        for precision in ('native','bf16'):
            held = r.generation('holdout', precision)
            cut = len(self.pipe.calls)
            self.assertEqual(held['arms'], ['stock','full'])
            result = r.clock(precision)
            self.assertEqual(len(self.pipe.calls)-cut,26)
            self.assertTrue(all(hooks == 0 for _, hooks, _ in self.pipe.calls[cut:]))
            self.assertEqual(result['orders'][1]['arms'],['full','stock'])
            self.assertEqual([len(result[field]['full']) for field in ('seconds','warmup_seconds')],[10,3])
            self.assertEqual(result, r.verify_clock(precision))
        self.assertEqual(self.load.call_count,4)
        path = self.out/'clock/native/timing.json'
        result = r.read(path)
        result['seconds']['stock'][0] *= .5
        path.unlink()
        r.seal(path,result)
        with self.assertRaisesRegex(ValueError,'clock times'):
            r.verify_clock('native')

    def test_changed_selection_before_clock_rejected(self):
        self.choose('half')
        r.generation('holdout','native')
        (self.out/'selection.json').unlink()
        self.choose('full')
        with self.assertRaisesRegex(ValueError,'execution provenance'):
            r.clock('native')
        self.assertEqual(self.load.call_count,1)


if __name__ == '__main__':
    unittest.main()
