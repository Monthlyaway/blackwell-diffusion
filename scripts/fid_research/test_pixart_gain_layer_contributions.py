"""CPU native-STE and rounded local secants through non-reentrant checkpoint replay."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import pixart_gain_layer_contributions as observe
from pixart_kv_local_secant import NativeShadowKV
from pixart_native_vjp import _NativeFunction
from test_pixart_kv_local_secant import fixture, NAMES


class ContributionTest(TestCase):
    def replay(self, pipe, trace, g, x):
        values = torch.empty(20,2)
        for i in reversed(range(20)):
            y = pipe.transformer(x, timestep=trace['steps'][i]['model_t'])
            values[i], = torch.autograd.grad(y, g, torch.ones_like(y)*(.25+i/16))
        return values

    def test_original_and_local_gradient_identity_and_cleanup(self):
        with fixture() as (pipe, ops, g, trace), patch.object(observe, 'LAYERS', NAMES):
            trace['steps'] = [dict(t=torch.tensor(999-i*50),model_t=torch.tensor([999-i*50]*2)) for i in range(20)]
            x = pipe.transformer.caption_projection(trace['conditioning']['encoder_hidden_states']).detach().requires_grad_()
            shadow = NativeShadowKV(pipe, ops)
            def forward(x, timestep):
                def block(a):
                    k, v = [ops.layers[name](a) for name in NAMES]
                    return (k.float().sin()*v.float().cos()).flatten()[::163].sum()
                return checkpoint(block,x,use_reentrant=False)
            with patch.object(pipe.transformer, 'forward', forward):
                for mode in ('ste', 'local'):
                    with ops.at(g) if mode == 'ste' else shadow.at(trace, g):
                        observed = self.replay(pipe, trace, g, x)
                        ncalls = [ops.layers[name].native.calls for name in NAMES]
                        with observe.layer_contributions(pipe,trace,g,mode) as collector:
                            same = self.replay(pipe, trace, g, x)
                        proof = collector.finish(dict(per_step_gains=same.tolist()))
                        self.assertTrue(torch.equal(same,observed))
                        np.testing.assert_array_equal(np.array(proof['values']), same.numpy())
                        self.assertEqual(proof['timesteps'], [999-i*50 for i in range(20)])
                        # One plain forward and one replay for each of 20 steps.
                        self.assertEqual([ops.layers[n].native.calls-c for n,c in zip(NAMES,ncalls)], [40,40])
                        with self.assertRaisesRegex(ValueError, 'do not recover'):
                            collector.finish(same + 1)
                        with self.assertRaises(RuntimeError):
                            with observe.layer_contributions(pipe, trace, g, mode) as partial:
                                raise RuntimeError('aborted caller')
                        with self.assertRaisesRegex(ValueError, 'Incomplete'):
                            partial.finish(same)
                        self.assertEqual(len(pipe.transformer._forward_pre_hooks), 0)
                        for module in ops.layers.values():
                            self.assertFalse(module._forward_hooks or module._forward_pre_hooks)
                        self.assertNotIn('apply', _NativeFunction.__dict__)

    def test_passive_fit_wrapper_links_only_executed_row(self):
        import pixart_cache_center_vjp as cache
        import pixart_trajectory_metric as metric
        import pixart_trajectory_vjp as replay
        import test_pixart_cache_center_vjp as cache_tests

        fixture = cache_tests.CenterVJPTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        output = fixture.parent.parent/'layers'
        original_answer = torch.tensor([1.,2.]), dict(per_step_gains=[[1.,2.]]*20)
        fake = SimpleNamespace(finish=lambda audit: dict(values=[[1.,2.]]*20))
        with (patch.object(observe, 'PARENT', fixture.parent), patch.object(observe, 'OUT', output),
              patch.object(metric,'latent_cotangent',lambda *args: fixture.answer),
              patch.object(replay,'trajectory_vjp',lambda *args: original_answer),
              patch.object(observe,'layer_contributions',lambda *args, **kw: nullcontext(fake)),
              observe.observe_original_fit()):
            captured = cache.observer(metric.latent_cotangent)(*fixture.args)
            self.assertIs(captured,fixture.answer)
            outcome = replay.trajectory_vjp(None, dict(x0=fixture.x), captured[0], None)
            self.assertIs(outcome,original_answer)
        row = observe.read(output/'a.json')
        self.assertEqual(row['source'],fixture.source)
        self.assertEqual(row['image_archive'],observe.digest(fixture.cache/'a.pt'))
        self.assertEqual(row['dx'],observe.sha_tensor(fixture.dx))
        self.assertEqual([x.name for x in output.iterdir()], ['a.json'])

    def test_rounding_bound_with_28_terms_and_large_cancellation(self):
        trace = dict(steps=[dict(t=torch.tensor(i)) for i in range(20)])
        g = torch.tensor([.5,.5], requires_grad=True)
        monitor = observe.LayerContributions(trace, g, 'ste')
        gen = torch.Generator().manual_seed(120)
        monitor.values.copy_(torch.randn(20,56,generator=gen)*.01)
        monitor.values[:,0:2] = 100.
        monitor.values[:,-2:] = -100.
        monitor.seen[:] = True
        monitor.step = 0
        # Force sequential physical FP32 additions.
        expected = torch.zeros(20,2)
        for k in range(28):
            expected += monitor.values[:,2*k:2*k+2]
        proof = monitor.finish(expected)
        self.assertGreater(max(proof['max_abs_reconciliation']),0.)
        self.assertEqual(np.shape(proof['values']), (20,56))
        with self.assertRaisesRegex(ValueError,'do not recover'):
            monitor.finish(expected + .1)
        monitor.seen[4,17] = False
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            monitor.finish(expected)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
