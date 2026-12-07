"""Check the signed, position-matched local diagnostic and released per-step arrays on CPU."""
import unittest

import numpy as np
import torch

import sana_null_value_attention as study


class NullValueAttentionTest(unittest.TestCase):
    def test_signed_cross_term_independent_step_positions(self):
        positive = torch.tensor([[[1., 2.], [3., 4.]], [[-1., 0.], [-2., 2.]]])
        negative = torch.tensor([[[1., 1.]], [[1., -1.]]])
        result = study.components(positive, negative, 4.5)
        for s in range(2):
            pos, neg = positive[s].double(), negative[s].expand_as(positive[s]).double()
            expected = ((4.5 * (pos - neg) + neg) ** 2).mean()
            self.assertEqual(float(result['local_cfg'][s]), float(expected))
            self.assertEqual(float(result['cross_term'][s]), -31.5 * float((pos * neg).mean()))
        self.assertLess(result['cross_term'][0], 0)
        self.assertGreater(result['cross_term'][1], 0)
        with self.assertRaises(ValueError):
            study.components(positive, positive, 4.5)

    def test_recorded_arrays_reproduce_all_aggregates_and_teacher_witness(self):
        result = study.replay.read(study.OUT / 'results.json')
        path = study.OUT / 'per_step.npz'
        self.assertEqual(study.replay.digest(path), result['per_step_sha256'])
        self.assertEqual(study.replay.digest(study.OUT/'design.json'), result['design_sha256'])
        shape = (4, 20, 8, 20)
        with np.load(path, allow_pickle=False) as arr:
            for i, arm in enumerate(study.fit.ARMS):
                summary = result['scores'][arm]
                for metric in study.METRICS:
                    self.assertEqual(arr[metric].shape, shape)
                    self.assertAlmostEqual(float(arr[metric][i].mean()), summary['mean'][metric], places=15)
                for metric, counts in summary['lower_than_original'].items():
                    diff = arr[metric][i] - arr[metric][0]
                    for name, dims in [('blocks',(1,2)), ('prompts',(0,2)), ('steps',(0,1))]:
                        self.assertEqual(int((diff.mean(axis=dims) < 0).sum()), counts[name])
                self.assertAlmostEqual(summary['mean']['negative'], result['projection_mse_60_prompt'][arm]['negative'], places=16)
            np.testing.assert_allclose(arr['positive_term'], 20.25*arr['positive'], atol=1e-18, rtol=1e-12)
            np.testing.assert_allclose(arr['negative_term'], 12.25*arr['negative'], atol=1e-18, rtol=1e-12)
            np.testing.assert_allclose(arr['local_cfg'], arr['positive_term']+arr['negative_term']+arr['cross_term'],
                                       atol=1e-17, rtol=1e-12)
            for i, branch in enumerate(study.replay.BRANCHES):
                ratio = np.sqrt(arr['replay_gpu_mse'][...,i].mean()/arr['gpu_power'][...,i].mean())
                self.assertAlmostEqual(ratio, result['teacher_vs_archived_gpu_relative_l2'][branch], places=14)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
