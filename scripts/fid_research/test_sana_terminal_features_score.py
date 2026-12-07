"""Numerical and provenance regressions for mixed-prompt, terminal-suffix FID diagnostics."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import sana_terminal_features_score as s


def cov_fid(x,y):
    def sqrt(a):
        eig,vec=np.linalg.eigh(a)
        return (vec*np.sqrt(eig.clip(0)))@vec.T
    cx,cy=np.cov(x.T),np.cov(y.T)
    root=sqrt(cx)
    return np.square(x.mean(0)-y.mean(0)).sum()+np.trace(cx+cy-2*sqrt(root@cy@root))


class TerminalFeatures(unittest.TestCase):
    def test_mixed_rectangular_svd_agrees_with_feature_space_and_uses_all_anchors(self):
        rng=np.random.default_rng(751)
        real=rng.normal(size=(69,5))
        anchor=rng.normal(size=(42,5))
        observed={a:rng.normal(size=(16,5)) for a in s.ARMS}
        idx=list(range(8,16))
        m=s.mixed_fids(anchor,real,observed,idx)
        self.assertEqual((m['n_generated'],m['n_real']),(50,69))
        for arm in s.ARMS:
            expected=cov_fid(np.concatenate([anchor,observed[arm][idx]]),real)
            self.assertAlmostEqual(m['fid'][arm]['fid'],expected,places=10)
            self.assertAlmostEqual(m['minus_stock'][arm]['fid'],expected-m['fid']['stock']['fid'],places=10)
        with self.assertRaises(ValueError):
            s.mixed_fids(anchor,real,observed,[1,1])

    def test_population_velocity_fd_and_squared_l2_are_different_units(self):
        rng=np.random.default_rng(46)
        flow=rng.normal(size=(16,3,4,4))
        feat=rng.normal(size=(16,6))
        data={}
        for a,t in [('teacher',0.),('stock',1.),('repeat',1.),('cfg_fd',.5)]:
            data[a]=feat+t
            data['flow_'+a]=flow+t
            data['latent_'+a]=-flow-.01*t
            data['rgb_mse_'+a]=np.repeat(t*t,16)
        pix=dict(teacher_power=np.ones(16),stock_power=np.ones(16),repeat_vs_stock=np.zeros(16),cfg_fd_vs_stock=np.full(16,.25))
        # Exact repeated suffix should produce a zero displacement and a defined zero noise ratio.
        per,group=s.diagnostics(data,pix,list(range(16)))
        m=group(list(range(8,16)))
        self.assertEqual(m['cfg_vs_stock']['teacher_error_improved_count'],dict(flow=8,latent=8,inception=8,rgb=8,velocity_fd=8))
        self.assertEqual(m['repeat_vs_stock']['repeat_over_teacher_rms']['inception'],0.)
        self.assertAlmostEqual(m['cfg_fd']['pooled_step20_velocity_fd'],.25)
        self.assertAlmostEqual(m['cfg_fd']['mean_inception_squared_l2'],1.5)
        self.assertAlmostEqual(per[10]['to_teacher']['stock']['mse']['flow'],1.)
        self.assertIsNone(s.rho([1.,1.,1.],[1,2,3]))
        self.assertIsNone(s.ratio(1.,0))

    def test_prepare_cannot_open_new_render_outcomes(self):
        with patch.object(s,'checked_design',return_value=({},{})),patch.object(s,'input_banks',return_value=(None,None,None)), \
                patch.object(s,'replay_data',side_effect=AssertionError) as read_new:
            s.execute('prepare')
            read_new.assert_not_called()

    def test_reject_tampered_render_before_reading_features(self):
        with TemporaryDirectory() as tmp,patch.object(s,'OUT',Path(tmp)):
            s.freeze(s.OUT/'render.json',dict(design_sha256='unregistered'))
            with self.assertRaises(ValueError):
                s.replay_data({'render_design_sha256':'expected'},[])


if __name__=='__main__':
    unittest.main()
