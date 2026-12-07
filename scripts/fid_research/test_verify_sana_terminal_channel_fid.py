"""Mutation checks on the read-only channel-FD verifier."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import verify_sana_terminal_channel_fid as verify


class ChannelEvidenceTest(TestCase):
    def test_noncontiguous_bf16_left_mm_keeps_product(self):
        from sana_terminal_channel_fid import FloatConvolutionBackward
        gen=torch.Generator().manual_seed(901)
        left=torch.randn((17,64),generator=gen).bfloat16().T
        right=torch.randn((17,31),generator=gen).bfloat16()
        self.assertFalse(left.is_contiguous())
        original=left@right
        with FloatConvolutionBackward():
            actual=left@right
        torch.testing.assert_close(actual,original,atol=0,rtol=0)
        self.assertEqual(actual.dtype,torch.bfloat16)

    def test_driver_dictionary_order_does_not_choose_tie(self):
        s={'channel_0.5':4.,'channel_0.25':4.,'scalar':4.,'stock':4.}
        self.assertEqual(verify.choices(s),('stock','channel_0.25'))
        s['stock']=5.
        self.assertEqual(verify.choices(s),('scalar','channel_0.25'))
        s['channel_0.5']=np.nan
        with self.assertRaises(ValueError):
            verify.choices(s)

    def test_wrong_computed_form_or_contrast_is_rejected(self):
        self.assertEqual(verify.same_scores({'a':1.},{'a':1.}),0.)
        for wrong in ({'a':np.inf}, {'a':1.1}, {'b':1.}):
            with self.assertRaises(ValueError):
                verify.same_scores({'a':1.},wrong)

    def test_changed_png_or_channel_assignment_rejected(self):
        class Terminal:
            timesteps=[136]
            sigmas=[.25,0.]
            def step(self,v,t,x,return_dict):
                return (x-.25*v,)
        class Scorer:
            def fid_features(self,paths):
                return np.ones((len(paths),2048),dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder, patch.object(verify,'CACHE',Path(folder)):
            a='channel_0.25'; split,run='fit','native'; row=dict(id='id',seed=17,filename='x')
            gains=np.full(32,.25,np.float32); gains[:16]*=-1
            x=torch.zeros((1,32,2,2)); v=torch.stack([torch.ones_like(x[0]),torch.zeros_like(x[0])]); state=x,Terminal(),v
            z=x[0]-.25*torch.from_numpy(gains).reshape(32,1,1)*v[0]
            path=Path(folder)/split/run/a/'x.png';path.parent.mkdir(parents=True)
            Image.new('RGB',(1024,1024),'white').save(path)
            value=dict(id='id',seed=17,binding='test',gain_sha256=verify.array_hash(gains),latent_sha256=verify.array_hash(z.numpy()),
                       png_sha256=verify.sha(path),feature_sha256=verify.array_hash(Scorer().fid_features([path])[0]))
            path.with_suffix('.json').write_text(json.dumps(value))
            def check(coef):
                return verify.checked_row(a,coef,state,row,value,path,True,'test',split,run,Scorer())
            self.assertEqual(check(gains).shape,(2048,))
            with self.assertRaisesRegex(ValueError,'latent, coefficient or receipt'):
                check(gains[::-1].copy())
            Image.new('RGB',(1024,1024),'black').save(path)
            with self.assertRaisesRegex(ValueError,'PNG differs'):
                check(gains)


if __name__=='__main__':
    main()
