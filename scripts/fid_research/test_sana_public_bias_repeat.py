import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import sana_public_bias_repeat as subject


class MatchedRepeatTests(unittest.TestCase):
    def test_crossed_2_by_2_and_paired_change(self):
        rows=np.random.default_rng(2026).normal(size=(80,5))
        labels=np.tile(np.arange(8),10)
        a=np.eye(5)[0]
        first={'stock':rows,'early':rows+a}
        repeat={'stock':rows+2*a,'early':rows+3*a}
        fids,contrasts=subject.matched_statistics(first,repeat,rows,labels)
        self.assertAlmostEqual(fids['first']['early'],1.)
        self.assertAlmostEqual(fids['repeat']['stock'],4.)
        for key,delta in {'first_early_minus_first_stock':1.,'repeat_early_minus_repeat_stock':5.,
                          'first_early_minus_repeat_stock':-3.,'repeat_early_minus_first_stock':9.,
                          'early_repeat_minus_first':8.,'stock_repeat_minus_first':4.,
                          'change_in_early_minus_stock':4.}.items():
            c=contrasts[key]
            self.assertAlmostEqual(c['value'],delta)
            np.testing.assert_allclose(c['deleted'],np.full(8,delta),atol=1e-9)
            np.testing.assert_allclose(c['t95'],[delta,delta],atol=1e-9)
        with self.assertRaises(ValueError):
            subject.matched_statistics(first,repeat,rows,np.zeros(80,dtype=int))

    def test_feature_alignment_tracks_per_prompt_displacement(self):
        rows=[{'id':str(i)} for i in range(4)]
        base=np.zeros((4,2),dtype=np.float32)
        shift=np.array([[1.,2.],[2.,1.],[0.,0.],[-1.,4.]])
        first=dict(stock=base,early=base+shift)
        repeat=dict(stock=base+.5,early=base+.5-shift)
        g=subject.feature_changes(rows,first,repeat)
        self.assertAlmostEqual(g['effect_cosine'],-1.)
        self.assertIsNone(g['per_id']['2']['effect_cosine'])
        self.assertAlmostEqual(g['mean_repeat_mse']['stock'],.25)
        self.assertAlmostEqual(g['per_id']['0']['mse']['early'],((-1.5)**2+(-3.5)**2)/2)

    def test_original_and_repeat_pixel_hashes_and_fresh_trace(self):
        rows=[dict(id='r',filename='f',seed=11)]
        with TemporaryDirectory() as d:
            root=Path(d);out=root/'repeat80'
            with patch.object(subject,'OUT',out),patch.object(subject.fold,'OUT',root):
                calls=[]
                for a in subject.ARMS:
                    for i,folder in enumerate((root/'search80',out)):
                        p=folder/'images'/a/'f.png'
                        p.parent.mkdir(parents=True)
                        im=Image.new('RGB',(1024,1024),(i*int(a=='early'),9,8))
                        im.save(p)
                        if i:
                            calls.append(dict(arm=a,id='r',seed=11,rgb_sha256=hashlib.sha256(im.tobytes()).hexdigest()))
                logfile=out/'sessions/one.json'
                subject.fold.record(logfile,dict(pid=13,run='run',attempts=calls))
                good=subject.pixels_and_calls(rows,'run')
                self.assertEqual(good['identical_images'],dict(stock=1,early=0))
                self.assertEqual(good['unique_calls'],2)
                calls[1]['rgb_sha256']='wrong'
                subject.fold.record(logfile,dict(pid=13,run='run',attempts=calls))
                with self.assertRaisesRegex(ValueError,'pixels'):
                    subject.pixels_and_calls(rows,'run')

    def test_reject_unverified_selection_or_foreign_runtime(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            fname='selection.json'
            (root/fname).write_text('{}')
            (root/'search_verified.sha256').write_text(subject.digest(root/fname)+'  other.json')
            with patch.object(subject,'ROOT',root),self.assertRaisesRegex(ValueError,'marker'):
                subject.authenticated_marker(root,fname,'search_verified.sha256')
        import nunchaku._C as binary
        with patch.object(binary,'__file__','/tmp/injected/_C.so'),self.assertRaisesRegex(ValueError,'original installed wheel'):
            subject.wheel()


if __name__=='__main__':
    unittest.main()
