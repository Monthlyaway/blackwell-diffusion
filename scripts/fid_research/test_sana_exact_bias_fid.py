from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import sana_exact_bias_fid as study


class ExactBias(unittest.TestCase):
    def test_native_packed_bias_words_and_sentinel(self):
        x=torch.arange(2304).remainder(33).sub(14).bfloat16()
        x[-1]=-0.
        orig=study.pack(x)
        for a in study.POINTS.values():
            active=study.packed_vector(study.scale(orig,a))
            expect=x.clone()
            expect[:2240]=0 if not a else (x[:2240].float()*a).bfloat16()
            self.assertTrue(torch.equal(active.view(torch.int16),expect.view(torch.int16)))
            if a==1.:
                self.assertTrue(torch.equal(study.scale(orig,a).view(torch.int16),orig.view(torch.int16)))
        sentinel,sign=study.sentinel_bank({key:orig for key in study.KEYS})
        for v in sentinel.values():
            seen=study.packed_vector(v)
            self.assertTrue(torch.equal(seen[:2240],sign))
            self.assertTrue(torch.equal(seen[2240:].view(torch.int16),x[2240:].view(torch.int16)))
        self.assertEqual(study.response_error(sign.float()[None,None,:],sign),0.)
        for broken in (torch.zeros_like(sign), sign.roll(1)):
            with self.assertRaises(ValueError):
                study.response_error(broken[None,None,:],sign)
        with self.assertRaises(ValueError):
            study.scale(orig,2.)

    def test_fid_selects_gain_before_confirmation(self):
        for a in study.POINTS:
            self.assertEqual(study.choose({v:{'fid':float(a!=v)} for v in study.POINTS}),a)
        self.assertEqual(study.choose({v:{'fid':9.} for v in reversed(study.POINTS)}),'zero')
        with self.assertRaises(ValueError):
            study.choose({v:{'fid':float('nan')} for v in study.POINTS})

    def test_restore_all_physical_keys_in_partial_loader_and_export(self):
        banks={label:{name:torch.full((2304,),gain,dtype=torch.bfloat16) for name in study.KEYS}
               for label,gain in study.POINTS.items()}
        with TemporaryDirectory() as temp:
            path=Path(temp)/'winner.safetensors'
            with self.assertRaises(ValueError):
                study.export(path,banks['half'],replay=True)
            bank=study.export(path,banks['half'],replay=False)
            self.assertEqual(study.tensor_hashes(bank),study.tensor_hashes(banks['half']))
            with self.assertRaises(ValueError):
                study.export(path,banks['full'],replay=True)
        block=Mock()
        pipe=Mock()
        pipe.transformer.transformer_blocks=[block]
        with patch.object(study.stock,'load_public',return_value=pipe):
            live=study.Deployment(banks)
        for arm in ('full','zero','half','half'):
            live.activate(arm)
        self.assertEqual(block.m.loadDict.call_count,3)
        for arm,call in zip(('full','zero','half'),block.m.loadDict.call_args_list,strict=True):
            self.assertIs(call.args[0],banks[arm])
            self.assertIs(call.args[1],True)

    def test_binding_refuses_a_foreign_or_replaced_runtime(self):
        import nunchaku._C as extension
        import nunchaku.models.transformers.transformer_sana as wrapper
        with TemporaryDirectory() as d:
            root=Path(d)
            source=root/'isolated'
            output=root/'output'
            public=root/'public'
            ext=source/'nunchaku/_C.test.so'
            ext.parent.mkdir(parents=True)
            ext.write_bytes(b'synthetic patched build')
            model=source/'nunchaku/models/transformers/transformer_sana.py'
            model.parent.mkdir(parents=True)
            model.write_bytes(b'synthetic wrapper match')
            plan=dict(source_commit=study.COMMIT,target_sm='120a',source_sha256='source',setup_sha256='setup',
                      patch_sha256='patch',stock_physical='stock',packed_tensor_sha256={'zero':{},'half':{},'full':{}})
            build=dict(version='1.0.2',source_commit=study.COMMIT,sm='120a',nvcc='12.8.93',torch=str(torch.__version__),
                       extension=str(ext.relative_to(root)),extension_sha256=study.digest(ext),
                       transformer=str(model.relative_to(root)),transformer_sha256=study.digest(model),
                       source_sha256='source',setup_sha256='setup',patch_sha256='patch')
            study.freeze(output/'build.json',build)
            study.freeze(output/'design.json',plan)
            study.freeze(public/'execution.json',dict(wheel_files={'nunchaku/_C.original.so':'original',
                        'nunchaku/models/transformers/transformer_sana.py':study.digest(model)}))
            with patch.multiple(study,ROOT=root,SOURCE=source,OUT=output),patch.object(study.stock,'OUT',public), \
                 patch.object(extension,'__file__',str(ext)),patch.object(wrapper,'__file__',str(model)):
                binding=study.bind(plan)
                self.assertEqual(binding['build_sha256'],study.digest(output/'build.json'))
                with patch.object(extension,'__file__',str(root/'site-packages/_C.test.so')),self.assertRaises(ValueError):
                    study.bind(plan)
                ext.write_bytes(b'different binary')
                with self.assertRaises(ValueError):
                    study.bind(plan)

    def test_confirmation_distinguishes_external_clock_and_rebuilt_zero(self):
        for winner in ('zero','half'):
            with self.subTest(winner=winner), TemporaryDirectory() as tmp:
                root=Path(tmp)
                study_folder,stock_folder=root/'rebuilt',root/'stock'
                (study_folder/'confirm400').mkdir(parents=True)
                stock_folder.mkdir()
                for path in [study_folder/'selection.json',study_folder/'binding.json',study_folder/'confirm400/latency.json',stock_folder/'latency.json']:
                    path.write_text(path.name)
                rng=np.random.default_rng(511)
                real=rng.normal(size=(400,4)); zero=real+.2; fused=real+.5
                arms=list(dict.fromkeys(['zero',winner]))
                rows=[dict(id=str(i),category=str(i%10)) for i in range(400)]
                def measure(*args,**kwargs):
                    features={'reference':real,'zero':zero}
                    if winner!='zero':
                        features[winner]=real+.07
                    return features,dict(n=400,scores={'zero':study.study.fid_terms(zero,real)}),{a:1.2 for a in arms}
                with patch.multiple(study,ROOT=root,OUT=study_folder),patch.object(study.stock,'OUT',stock_folder), \
                     patch.object(study.stock,'checked_smoke',return_value='smoke-original'), \
                     patch.object(study.fold,'stock_bank',return_value=(fused,real,.55,'stock-verified')) as archived, \
                     patch.object(study,'measure',side_effect=measure) as native:
                    for verify in (False,True):
                        study.confirmation(rows,{},dict(stock_execution_sha256='s'),{},dict(physical={a:a for a in arms}),
                                           'patched-smoke',winner,verify=verify)
                    self.assertEqual(archived.call_args.args[-1],'smoke-original')
                    self.assertEqual(native.call_args.args[-1],'patched-smoke')
                    self.assertEqual(native.call_args.args[2],arms)
                    result=study.read(study_folder/'confirmation.json')
                    self.assertEqual(result['new_quality_images'],len(arms)*400)
                    self.assertNotEqual(result['rebuilt_timing']['source'],result['released_timing']['source'])
                    self.assertEqual(result['zero_and_selected_same'],winner=='zero')
                    self.assertIn('zero_minus_released',result['contrasts'])
                    self.assertEqual(len(result['contrasts']),1 if winner=='zero' else 3)


if __name__=='__main__':
    unittest.main()
