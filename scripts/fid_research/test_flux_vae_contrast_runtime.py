import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_file
import torch

import flux_vae_contrast as study
import flux_vae_contrast_physics as phys
import flux_vae_contrast_runtime as runtime


class PhysicalConvolutionTests(unittest.TestCase):
    def setUp(self):
        self.sandbox=tempfile.TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        self.dir=Path(self.sandbox.name)
        rng=torch.Generator().manual_seed(182)
        self.state={phys.WEIGHT:torch.randn((3,128,3,3),generator=rng).bfloat16(),
                    phys.BIAS:torch.tensor([.25,-.375,1.0]).bfloat16()}
        self.original=self.dir/'original.safetensors'
        save_file(self.state,str(self.original))
        self.geometry=dict(scales={'stock':[1.,1.,1.],'teacher':[.98,.97,.95],'real':[.88,.87,.86]},
                           center=[-.1,.12,-.3])
        self.sources=phys.endpoints(self.original,self.geometry)
        self.paths={k:self.dir/(k+'.safetensors') for k in self.sources}
        self.spec={}
        for name,state in self.sources.items():
            phys.persist(self.paths[name],state)
            self.spec[name]={'tensors':phys.tensors_sha(state)}
        self.conv=torch.nn.Conv2d(128,3,3,padding=1,dtype=torch.bfloat16)
        self.conv.load_state_dict({'weight':self.state[phys.WEIGHT],'bias':self.state[phys.BIAS]})
        self.vae=SimpleNamespace(decoder=SimpleNamespace(conv_out=self.conv))

    def test_folding_is_single_bf16_round_with_analytic_center(self):
        source=self.state[phys.WEIGHT].float().numpy()
        scales=np.array(self.geometry['scales']['teacher'])
        expected=torch.from_numpy(source*scales[:,None,None,None]).bfloat16()
        bias=torch.from_numpy(scales*self.state[phys.BIAS].double().numpy()+(1-scales)*np.array(self.geometry['center'])).bfloat16()
        self.assertTrue(torch.equal(expected,self.sources['teacher'][phys.WEIGHT]))
        self.assertTrue(torch.equal(bias,self.sources['teacher'][phys.BIAS]))
        state_ids=[self.spec[k]['tensors'] for k in self.sources]
        self.assertEqual(len(set(json.dumps(v,sort_keys=True) for v in state_ids)),3)
        wrong=self.sources['teacher'].copy()
        wrong[phys.BIAS]=wrong[phys.BIAS]+1
        with self.assertRaisesRegex(ValueError,'Stored physical'):
            phys.persist(self.paths['teacher'],wrong)

    def test_switches_preserve_layout_restore_stock_and_undo_failed_check(self):
        installer=phys.DecoderWeights(self.vae,self.paths,self.spec)
        address=(self.conv.weight.data_ptr(),self.conv.bias.data_ptr())
        installer.activate('teacher')
        self.assertEqual(phys.tensors_sha(phys.conv_state(self.conv)),self.spec['teacher']['tensors'])
        with patch.object(torch,'equal',return_value=False):
            with self.assertRaisesRegex(ValueError,'readback'):
                installer.activate('real')
        self.assertEqual(installer.current,'teacher')
        self.assertEqual(phys.tensors_sha(phys.conv_state(self.conv)),self.spec['teacher']['tensors'])
        installer.activate('stock')
        self.assertEqual(phys.tensors_sha(phys.conv_state(self.conv)),self.spec['stock']['tensors'])
        self.assertEqual(address,(self.conv.weight.data_ptr(),self.conv.bias.data_ptr()))
        self.assertEqual(self.conv.weight.dtype,torch.bfloat16)

    def test_broken_source_or_geometry_rejected_without_overwriting_decoder(self):
        self.spec['teacher']['tensors'][phys.BIAS]='bad'
        with self.assertRaisesRegex(ValueError,'persisted'):
            phys.DecoderWeights(self.vae,self.paths,self.spec)
        self.assertEqual(phys.tensors_sha(phys.conv_state(self.conv)),self.spec['stock']['tensors'])
        self.vae.decoder.conv_out=torch.nn.Conv2d(16,3,3,padding=1)
        with self.assertRaisesRegex(ValueError,'geometry'):
            phys.DecoderWeights(self.vae,self.paths,self.spec)


class ReplayTests(unittest.TestCase):
    def test_capture_full_decoder_input_and_unregister_hook_on_exception(self):
        decoder=torch.nn.Identity()
        vae=SimpleNamespace(decoder=decoder,post_quant_conv=None,use_tiling=False,use_slicing=False)
        z=torch.arange(16*128*128).reshape(1,128,128,16).to(torch.bfloat16).permute(0,3,1,2)
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            with phys.capture_vae_input(vae) as captured:
                decoder(z)
                raise RuntimeError('interrupted')
        self.assertFalse(decoder._forward_pre_hooks)
        self.assertEqual(captured[0][1],list(z.stride()))
        self.assertTrue(torch.equal(captured[0][0],z))
        self.assertTrue(captured[0][0].is_contiguous())

    def test_standalone_decode_preserves_memory_layout_and_value_through_file(self):
        class Vae(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param=torch.nn.Parameter(torch.tensor(1.,dtype=torch.bfloat16))
            def decode(self,x,return_dict=False):
                self.seen=x.clone(memory_format=torch.preserve_format)
                return (x[:,:3],)
        z=torch.arange(16*128*128).reshape(1,128,128,16).to(torch.bfloat16).permute(0,3,1,2)
        dummy=SimpleNamespace(vae=Vae(),image_processor=SimpleNamespace(
                  postprocess=lambda out,output_type:[Image.new('RGB',(1024,1024))]))
        with tempfile.TemporaryDirectory() as directory, patch.object(study,'ROOT',Path(directory)):
            p=Path(directory)
            restored,rec=runtime.write_latent(p,{'filename':'example'},z.contiguous())
            self.assertEqual(study.digest(p/rec['path']),rec['sha256'])
            phys.replay(dummy,restored,list(z.stride()))
            self.assertTrue(torch.equal(z,dummy.vae.seen))
            self.assertEqual(z.stride(),dummy.vae.seen.stride())

    def test_fit_rejects_stock_rgb_mismatch_and_restores_stock(self):
        from contextlib import contextmanager
        @contextmanager
        def captured(vae):
            yield [('latent','stride')]
        calls=[]
        live=SimpleNamespace(pipe=SimpleNamespace(vae=object()),
                             decoder=SimpleNamespace(activate=calls.append),
                             image=lambda row:Image.new('RGB',(1024,1024),'white'))
        with patch.object(runtime,'capture_vae_input',captured),patch.object(runtime,'write_latent',return_value=(0,{})), \
             patch.object(runtime,'replay',return_value=Image.new('RGB',(1024,1024),'black')):
            with self.assertRaisesRegex(ValueError,'same realized ordinary trajectory'):
                runtime.render_row(live,None,{},['stock','teacher','real'],study.ROLE,'fit')
        self.assertEqual(calls,['stock','stock','stock'])

    def test_interrupted_ordinary_row_resumes_and_reuses_only_the_complete_signed_pair(self):
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as directory, ExitStack() as ctx:
            root=Path(directory)
            out=root/'result'
            row=dict(id='mjhq:id',seed=10,filename='one')
            study.save(out/'selection.json',dict(winner='teacher'))
            emb=root/'test.pt'
            emb.write_bytes(b'cache')
            spec=dict(conditions={'holdout':[dict(id=row['id'],seed=10,embedding=study.digest(emb))]},
                      physics={k:dict(identity=k) for k in ('stock','teacher')})
            study.save(out/'protocol.json',spec)
            proto=study.digest(out/'protocol.json')
            for module,name,replacement in [(runtime,'OUT',out),(runtime,'ROOT',root),(study,'ROOT',root),
                                           (study,'OUT',out),(study,'register',lambda:proto),
                                           (study,'rows',lambda stage:[row]),(study,'emb_path',lambda r:emb),
                                           (runtime,'selection',lambda s:'teacher')]:
                ctx.enter_context(patch.object(module,name,replacement))
            created=[]
            generated=[]
            def make_live(precision,spec):
                created.append(precision)
                def render(r):
                    generated.append(r['id'])
                    if len(generated)==2:
                        raise RuntimeError('interrupted second image')
                    return Image.new('RGB',(1024,1024),color=(42,33,len(generated)))
                return SimpleNamespace(decoder=SimpleNamespace(activate=lambda k:None),image=render)
            def stamp(folder,run):
                ident=str(len(created))
                study.save(folder/'sessions'/(ident+'.json'),dict(run=run,capability=[12,0],
                           generator_tf32={'matmul':False,'cudnn':True}))
                return ident
            ctx.enter_context(patch.object(runtime,'Live',side_effect=make_live))
            ctx.enter_context(patch.object(runtime,'live_session',side_effect=stamp))
            folder=runtime.base('holdout','native')
            with self.assertRaisesRegex(RuntimeError,'interrupted second'):
                runtime.generation('holdout','native')
            self.assertFalse((folder/'rows/one.json').exists())
            runtime.generation('holdout','native')
            self.assertTrue((folder/'generated.json').exists())
            self.assertEqual(len(generated),4)
            runtime.generation('holdout','native')
            self.assertEqual(len(generated),4)
            self.assertEqual(created,['native','native'])
            (folder/'images/native_selected/one.png').write_bytes(b'damaged after scoring')
            with self.assertRaisesRegex(ValueError,'Changed measured PNG'):
                runtime.generation('holdout','native')

    def test_two_precision_order_and_labels_match_the_scoring_contract(self):
        for precision in ('native','bf16'):
            labels=runtime.role_labels('holdout',precision,'real')
            self.assertEqual(labels,{'stock':precision+'_stock','real':precision+'_selected'})
            self.assertEqual(runtime.label_order('holdout',labels,0),['stock','real'])
            self.assertEqual(runtime.label_order('holdout',labels,1),['real','stock'])
            with self.assertRaisesRegex(ValueError,'Stock closed'):
                runtime.role_labels('holdout',precision,'stock')
        self.assertEqual(set(study.ROLE.values()),{'stock','teacher','real_corrected'})


if __name__=='__main__':
    unittest.main()
