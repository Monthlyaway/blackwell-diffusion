"""Validate masked CFG fitting, native-hidden byte order, hook contracts and frozen weights on CPU."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from PIL import Image
import torch
from torch import nn

import pixart_text_kv_calibrate as study
from pixart_last_step_fit import read,sha_tensor
from pixart_terminal_gradient import digest,record
from pixart_terminal_up import pack_up


class ToyNative:
    precision='nvfp4'

    def __init__(self,up):
        self.proj_up=pack_up(up)
        self.order=study.analytic_offsets().long()
        self.packer=NunchakuWeightPacker(4)

    def quantize(self,x):
        h=torch.zeros((768,32))
        h[:600]=x[:,:32]
        packed=h.reshape(-1,8192)[:,self.order.argsort()].reshape_as(h)
        return x,None,packed

    def forward_quant(self,x,_s,h,output):
        u=self.packer.unpack_lowrank_weight(self.proj_up,down=False)
        hidden=study.unpack_hidden(h,self.order)[:600].bfloat16()
        output.copy_(x+(hidden@u.T))
        return output


class ToyLayer:
    physical_in=physical_out=1152
    rank=physical_rank=32
    outer='unit'
    last_execution='native_nvfp4_baseline'

    def __init__(self,w):
        self.native=ToyNative(w)

    def __call__(self,x):
        q,s,h=self.native.quantize(x.view(-1,1152))
        return self.native.forward_quant(q,s,h,output=torch.empty_like(q)).view_as(x)


class SimAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_k=nn.Identity()
        self.to_v=nn.Identity()

    def forward(self,context,encoder_hidden_states,attention_mask):
        self.to_k(encoder_hidden_states)
        self.to_v(encoder_hidden_states)


class SimTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks=nn.ModuleList(nn.ModuleDict(dict(attn2=SimAttention())) for _ in range(28))
        self.caption_projection=nn.Identity()

    def forward(self,encoder_hidden_states,encoder_attention_mask):
        x=self.caption_projection(encoder_hidden_states)
        bias=((1-encoder_attention_mask.to(x.dtype))*-10000).unsqueeze(1)
        for block in self.transformer_blocks:
            block.attn2(None,encoder_hidden_states=x,attention_mask=bias)


class TestTextKV(unittest.TestCase):
    def test_real_registered_populations(self):
        plan=read(study.OUT/'protocol.json')
        a,b=[read(study.OUT/(k+'_manifest.json')) for k in ('fit','diagnostic')]
        self.assertEqual((len(a),len(b),len(plan['layer_names'])),(250,60,56))
        self.assertFalse({r['id'] for r in a}&{r['id'] for r in b})
        for r in (a[0],b[0]):
            e,m=study.embedding(r,plan['encoder_sha256'])
            self.assertEqual(tuple(e.shape),(2,300,4096))
            self.assertEqual(m.shape[0],2)
            self.assertEqual(digest(study.cache_path(r)),plan['embedding_hashes'][r['id']])

    def test_reconstruction_and_masked_native_replay(self):
        torch.manual_seed(38)
        original=torch.zeros(1152,32,dtype=torch.bfloat16)
        ideal=(torch.randn(1152,32)*.04).bfloat16()
        layer=ToyLayer(original)
        def teacher(x):
            return x+(x[:,:,:32]@ideal.T)
        rows=[]
        for n in (19,31,13):
            x=torch.randn(2,300,1152).bfloat16()
            mask=torch.zeros(2,300,dtype=torch.bool)
            mask[0,:1]=True
            mask[1,:n]=True
            rows.append((x,study.token_weights(mask)))
        g,c,orig_err=study.replay_layer(layer,teacher,rows,original)
        prop,lam=study.solve_update(g,c,original)
        self.assertAlmostEqual(lam,.05*g.trace().item()/32)
        self.assertTrue(torch.equal(prop,(torch.linalg.solve(g+lam*torch.eye(32,dtype=torch.double),c.T).T).bfloat16()))
        # Perturb only padding; it must be replayed normally but contribute zero loss or moments.
        altered=[(x.masked_fill(w[:,:,None]==0,123.),w) for x,w in rows]
        gg,cc,_=study.replay_layer(layer,teacher,altered,original)
        self.assertTrue(torch.equal(g,gg) and torch.equal(c,cc))
        _,_,errs=study.replay_layer(layer,teacher,rows,original,prop)
        self.assertTrue(torch.equal(errs[0],orig_err[0]))
        self.assertLess(errs[1].sum().item(),errs[0].sum().item()*.05)
        self.assertTrue(torch.equal(pack_up(original),layer.native.proj_up))
        self.assertEqual(study.branch_mse(torch.tensor([1.,3.])),dict(mean=4.,negative=2.,positive=6.))
        with self.assertRaises(ValueError):
            study.token_weights(torch.tensor([[0,0],[1,0]]))

    def test_correct_and_swapped_live_cfg_inputs(self):
        pipe=SimpleNamespace(transformer=SimTransformer())
        # Distinct branch data and valid token counts detect both mask and tensor reordering.
        em=torch.stack([torch.zeros(300,1152),torch.ones(300,1152)]).bfloat16()
        mask=torch.zeros(2,300,dtype=torch.int64)
        mask[0,0]=mask[1,:3]=1
        def render(_p,_m,_row,_sz,steps):
            for _ in range(steps):
                pipe.transformer(encoder_hidden_states=em,encoder_attention_mask=mask)
            return Image.new('RGB',(1024,1024))
        with patch.object(study,'embedding',return_value=(em,mask)),patch.object(study,'generate_one',side_effect=render):
            evidence=study.capture_contract(pipe,dict(id='example',seed=7),'encoder',device='cpu')
        self.assertEqual(set(evidence['calls'].values()),{20})
        self.assertEqual(len(evidence['calls']),85)
        def swapped(*args):
            pipe.transformer(encoder_hidden_states=em.flip(0),encoder_attention_mask=mask)
        with patch.object(study,'embedding',return_value=(em,mask)),patch.object(study,'generate_one',side_effect=swapped):
            with self.assertRaisesRegex(ValueError,'input embeddings'):
                study.capture_contract(pipe,dict(id='example',seed=7),'encoder',device='cpu')
        self.assertFalse(pipe.transformer._forward_pre_hooks)

    def test_exported_tensor_keys_hashes_and_recovery(self):
        layer='transformer_blocks.0.attn2.to_k'
        with TemporaryDirectory() as temp, ExitStack() as ctx:
            root=Path(temp)
            ctx.enter_context(patch.object(study,'OUT',root))
            ctx.enter_context(patch.object(study,'LAYERS',(layer,)))
            orig=torch.zeros(1152,32,dtype=torch.bfloat16)
            new=orig+1
            path=root/'weights.safetensors'
            path.write_bytes(b'uncommitted-partial-weight-file')
            study.save_weights(path,{layer+'.original_up':orig,layer+'.proposed_up':new})
            record(root/'protocol.json',{})
            lock=dict(protocol_sha256=digest(root/'protocol.json'),weights_sha256=digest(path),
                      layers={layer:dict(original_sha256=sha_tensor(orig),proposed_sha256=sha_tensor(new))})
            record(root/'fit.json',lock)
            pair=study.load_calibration()[layer]
            self.assertTrue(torch.equal(pair[0],orig) and torch.equal(pair[1],new))
            lock['layers'][layer]['proposed_sha256']='wrong'
            record(root/'fit.json',lock)
            with self.assertRaisesRegex(ValueError,'Invalid frozen'):
                study.load_calibration()


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
