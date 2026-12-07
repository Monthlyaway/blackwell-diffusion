"""CPU contracts for the installed Lite attention, wide GEMM invocation and restart integrity."""
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase, main
from unittest.mock import patch

import torch
if version('diffusers') != '0.44.0.dev0':
    raise SkipTest('Graph tests use installed native Lite environment')

import flux_lite_fused_driver as driver
import flux_lite_fused_graph as graph
from flux_lite_fused_layout import INPUTS, OUTPUTS, join_output, wordsha

N = 128


def fixture():
    mods = [graph.shared.native.SVDQW4A4Linear(N, N, rank=16, precision='nvfp4', group_size=16).eval() for _ in range(3)]
    for i, m in enumerate(mods):
        m.proj_down.fill_(1)
        m.smooth_factor.fill_(1)
        m.proj_up.fill_(i+1)
        m.qweight.fill_(i+2)
        m.wscales.fill_(i+1)
        m.bias.fill_(i*2)
        m.wcscales.fill_(i+1)
    packed = {k:join_output(k, [getattr(m,k) for m in mods]) for k in OUTPUTS}
    row = dict(eligible=True, common={k:[wordsha(getattr(m,k)) for m in mods] for k in INPUTS},
               packed_sha256={k:wordsha(v) for k,v in packed.items()}, wide_shapes={k:list(v.shape) for k,v in packed.items()})
    return mods, row


@contextmanager
def ops():
    count = []
    def pack(x, codes, scales, down, rank, smooth, glu, fp4):
        assert not glu and fp4
        count.append('quantize')
        codes.zero_()
        codes[:len(x),0] = x[:,0].clamp(0,127).byte()
        rank.zero_()
        rank[:len(x)] = x[:,1:2].float()*down[0,0].float()
        scales.fill_(1)
    def gemm(codes, weight, out, ascales, ws, rank, up, bias, unsigned, lr, fp4, wt, wc):
        assert not unsigned and fp4 and lr == [1.]
        count.append('gemm')
        # Sentinel per-sibling tile constants. Flat physical tiles place the full N=128 fixture together.
        scale = ws.reshape(-1, (N//16)*N).float()[:,0].repeat_interleave(N)
        score = codes[:len(out), :1].float()*(weight[:,0].float()*scale*wt.float()*wc.float())
        out.copy_((score + rank[:len(out), :1]*up[:,0].float() + bias.float()).bfloat16())
    with patch.object(graph.shared.native, 'ops', SimpleNamespace(quantize_w4a4_act_fuse_lora=pack)), patch.object(
            graph.shared.native, '_gemm_w4a4', gemm):
        yield count


class WideTests(TestCase):
    def test_one_gemm_split_and_noncontiguous_inputs(self):
        mods,row = fixture()
        wide = graph.fused_layer(mods,row)
        for n in (1,255,257):
            x = torch.randn(N,n).T.bfloat16().unsqueeze(0)
            with ops() as calls:
                values = graph.project_triple(x, (mods,wide))
                self.assertEqual(calls, ['quantize','gemm'])
                expected = graph.project_triple(x, (mods,None))
                self.assertEqual(calls[2:], ['quantize','gemm','gemm','gemm'])
                for a,b in zip(values,expected,strict=True):
                    self.assertTrue(torch.equal(a,b))
                self.assertEqual(len({v.untyped_storage().data_ptr() for v in values}),1)

    def test_mismatched_scalar_or_output_hash(self):
        mods,row = fixture()
        mods[1].wtscale.fill_(3)
        with self.assertRaisesRegex(ValueError, 'deployed wtscale'):
            graph.fused_layer(mods,row)
        row['common']['wtscale'][1] = wordsha(mods[1].wtscale)
        with self.assertRaisesRegex(ValueError, 'Incompatible shared'):
            graph.fused_layer(mods,row)
        row['eligible'] = False
        self.assertIsNone(graph.fused_layer(mods,row))
        mods,row = fixture()
        mods[2].bias.fill_(97)
        with self.assertRaisesRegex(ValueError, 'wide parameter bias'):
            graph.fused_layer(mods,row)

    def test_real_processor_projection_strides_in_text_and_joint_paths(self):
        for dual in (False, True):
            attn = graph.shared.flux.FluxAttention(query_dim=N, heads=2, dim_head=N//2, bias=True,
                                    added_kv_proj_dim=N if dual else None).to(torch.bfloat16).eval()
            attn._wide_qkv = {}
            groups = [('to_q','to_k','to_v')]
            if dual:
                groups.append(('add_q_proj','add_k_proj','add_v_proj'))
            for names in groups:
                layers,row = fixture()
                for n,m in zip(names,layers,strict=True):
                    setattr(attn,n,m)
                attn._wide_qkv[names[0]] = layers,graph.fused_layer(layers,row)
            x = torch.randn(1,9,N).bfloat16()
            y = torch.randn(1,3,N).bfloat16() if dual else None
            with ops() as calls:
                separate = attn(x,y)
                calls.clear()
                attn.set_processor(graph.processor_type()())
                fused = attn(x,y)
                self.assertEqual(calls,['quantize','gemm']*(2 if dual else 1))
            if dual:
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(separate,fused,strict=True)))
            else:
                self.assertTrue(torch.equal(separate,fused))
            self.assertIs(graph.processor_type().__call__.__code__,graph.shared.flux.FluxAttnProcessor.__call__.__code__)

    def test_resume_rows_require_identical_png(self):
        from PIL import Image
        with TemporaryDirectory(dir=driver.ROOT) as t:
            tmp = Path(t)
            row = dict(filename='z',id='s',seed=1)
            with patch.object(driver,'LOCAL',tmp/'images'), patch.object(driver,'OUT',tmp/'results'), patch.object(
                driver.public,'image',return_value=Image.new('RGB',(4,4))), patch.object(
                driver.public,'schedule',return_value=driver.SCHEDULE):
                driver.render('holdout',None,[row],{'selection':'abc'}, {})
                driver.render('holdout',None,[row],{'selection':'abc'}, {})
                (tmp/'images/holdout/fused/z.png').write_bytes(b'different')
                with self.assertRaisesRegex(ValueError, 'Foreign physical PNG'):
                    driver.render('holdout',None,[row],{'selection':'abc'}, {})


if __name__ == '__main__':
    main()
