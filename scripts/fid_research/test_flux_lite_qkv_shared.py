"""CPU regressions in the actual isolated Lite environment. Kernel arithmetic is mocked."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest, TestCase, main
from importlib.metadata import version
from unittest.mock import patch

import torch
if version('diffusers') != '0.44.0.dev0' or version('torch') != '2.11.0+cu128':
    raise SkipTest('Native QKV graph tests use the isolated Lite environment')

import flux_lite_qkv_shared as graph


def layers():
    mods=[graph.native.SVDQW4A4Linear(16,16,rank=16,precision='nvfp4',group_size=16).eval() for _ in range(3)]
    for i,m in enumerate(mods):
        m.proj_down.fill_(1)
        m.proj_up.fill_(i+1)
        m.smooth_factor.fill_(1)
        m.bias.fill_(i)
        m.qweight.fill_(i+1)
        m.wscales.fill_(1)
    return mods


@contextmanager
def native_fixture():
    packs=[]; products=[]
    def pack(x,out,scales,down,rank,smooth,glu,fp4):
        assert glu is False and fp4 is True
        assert out.dtype==torch.uint8 and scales.dtype==torch.float8_e4m3fn and rank.dtype==torch.float32
        n,w=x.shape
        assert out.shape==(((n+255)//256)*256,w//2) and scales.shape==(w//16,len(out))
        out.zero_(); scales.fill_(1); rank.zero_()
        out[:n,0]=x[:,0].clamp(0,255).byte()
        rank[:n].copy_((x.float()*smooth.float())@down.float())
        packs.append((out,scales,rank))
    def gemm(codes,weight,out,scales,ws,rank,up,bias,unsigned,lr,fp4,wt,wc):
        assert not unsigned and fp4 and lr==[1.]
        prod=rank[:len(out)]@up.float().T
        prod+=codes[:len(out),:1].float()*float(weight[0,0])
        out.copy_(prod*ws.float().mean()*wt.float()*wc.float()+bias.float())
        products.append((codes,scales,rank))
    with patch.object(graph.native,'ops',SimpleNamespace(quantize_w4a4_act_fuse_lora=pack)), patch.object(
            graph.native,'_gemm_w4a4',gemm):
        yield packs,products


class SharedGraphs(TestCase):
    def test_same_values_and_local_shared_buffers(self):
        mods=layers()
        for n in (1,256,257):
            x=torch.randn(16,n).T.unsqueeze(0).bfloat16()
            with native_fixture() as (packs,products):
                actual=graph.trio(x,*mods)
                self.assertEqual(len(packs),1)
                self.assertEqual(len(products),3)
                self.assertTrue(all(all(aa is bb for aa,bb in zip(packs[0],p)) for p in products))
                expected=tuple(m(x) for m in mods)
                self.assertEqual(len(packs),4)
                for a,b in zip(actual,expected,strict=True):
                    self.assertTrue(torch.equal(a,b))
                fresh=graph.trio(x.flip(1),*mods)
                self.assertIsNot(packs[0][0],packs[-1][0])
                self.assertTrue(torch.equal(fresh[0],actual[0].flip(1)))

    def test_actual_dispatcher_schema_trace_and_shared_buffers_on_cpu(self):
        import flux_lite_qkv_smoke as probe
        namespace=graph.native.ops.gemm_w4a4.default._schema.name.split('::')[0]
        mods=layers()
        attn=SimpleNamespace(**dict(zip(('to_q','to_k','to_v'),mods,strict=True)))
        model=SimpleNamespace(get_submodule=lambda name:attn)
        rows=dict(groups=[dict(attn='transformer_blocks.0.attn',names=['to_q','to_k','to_v'])])
        def quant(x,out,scales,down,rank,smooth,glu,fp4):
            out.zero_(); scales.fill_(1); rank.zero_()
        def gemm(*args):
            args[2].zero_()
        lib=torch.library.Library(namespace,'IMPL','CPU')
        self.addCleanup(lib._destroy)
        with patch.object(probe,'read',return_value=rows):
            lib.impl('quantize_w4a4_act_fuse_lora',quant)
            lib.impl('gemm_w4a4',gemm)
            x=torch.ones(1,3,16,dtype=torch.bfloat16)
            for shared in (False,True):
                trace=probe.NativeTrace(model,shared,not shared)
                with trace,torch.inference_mode():
                    if shared:
                        graph.trio(x,*mods)
                    else:
                        [m(x) for m in mods]
                self.assertEqual(trace.count['quantize_w4a4_act_fuse_lora'],1 if shared else 3)
                self.assertEqual(trace.count['gemm_w4a4'],3)
                self.assertEqual(len(trace.captured),0 if shared else 3)
                self.assertEqual(trace.first,{})

    def test_clock_images_are_scored_once_and_resume_without_new_renders(self):
        from PIL import Image
        import flux_lite_qkv_driver as driver
        rows=[dict(id=f'r{i}',filename=f'f{i}',seed=i) for i in range(14)]
        schedule=dict(timesteps=[1000.,750.,500.,250.],sigmas=[1.,.75,.5,.25,0.])
        pipes=dict(separate='separate',shared='shared')
        roots=dict(protocol='fixture',implementation='fixture',smoke='fixture')
        def image(arm,row):
            return Image.new('RGB',(2,2),(row['seed'],int(arm=='shared'),0))
        with TemporaryDirectory() as folder, ExitStack() as stack:
            root=Path(folder)
            for obj,key,v in ((driver,'OUT',root/'results'),(driver,'LOCAL',root/'artifacts'),(driver,'ROOT',root),
                              (driver.public,'ROOT',root),(driver,'controls',lambda:None),
                              (torch.cuda,'synchronize',lambda:None),(driver.public,'schedule',lambda p:schedule)):
                stack.enter_context(patch.object(obj,key,v))
            calls=stack.enter_context(patch.object(driver.public,'image',side_effect=image))
            driver.time_both(pipes,rows[:13],roots,{})
            self.assertEqual(calls.call_count,26)
            driver.render('train',pipes,rows,roots,{})
            driver.time_both(pipes,rows[:13],roots,{})
            driver.render('train',pipes,rows,roots,{})
            self.assertEqual(calls.call_count,28)
            clock=driver.read(driver.OUT/'latency.json')
            report=driver.read(driver.OUT/'train/render.json')
            self.assertEqual(clock['quality_pngs']['shared'],report['arms']['shared'][:13])
            self.assertEqual(len(clock['seconds']['separate']),10)
            (driver.LOCAL/'train/shared/f4.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Foreign physical PNG'):
                driver.render('train',pipes,rows,roots,{})

    def test_parallel_triples_do_not_share_state(self):
        mods=layers()
        xs=[torch.full((1,3,16),k+1,dtype=torch.bfloat16) for k in range(4)]
        with native_fixture() as (packs,_), ThreadPoolExecutor(4) as pool:
            ys=list(pool.map(lambda x:graph.trio(x,*mods),xs))
            self.assertEqual(len({p[0].data_ptr() for p in packs}),4)
            for x,y in zip(xs,ys,strict=True):
                self.assertTrue(torch.equal(y[2],mods[2](x)))

    def test_fork_reuses_actual_installed_processor_and_all_parameters(self):
        from diffusers import FluxTransformer2DModel
        with torch.device('meta'):
            model=FluxTransformer2DModel(num_layers=19,num_single_layers=38).eval()
        fork=graph.fork_transformer(model)
        self.assertEqual(len(list(model.parameters())),len(list(fork.parameters())))
        ftype=type(fork.transformer_blocks[0].attn.processor)
        self.assertIs(ftype.__call__.__code__,graph.flux.FluxAttnProcessor.__call__.__code__)
        self.assertIs(ftype.__call__.__globals__['_get_qkv_projections'],graph.shared_projections)
        for b,c in zip([*model.transformer_blocks,*model.single_transformer_blocks],
                       [*fork.transformer_blocks,*fork.single_transformer_blocks],strict=True):
            self.assertIsNot(b,c)
            self.assertIsNot(b.attn,c.attn)
            self.assertIs(type(b.attn.processor),graph.flux.FluxAttnProcessor)
            self.assertIs(type(c.attn.processor),ftype)
            self.assertIs(b.attn.to_v,c.attn.to_v)
        self.assertIs(graph.flux.FluxAttnProcessor.__call__.__globals__['_get_qkv_projections'],graph.flux._get_qkv_projections)

    def test_joint_and_added_cpu_processor_outputs(self):
        for text in (False,True):
            attn=graph.flux.FluxAttention(query_dim=16,heads=1,dim_head=16,bias=True,
                                         added_kv_proj_dim=16 if text else None).to(torch.bfloat16).eval()
            for n,m in zip(('to_q','to_k','to_v'),layers(),strict=True):
                setattr(attn,n,m)
            if text:
                for n,m in zip(('add_q_proj','add_k_proj','add_v_proj'),layers(),strict=True):
                    setattr(attn,n,m)
            x=torch.randn(1,5,16).bfloat16()
            y=torch.randn(1,2,16).bfloat16() if text else None
            with native_fixture() as (packs,_):
                original=attn(x,y)
                self.assertEqual(len(packs),6 if text else 3)
                attn.set_processor(graph.shared_processor_type()())
                shared=attn(x,y)
                self.assertEqual(len(packs),8 if text else 4)
                if text:
                    self.assertTrue(all(torch.equal(a,b) for a,b in zip(original,shared,strict=True)))
                else:
                    self.assertTrue(torch.equal(original,shared))


if __name__=='__main__':
    main()
