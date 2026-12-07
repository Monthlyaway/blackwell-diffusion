"""CPU tests of native rank32 quantize buffer layout, stream ownership and the opt-in interface."""
from contextlib import ExitStack, contextmanager
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from blackwell_quant.research import lattice_down as wrapper


class EmulatedDeviceTensor(torch.Tensor):
    """Real CPU storage and strides, with a synthetic device tag solely for the mocked foreign launch."""
    @staticmethod
    def __new__(cls, host, device_index=1):
        return torch.Tensor._make_subclass(cls,host,False)

    def __init__(self,host,device_index=1):
        self.device_index=device_index
        self.records=[]

    @property
    def device(self):
        return torch.device('cuda',self.device_index)

    def record_stream(self,stream):
        self.records.append(stream)


class LaunchTests(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.host_empty=torch.empty
        self.device=torch.device('cuda',1)
        self.stream=SimpleNamespace(cuda_stream=0x12345)
        self.current=[]
        self.allocations=[]
        self.capability=stack.enter_context(patch.object(torch.cuda,'get_device_capability',return_value=(12,0)))
        self.stream_query=stack.enter_context(patch.object(torch.cuda,'current_stream',return_value=self.stream))
        self.launch=Mock(return_value=0)
        self.load=stack.enter_context(patch.object(wrapper,'_load_kernel',return_value=self.launch))
        @contextmanager
        def use(device):
            self.current.append(device)
            try:
                yield
            finally:
                self.current.pop()
        stack.enter_context(patch.object(torch.cuda,'device',side_effect=use))
        stack.enter_context(patch.object(torch.cuda,'synchronize',side_effect=AssertionError('unexpected synchronize')))
        stack.enter_context(patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('CUDA initialized in CPU test')))
        def alloc(shape,*,dtype,device):
            self.allocations.append((shape,dtype,device))
            return self.tensor(shape,dtype)
        stack.enter_context(patch.object(torch,'empty',side_effect=alloc))
        self.x=self.tensor((257,132),torch.bfloat16)
        self.down=self.tensor((256,32),torch.bfloat16)
        self.up=self.tensor((128,32),torch.bfloat16)
        self.smooth=self.tensor((256,),torch.bfloat16)

    def tensor(self,shape,dtype,*,offset=0,device_index=1):
        n=1
        for dim in shape:
            n*=dim
        storage=self.host_empty(n+offset,dtype=dtype)
        return EmulatedDeviceTensor(storage[offset:].reshape(shape),device_index)

    def test_partial_input_tiles_allocate_packed_native_layout_and_forward_stream(self):
        captured=[]
        def called(*args):
            captured.append((list(self.current),args))
            return 0
        self.launch.side_effect=called
        y,scales,act=wrapper.quantize_lattice_down(self.x,self.down,self.smooth,lattice=True,matched_up=self.up)
        self.assertEqual(self.allocations,[((512,128),torch.uint8,self.device),
                                          ((16,512),torch.float8_e4m3fn,self.device),((512,32),torch.float32,self.device)])
        ptrs=[p.data_ptr() for p in (self.x,y,scales,self.down,act,self.smooth)]
        self.assertEqual(captured,[([self.device],(*ptrs,257,132,512,256,1,self.stream.cuda_stream))])
        self.assertEqual(self.current,[])
        self.stream_query.assert_called_once_with(self.device)
        for tensor in (self.x,self.down,self.smooth,y,scales,act):self.assertEqual(tensor.records,[self.stream])

    def test_plain_mode_uses_optional_null_smooth_and_reuses_outputs(self):
        y=self.tensor((512,128),torch.uint8,offset=16)
        scales=self.tensor((16,512),torch.float8_e4m3fn,offset=4)
        act=self.tensor((512,32),torch.float32,offset=1)
        self.stream.cuda_stream=0
        out=wrapper.quantize_lattice_down(self.x,self.down,output=y,oscales=scales,lora_act=act)
        for a,b in zip(out,(y,scales,act),strict=True):self.assertIs(a,b)
        self.assertEqual(self.allocations,[])
        self.assertEqual(self.launch.call_args.args[5:],(None,257,132,512,256,0,0))

    def test_aliased_output_is_rejected_but_disjoint_slices_of_same_storage_work(self):
        shared=self.host_empty(512*128+16*512,dtype=torch.uint8)
        output=EmulatedDeviceTensor(shared[:512*128].view(512,128))
        def scales_from(data):
            return EmulatedDeviceTensor(data.view(torch.float8_e4m3fn).view(16,512))
        with self.assertRaisesRegex(ValueError,'overlaps'):
            wrapper.quantize_lattice_down(self.x,self.down,output=output,oscales=scales_from(shared[:16*512]))
        self.launch.assert_not_called()
        out=wrapper.quantize_lattice_down(self.x,self.down,output=output,oscales=scales_from(shared[512*128:]))
        self.assertIs(out[0],output)
        self.launch.assert_called_once()

    def test_incompatible_dtype_device_stride_alignment_shape_or_gauge_do_not_launch(self):
        column_major=self.host_empty((132,257),dtype=torch.bfloat16).T
        neg_view=torch._neg_view(self.host_empty((257,132),dtype=torch.bfloat16))
        cases=[
            ({'x':EmulatedDeviceTensor(column_major)},'layout'),
            ({'x':EmulatedDeviceTensor(neg_view)},'layout'),
            ({'x':self.tensor((257,132),torch.bfloat16,offset=1)},'alignment'),
            ({'x':self.tensor((257,130),torch.bfloat16)},'divisible'),
            ({'x':self.tensor((257,132),torch.float16)},'torch.bfloat16'),
            ({'lora_down':self.tensor((256,16),torch.bfloat16)},'layout'),
            ({'lora_down':self.tensor((256,32),torch.bfloat16,offset=4)},'alignment'),
            ({'smooth':self.tensor((256,),torch.bfloat16,device_index=0)},'cuda:1'),
            ({'smooth':self.tensor((132,),torch.bfloat16)},'layout'),
            ({'lattice':True},'matched_up'),
            ({'lattice':True,'matched_up':self.tensor((128,16),torch.bfloat16)},'layout'),
            ({'output':self.tensor((512,128),torch.uint8,offset=8)},'alignment'),
            ({'oscales':self.tensor((16,512),torch.float8_e4m3fn,offset=1)},'alignment'),
            ({'oscales':self.tensor((512,16),torch.float8_e4m3fn)},'layout'),
            ({'lora_act':self.tensor((257,32),torch.float32)},'layout'),
        ]
        for values,error in cases:
            args=dict(x=self.x,lora_down=self.down)
            args.update(values)
            with self.subTest(values=list(values),error=error),self.assertRaisesRegex(ValueError,error):
                wrapper.quantize_lattice_down(**args)
        self.launch.assert_not_called()

    def test_contiguous_shape_with_shortened_backing_storage_is_rejected(self):
        out=self.tensor((512,128),torch.uint8)
        out.untyped_storage().resize_(1024)
        self.assertTrue(out.is_contiguous())
        with self.assertRaisesRegex(ValueError,'accessible bytes'):
            wrapper.quantize_lattice_down(self.x,self.down,output=out)
        self.launch.assert_not_called()

    def test_wrong_device_and_launch_error(self):
        self.capability.return_value=(10,0)
        with self.assertRaisesRegex(ValueError,'SM120a'):
            wrapper.quantize_lattice_down(self.x,self.down)
        self.launch.assert_not_called()
        self.capability.return_value=(12,0)
        self.launch.return_value=7
        with self.assertRaisesRegex(RuntimeError,'CUDA error 7'):
            wrapper.quantize_lattice_down(self.x,self.down)
        self.assertEqual(self.current,[])
        self.assertEqual(self.x.records,[self.stream])

    def test_unit_native_quantize_closure_binds_installed_both_gauged_weights(self):
        core=SimpleNamespace(precision='nvfp4',rank=32,torch_dtype=torch.bfloat16,in_features=256,out_features=128,
                             proj_down=self.down,proj_up=self.up,smooth_factor=self.smooth,quantize=object())
        layer=SimpleNamespace(native=core,rank=32,outer='unit',spatial=False)
        old=core.quantize
        with self.assertRaisesRegex(ValueError,'both installed'):
            wrapper.make_quantize(layer,lattice=True,matched_up=core.proj_up)
        with self.assertRaisesRegex(ValueError,'both installed'):
            wrapper.make_quantize(layer,lattice=True,matched_down=core.proj_down,matched_up=self.tensor((128,32),torch.bfloat16))
        callback=wrapper.make_quantize(layer,lattice=True,matched_down=core.proj_down,matched_up=core.proj_up)
        x=self.tensor((1,256),torch.bfloat16)
        self.assertIs(core.quantize,old)
        callback(x)
        self.assertEqual(self.launch.call_args.args[-2],1)
        self.assertIs(core.quantize,old)
        with self.assertRaisesRegex(ValueError,'pad_size'):
            callback(x,pad_size=32)
        saved=core.proj_up
        core.proj_up=self.tensor((128,32),torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'weights changed'):
            callback(x)
        core.proj_up=saved
        core.proj_down.zero_()
        with self.assertRaisesRegex(ValueError,'weights changed'):
            callback(x)
        self.assertIs(core.quantize,old)


class CpuRejectionTests(unittest.TestCase):
    def test_geometry_limits_without_allocating_large_buffers(self):
        self.assertEqual(wrapper._geometry(1,4),(256,128))
        self.assertEqual(wrapper._geometry(256,128),(256,128))
        for m,k in [(0,128),(1,0),(2,127),(2**31,128),(1,65536*128)]:
            with self.subTest(m=m,k=k),self.assertRaises(ValueError):wrapper._geometry(m,k)

    def test_cpu_input_never_loads_library_or_queries_cuda(self):
        x=torch.zeros(1,128,dtype=torch.bfloat16)
        with patch.object(wrapper,'_load_kernel',side_effect=AssertionError('foreign library opened')), \
             patch.object(torch.cuda,'get_device_capability',side_effect=AssertionError('GPU touched')):
            with self.assertRaisesRegex(ValueError,'CUDA tensor'):
                wrapper.quantize_lattice_down(x,x)
            with self.assertRaisesRegex(TypeError,'bool'):
                wrapper.quantize_lattice_down(x,x,lattice=1)

    def test_ctypes_symbol_and_argument_widths(self):
        wrapper._load_kernel.cache_clear()
        self.addCleanup(wrapper._load_kernel.cache_clear)
        with TemporaryDirectory() as d:
            filename=Path(d)/'libmock.so';filename.touch()
            symbol=Mock()
            with patch.object(ctypes,'CDLL',return_value=SimpleNamespace(bw_lattice_down=symbol)) as open_lib:
                self.assertIs(wrapper._load_kernel(filename),symbol)
                self.assertIs(wrapper._load_kernel(filename),symbol)
            open_lib.assert_called_once_with(str(filename.resolve()))
            self.assertEqual(symbol.argtypes,[ctypes.c_void_p]*6+[ctypes.c_int]*5+[ctypes.c_void_p])
            self.assertEqual(symbol.restype,ctypes.c_int)


if __name__=='__main__':
    unittest.main()
