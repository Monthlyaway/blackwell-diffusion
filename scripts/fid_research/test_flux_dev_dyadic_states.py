"""Check the ordinary FF2 switch without GPU launches and round-trip the actual checkpoint overlay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import flux_dev_dyadic_states as state


class Layer(torch.nn.Module):
    def __init__(self, unit):
        super().__init__()
        self.smooth_factor = torch.nn.Parameter(unit['smooth_factor'].clone(),requires_grad=False)
        self.register_buffer('smooth_factor_orig',self.smooth_factor.detach().clone())
        self.wtscale = unit['wtscale'].clone()
        self.failing_value = None

    def __setattr__(self, name, value):
        if name == 'wtscale' and value is getattr(self,'failing_value',None):
            raise RuntimeError('injected assignment failure')
        super().__setattr__(name,value)


class TestDyadicNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.banks,cls.physical = state.packed_states()

    def setUp(self):
        self.layers = {n:Layer(pair) for n,pair in self.banks['unit'].items()}
        self.unit = {n:(layer.smooth_factor,layer.wtscale) for n,layer in self.layers.items()}
        self.switch = state.NativeStates(self.layers,self.banks)

    def assert_active(self, arm):
        self.assertEqual(self.switch.current,arm)
        values = {n:{field:getattr(layer,field) for field in state.FIELDS} for n,layer in self.layers.items()}
        self.assertEqual(state.fingerprint(values),self.physical[arm])
        for n,layer in self.layers.items():
            self.assertEqual(layer.wtscale.device.type,'cpu')
            self.assertNotIn('wtscale',layer.state_dict())
            self.assertIs(layer.smooth_factor,layer.get_parameter('smooth_factor'))
            self.assertTrue(torch.equal(layer.smooth_factor_orig,self.unit[n][0]))
            if arm == 'unit':
                self.assertIs(layer.smooth_factor,self.unit[n][0])
                self.assertIs(layer.wtscale,self.unit[n][1])

    def test_release_and_repeated_switch(self):
        self.assertEqual(len(set(self.physical.values())),3)
        for arm in ('unit','m3','m3','m1','unit'):
            self.switch.activate(arm)
            self.assert_active(arm)

    def test_mid_install_failure_preserves_previous_arm_and_unit_identity(self):
        self.switch.activate('m1')
        last = state.NAMES[-1]
        self.layers[last].failing_value = self.switch.objects['m3'][last]['wtscale']
        with self.assertRaisesRegex(RuntimeError,'injected assignment failure'):
            self.switch.activate('m3')
        self.assert_active('m1')
        self.switch.activate('unit')
        self.assert_active('unit')

    def test_installed_loader_and_both_fused_gemm_arguments_after_swap(self):
        native = state.path_proof
        cls = native.installed.NunchakuFluxTransformer2DModelV2
        keys = state.dispatch()['original_checkpoint_fields_sha256']
        with safe_open(str(state.flux_dev.NATIVE_FILE),framework='pt',device='cpu') as checkpoint:
            selection = {k:checkpoint.get_tensor(k) for k in keys}
            metadata = checkpoint.metadata()
        with patch.object(native.build,'load_state_dict_in_safetensors',return_value=(selection,metadata)), \
             patch.object(cls,'from_config',side_effect=native.TextFFSlice), \
             patch.object(native.installed,'get_precision',return_value='fp4'):
            transformer = cls.from_pretrained(str(state.flux_dev.NATIVE_FILE),device='cpu',torch_dtype=torch.bfloat16)
        layers = {n:transformer.get_submodule(n) for n in state.NAMES}
        switch = state.NativeStates(layers,self.banks)
        for arm in ('m1','m3','unit'):
            switch.activate(arm)
            for n in state.NAMES:
                expected = self.banks[arm][n]
                self.assertTrue(torch.equal(layers[n].smooth_factor,expected['smooth_factor']))
                ff = transformer.get_submodule(n.removesuffix('.net.2'))
                self.assertEqual(native.trace(ff,expected['wtscale']),float(expected['wtscale']))

    def test_export_authenticates_native_keys_and_detects_modified_alpha(self):
        with TemporaryDirectory() as folder:
            first = state.export_adapter(folder,'m3',self.banks)
            self.assertEqual(state.export_adapter(folder,'m3',self.banks),first)
            self.assertEqual(first['physical'],self.physical['m3'])
            self.assertEqual(set(first['fields']),{f'transformer_blocks.{i}.mlp_context_fc2.{field}'
                                                  for i in range(2) for field in ('smooth','wtscale')})
            path = Path(folder)/first['file']
            tensors = load_file(str(path))
            key = 'transformer_blocks.1.mlp_context_fc2.wtscale'
            tensors[key] = tensors[key]*2
            save_file(tensors,str(path))
            with self.assertRaisesRegex(ValueError,'overlay changed'):
                state.export_adapter(folder,'m3',self.banks)


if __name__ == '__main__':
    unittest.main()
