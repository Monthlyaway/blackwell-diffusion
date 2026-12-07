"""Offline checks for the fixed-point argument and the packaged lattice/ordinary CUDA kernels."""
import json
from pathlib import Path
import re
import sysconfig
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import build_pixart_lattice_down as build

STEP=np.float32(2.**-12)


def quantize_partial(x,tiles):
    limit=(1<<24)//tiles
    index=np.rint(np.asarray(x,dtype=np.float32)*np.float32(4096.))
    return np.clip(index,-np.float32(limit),np.float32(limit))*STEP


def reduce_f32(x):
    return np.add.accumulate(x,dtype=np.float32)[-1]


class LatticeArithmetic(unittest.TestCase):
    def test_ties_even_and_physical_units(self):
        multiples=np.array([-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,3.5],dtype=np.float32)
        expected=np.array([-4,-2,-2,0,0,2,2,4],dtype=np.float32)*STEP
        np.testing.assert_array_equal(quantize_partial(multiples*STEP,9),expected)
        self.assertEqual(quantize_partial(1.,9),1.)
        raw=np.array([64.,2**-22,-64.],dtype=np.float32)
        self.assertNotEqual(reduce_f32(raw),reduce_f32(raw[[0,2,1]]))
        self.assertEqual(reduce_f32(quantize_partial(raw,3)),reduce_f32(quantize_partial(raw[[0,2,1]],3)))

    def test_cap_uses_actual_padded_tile_count_and_all_orderings_remain_exact(self):
        rng=np.random.default_rng(20261207)
        for tiles in (1,3,9,32,36,127,513,65535):
            with self.subTest(tiles=tiles):
                bound=(1<<24)//tiles
                saturated=quantize_partial(np.array([1e8,-1e8],np.float32),tiles)
                np.testing.assert_array_equal(saturated,[bound*STEP,-bound*STEP])
                same=np.full(tiles,saturated[0],dtype=np.float32)
                self.assertEqual(reduce_f32(same),tiles*bound*float(STEP))
                raw=rng.uniform(-bound*2,bound*2,tiles).astype(np.float32)*STEP
                parts=quantize_partial(raw,tiles)
                exact=np.rint(parts/STEP).astype(np.int64).sum()*float(STEP)
                for order in (parts,parts[::-1],rng.permutation(parts),np.sort(parts)):
                    self.assertEqual(reduce_f32(order),exact)

    def test_real_patch_targets_only_the_fused_partial(self):
        self.assertEqual(build.PATCHED.count('reduce_add_pred('),1)
        self.assertIn('if constexpr (std::is_same_v<Config, PixArtLatticeBF16>)',build.PATCHED)
        self.assertIn('(1u << 24) / gridDim.y',build.PATCHED)
        self.assertIn('fminf(limit, fmaxf(-limit, nearbyintf(partial * 0x1p12f))) * 0x1p-12f',build.PATCHED)
        self.assertIn('dim3 grid(padded_m / Gemm::BLOCK_M, padded_k / Gemm::BLOCK_N)',build.KERNEL.read_text())


@unittest.skipUnless((build.DEFAULT_OUTPUT/'build.json').exists(),'Run build_pixart_lattice_down.py to test the compiled SM120a artifact')
class Package(unittest.TestCase):
    def test_shipped_elf_symbols_and_atomic_inputs(self):
        tools=Path(sysconfig.get_path('purelib'))/'triton/backends/nvidia/bin'
        proof=build.verify_package(build.DEFAULT_OUTPUT,tools)
        plain,lattice=(proof['kernels'][k] for k in (build.PLAIN,build.LATTICE))
        self.assertEqual((plain['frnd'],lattice['frnd']), (0,lattice['red_add_f32']))
        self.assertGreater(lattice['red_add_f32'],0)
        for k in ('red_add_f32','packed_e2m1','packed_e4m3','mma_bf16'):
            self.assertEqual(plain[k],lattice[k])
        symbols=build.run(['nm','-D','--defined-only',build.DEFAULT_OUTPUT/build.LIBRARY])
        self.assertEqual([s.split()[-1] for s in symbols.splitlines()],['bw_lattice_down'])

    def test_tampered_rounding_scaling_and_clamp_fail_even_when_opcode_counts_match(self):
        sass=(build.DEFAULT_OUTPUT/'kernel.sass').read_text()
        variant=build.sass_functions(sass)[build.LATTICE]
        for old,new in [(r'(?<=, )4096(?=\s)', '2048'),(r'(?<=, )0\.000244140625','0.00048828125'),
                        (r'(FMNMX\s+R\d+, R\d+, -UR\d+, )!PT',r'\1PT'),(r'FRND\s', 'FRND.FLOOR ')]:
            altered,count=re.subn(old,new,variant,count=1)
            self.assertEqual(count,1)
            with self.subTest(old=old),self.assertRaisesRegex(ValueError,'RED|rounding'):
                build.audit_function(build.LATTICE,altered)

    def test_receipt_rejects_an_unrelated_library_before_invoking_cuda_tools(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            receipt=json.loads((build.DEFAULT_OUTPUT/'build.json').read_text())
            (p/'build.json').write_text(json.dumps(receipt))
            (p/build.LIBRARY).write_bytes(b'unauthenticated')
            with self.assertRaisesRegex(ValueError,'Changed lattice build'):
                build.verify_package(p,p)


if __name__=='__main__':
    unittest.main()
