"""Join complete packed output tiles and audit the public checkpoint on CPU."""
import hashlib

import torch

from flux_lite_fused_protocol import OUT, SHARED, digest, provenance, read, require, seal
from flux_lite_public_native import PACKED, WEIGHTS

OUTPUTS = ('qweight', 'wscales', 'proj_up', 'wcscales', 'bias')
INPUTS = ('proj_down', 'smooth_factor', 'wtscale')


def wordsha(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(data).cast('B')).hexdigest()


def join_output(name, parts):
    """Complete N-major tile blobs; wscales' exposed [K/16,N] shape is only a size contract."""
    require(name in OUTPUTS and len(parts) == 3 and
            all(x.shape == parts[0].shape and x.dtype == parts[0].dtype and x.is_contiguous() for x in parts),
            'Incompatible sibling storage for ' + name)
    if name == 'wscales':
        groups, n = parts[0].shape
        require(n % 128 == groups % 4 == 0 and parts[0].dtype == torch.float8_e4m3fn, 'Bad scale tiles')
        raw = torch.cat([x.view(torch.uint8).flatten() for x in parts])
        return raw.view(parts[0].dtype).view(groups, n * 3)
    require(parts[0].shape[0] % 128 == 0, 'Partial output tile: ' + name)
    return torch.cat(parts, dim=0)


def logical_code_words(packed):
    """All contiguous sets of eight logical E2M1 codes as bit-preserving signed int32 words."""
    n, half_k = packed.shape
    k = half_k * 2
    tiles = packed.view(torch.int32).view(n // 128, k // 64, 8, 8, 4, 2, 2)
    return tiles.permute(0, 2, 5, 3, 1, 6, 4).contiguous().view(n, k // 8)


def logical(name, packed):
    from flux_dev_packed_weight_audit import PACK, packed_vector
    from pixart_terminal_scale import unpack_scales
    if name == 'qweight':
        return logical_code_words(packed)
    if name == 'wscales':
        return unpack_scales(packed).view(torch.uint8)
    if name == 'proj_up':
        rows = PACK.unpack_lowrank_weight(packed, down=False)
        require(torch.equal(PACK.pack_lowrank_weight(rows, down=False), packed), 'UP roundtrip failed')
        return rows
    return packed_vector(packed)


def cpu_audit():
    from safetensors import safe_open
    from flux_dev_packed_weight_audit import PACK, check_tile, packed_rows

    torch.set_num_threads(2)
    provenance()
    require(digest(PACKED) == WEIGHTS['lite'], 'Different checkpoint')
    groups = []
    with safe_open(str(PACKED), framework='pt', device='cpu') as state:
        for i, row in enumerate(read(SHARED / 'input_audit.json')['groups']):
            def parts(name):
                return [state.get_tensor(f"{row['attn']}.{p}.{name}") for p in row['names']]
            common = {k:[wordsha(t) for t in parts(k)] for k in INPUTS}
            require(all(len(set(common[k])) == 1 and common[k][0] == row['common'][k]
                        for k in row['common']), 'Changed common quantizer')
            alphas = [float(x.item()) for x in parts('wtscale')]
            require(all(0 < a < float('inf') for a in alphas), 'Invalid alpha')
            eligible = len(set(common['wtscale'])) == 1
            info = dict(attn=row['attn'], names=row['names'], common=common, alphas=alphas, eligible=eligible)
            if eligible:
                info['packed_sha256'] = {}
                info['logical_sha256'] = {}
                info['wide_shapes'] = {}
                for name in OUTPUTS:
                    old = parts(name)
                    wide = join_output(name, old)
                    reference = torch.cat([logical(name, t) for t in old])
                    observed = logical(name, wide)
                    require(torch.equal(reference.view(torch.uint8), observed.view(torch.uint8)),
                            'Logical Q,K,V mismatch: ' + row['attn'] + '.' + name)
                    info['packed_sha256'][name] = wordsha(wide)
                    info['logical_sha256'][name] = wordsha(reference)
                    info['wide_shapes'][name] = list(wide.shape)
                    if name == 'qweight':
                        # Independent lane-indexed gather unpacks FP4 words and checks all 3072 input
                        # nibbles of every 127th output row, spanning every sibling and tile boundary.
                        indices = torch.unique(torch.cat((torch.arange(0, 9216, 127),
                                                         torch.tensor([3071,3072,6143,6144,9215]))))
                        micros = join_output('wscales', parts('wscales'))
                        codes, _ = packed_rows(wide, micros, indices)
                        decoded = ((observed[indices, :, None] >> torch.arange(0, 32, 4)) & 15).reshape_as(codes)
                        require(torch.equal(decoded, codes), 'Independent FP4 multi-sibling gather differs')
                        for j in range(3):
                            check_tile(wide, micros, 24*j + i%24)
                    if name == 'wscales':
                        # Independently ask DeepCompressor to pack the concatenated logical E4M3 rows.
                        repacked = PACK.pack_scale(reference.view(torch.float8_e4m3fn).bfloat16(), 16)
                        require(torch.equal(repacked.view(torch.uint8), wide.view(torch.uint8)), 'Micro-scale pack mismatch')
                        info['naive_dim1_mismatches'] = int((torch.cat([t.view(torch.uint8) for t in old], 1)
                                                              != wide.view(torch.uint8)).sum())
            groups.append(info)
    n = sum(r['eligible'] for r in groups)
    require(n > 0 and len(groups) == 76, 'No feasible native fusion')
    seal(OUT / 'layout.json', dict(protocol=digest(OUT / 'protocol.json'), checkpoint=WEIGHTS['lite'],
         eligible=n, total=len(groups), global_scales=sorted({a for r in groups for a in r['alphas']}),
         output_width=9216, input_width=3072, rank=64, packed_widths=[3072]*3,
         expected_per_image=dict(gemm_w4a4=1672-8*n, quantize_w4a4_act_fuse_lora=1064), groups=groups))


if __name__ == '__main__':
    cpu_audit()
