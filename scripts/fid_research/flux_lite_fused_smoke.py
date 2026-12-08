"""Observe the registered CUDA dispatcher and compare all same-buffer sibling GEMM outputs."""
from collections import Counter
import hashlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flux_lite_fused_protocol import OUT, SHARED, digest, read, require
import flux_lite_qkv_shared as shared
import flux_lite_public_native as public


class Witness(TorchDispatchMode):
    def __init__(self, model, compare, layout):
        super().__init__()
        self.compare = compare
        self.expected = layout['expected_per_image']
        self.calls, self.visits, self.projectors, self.words = Counter(), Counter(), {}, {}
        for row in layout['groups']:
            if row['eligible']:
                name = row['names'][0]
                mods, wide = model.get_submodule(row['attn'])._wide_qkv[name]
                ptr = wide.qweight.data_ptr()
                require(ptr not in self.projectors, 'Ambiguous wide weight identity')
                self.projectors[ptr] = (row['attn'] + '.' + name, mods, wide)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        ns, name = func._schema.name.split('::', 1)
        if ns != '_nunchaku_lite_kernels_cuda_473b39a_dirty':
            return result
        self.calls[name] += 1
        if name != 'gemm_w4a4':
            return result
        hit = self.projectors.get(args[1].data_ptr())
        if hit is None:
            return result
        key, mods, wide = hit
        require(args[1].is_set_to(wide.qweight) and args[2].shape[1] == 9216, 'Wrong physical wide GEMM')
        self.visits[key] += 1
        if self.compare and self.visits[key] == 1:
            out = args[2]
            common = args[0], args[4], args[8]
            pieces = []
            for m, part in zip(mods, out.split(3072, dim=1), strict=True):
                # The native kernel overwrites this independently allocated same-geometry reference.
                # project reads only the shape/device of its second argument.
                sibling = shared.project(m, part, common)
                mismatch = int(torch.count_nonzero(part.view(torch.int16) != sibling.view(torch.int16)).item())
                pieces.append(dict(bf16_words=part.numel(), different=mismatch,
                                   max_abs=float((part.float() - sibling.float()).abs().max())))
            self.words[key] = dict(rows=len(out), output_stride=list(out.stride()),
                                   packed_shapes=[list(t.shape) for t in common], siblings=pieces)
        return result

    def finish(self):
        require(all(self.calls[k] == n for k,n in self.expected.items()) and
                len(self.visits) == len(self.projectors) and all(v == 4 for v in self.visits.values()),
                f'Unexpected native call counts {self.calls} or visits {self.visits}')
        require(len(self.words) == (len(self.projectors) if self.compare else 0), 'Missing sibling observations')
        return dict(native=dict(self.calls), wide_visits=dict(self.visits), same_buffer_bf16=self.words)


def run(pipe, row):
    from unittest.mock import patch
    layout = read(OUT / 'layout.json')
    latent_fn = pipe.prepare_latents
    hashes = []
    def checked(*args, **kwargs):
        pair = latent_fn(*args, **kwargs)
        h = hashlib.sha256()
        for x in pair:
            h.update(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        hashes.append(h.hexdigest())
        return pair
    traces = {}
    with patch.object(pipe, 'prepare_latents', checked):
        for key in ('deployment', 'same_buffer'):
            witness = Witness(pipe.transformer, key == 'same_buffer', layout)
            with witness:
                image = public.image(pipe, row)
            path = OUT / 'smoke' / (key + '.png')
            public.png_save(image, path)
            traces[key] = dict(**witness.finish(), png=digest(path),
                               rgb=hashlib.sha256(image.tobytes()).hexdigest(), schedule=public.schedule(pipe))
    require(hashes == [read(SHARED / 'lite_noise.json')['rows'][0]]*2, 'Unexpected ordinary initial noise')
    measurements = traces['same_buffer']['same_buffer_bf16'].values()
    mismatch = sum(x['different'] for group in measurements for x in group['siblings'])
    words = sum(x['bf16_words'] for group in measurements for x in group['siblings'])
    return dict(row=row['id'], seed=row['seed'], live_noise=hashes, traces=traces, checked_bf16_words=words,
                different_bf16_words=mismatch)
