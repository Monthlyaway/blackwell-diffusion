"""Observe real native dispatcher inputs and compare each branch to same-weight repeat on one trajectory."""
from collections import Counter
from contextlib import ExitStack
import hashlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flux_lite_qkv_shared import packed_input, project
from flux_lite_qkv_protocol import OUT, read, require
from flux_lite_public_native import image, png_save, schedule

SAMPLE = {('transformer_blocks.0.attn', 'to_q'), ('transformer_blocks.0.attn','add_q_proj'),
          ('single_transformer_blocks.0.attn','to_q')}


def words(x):
    return x.detach().contiguous().view(torch.uint8)


def wordsha(x):
    return hashlib.sha256(words(x).cpu().numpy().tobytes()).hexdigest()


class NativeTrace(TorchDispatchMode):
    def __init__(self, model, shared, capture):
        super().__init__()
        self.count = Counter()
        self.groups = Counter()
        self.shared = shared
        self.capture = capture
        self.captured = {}
        self.first = {}
        self.modules = {}
        self.triples = {}
        for row in read(OUT/'input_audit.json')['groups']:
            key = row['attn'],row['names'][0]
            attn = model.get_submodule(key[0])
            triple = [getattr(attn, n) for n in row['names']]
            self.triples[key] = triple
            for idx, m in enumerate(triple):
                ptr = m.qweight.data_ptr()
                require(ptr not in self.modules, 'Ambiguous branch for GEMM trace')
                self.modules[ptr] = (key, idx, m.qweight)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        ns, name = func._schema.name.split('::', 1)
        if ns != '_nunchaku_lite_kernels_cuda_473b39a_dirty':
            return result
        self.count[name] += 1
        if name != 'gemm_w4a4' or args[1].data_ptr() not in self.modules:
            return result
        key, idx, weight = self.modules[args[1].data_ptr()]
        require(args[1].is_set_to(weight) and idx == self.groups[key]%3, 'Unexpected branch GEMM order')
        self.groups[key] += 1
        codes, scales, rank = args[0], args[4], args[8]
        if self.shared:
            if idx == 0:
                self.first[key] = (codes,scales,rank)
            else:
                require(all(a.is_set_to(b) for a,b in zip(self.first[key], (codes,scales,rank), strict=True)),
                        'Shared branches did not receive identical physical buffers')
                if idx == 2:
                    del self.first[key]
        if self.capture and key in SAMPLE and self.groups[key] <= 3:
            self.captured[key,idx] = tuple(t.detach().clone() for t in (codes,scales,rank,args[2]))
        return result

    def finish(self):
        expect = (418-(152 if self.shared else 0))*4
        require(self.count['quantize_w4a4_act_fuse_lora'] == expect and self.count['gemm_w4a4'] == 418*4
                and len(self.groups)==76 and all(v==12 for v in self.groups.values()) and not self.first,
                f'Unexpected native call graph: {self.count}')
        return dict(native=dict(self.count), group_visits={'.'.join(k):v//3 for k,v in self.groups.items()})


def err(x,y):
    d=x.float()-y.float()
    return dict(changed=int((x!=y).sum()), l2=float(d.norm()), max_abs=float(d.abs().max()),
                rms=float(d.square().mean().sqrt()))


def evidence(trace, inputs):
    diag = {}
    for key in sorted(SAMPLE):
        x = inputs[key]
        first = trace.captured[key,0]
        triple = trace.triples[key]
        common = packed_input(x, triple[0])
        native_rank, shared_rank, repeat_rank, branch, repeated = [], [], [], [], []
        for idx, m in enumerate(triple):
            observed = trace.captured[key,idx]
            # These are the real buffers passed to the unmodified native GEMM. Each token length is a multiple of 256.
            require(torch.equal(words(first[0]), words(observed[0])) and torch.equal(words(first[1]), words(observed[1]))
                    and torch.equal(words(observed[0]), words(common[0]))
                    and torch.equal(words(observed[1]), words(common[1])), 'Different same-input packed words')
            actual = project(m,x,common).reshape_as(observed[3])
            repeat_pack = packed_input(x,m)
            require(torch.equal(words(first[0]),words(repeat_pack[0])) and
                    torch.equal(words(first[1]),words(repeat_pack[1])), 'Different codes or scales on native repeat')
            repeat_rank.append(err(repeat_pack[2],observed[2]))
            again = m(x).reshape_as(observed[3])
            reused = project(m,x,observed[:3]).reshape_as(observed[3])
            repeated.append(err(again,observed[3]))
            native_rank.append(err(observed[2],first[2]))
            shared_rank.append(err(observed[2],common[2]))
            branch.append(dict(shared_vs_original=err(actual,observed[3]), same_buffers=err(reused,observed[3])))
        diag['.'.join(key)] = dict(input_shape=list(x.shape), codes_shape=list(common[0].shape),
            scales_shape=list(common[1].shape), rank_shape=list(common[2].shape), codes_sha256=wordsha(common[0]),
            scales_sha256=wordsha(common[1]), original_rank_vs_q=native_rank, shared_rank_vs_original=shared_rank,
            same_weight_repeat_rank=repeat_rank, output=branch, repeat_vs_original=repeated)
    return diag


def run(pipes,row):
    receipts, images, inputs = {}, {}, {}
    for arm, key in [('separate','separate'),('separate','repeat'),('shared','shared')]:
        pipe=pipes[arm]
        witness=NativeTrace(pipe.transformer, arm=='shared', key=='separate')
        first_inputs={}; identity=Counter()
        def before(group,idx):
            def hook(m,args):
                x=args[0]
                if idx==0:
                    first_inputs[group]=x
                    if group in SAMPLE and group not in inputs:
                        inputs[group]=x.detach().clone()
                else:
                    require(first_inputs[group] is x, 'Public sibling received another logical input')
                    if idx==2:
                        del first_inputs[group]
                        identity[group]+=1
            return hook
        with ExitStack() as stack:
            if key=='separate':
                for group, triple in witness.triples.items():
                    for idx,m in enumerate(triple):
                        stack.enter_context(m.register_forward_pre_hook(before(group,idx)))
            stack.enter_context(witness)
            im=image(pipe,row)
        receipts[key]=witness.finish()
        if key=='separate':
            require(len(identity)==76 and all(c==4 for c in identity.values()) and not first_inputs, 'Missing QKV input observation')
            with torch.inference_mode():
                diagnostic=evidence(witness,inputs)
            receipts[key]['same_input_triples']=sum(identity.values())
        p=OUT/'smoke'/f'{key}.png'
        png_save(im,p)
        from flux_lite_kernel import digest
        images[key]=dict(file=digest(p),rgb=hashlib.sha256(im.tobytes()).hexdigest())
        schedule(pipe)
    return dict(id=row['id'], seed=row['seed'], observations=receipts, diagnostic=diagnostic,
                images=images, schedule=schedule(pipes['shared']))
