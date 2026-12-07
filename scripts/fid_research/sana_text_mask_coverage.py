"""Measure what the SANA historical text K/V calibration rows captured on each CFG branch."""
from pathlib import Path
import torch
from safetensors import safe_open
from diffusers.models.normalization import RMSNorm
from torch.nn import functional as F

from blackwell_quant.runtime import ROOT, embedding_provenance, encoder_cache_key
from pixart_last_step_fit import read, sha_tensor
from pixart_terminal_gradient import digest, record


OUT=ROOT/'results/sana/text_kv_mask_diagnostic_v1'
MODEL=ROOT/'artifacts/models/sana/transformer/diffusion_pytorch_model.bf16.safetensors'


@torch.inference_mode()
def measure():
    torch.set_num_threads(3)
    cfg=read(ROOT/'results/sana/search1024/svd_iter_r32/config.json')
    enc=embedding_provenance('sana')
    if cfg['encoder_provenance']!=enc or cfg['execution_kind']!='native':
        raise ValueError('Wrong registered native model/encoder')
    with safe_open(MODEL,framework='pt') as f:
        teacher=[f.get_tensor('caption_projection.'+k).bfloat16() for k in
                 ('linear_1.weight','linear_1.bias','linear_2.weight','linear_2.bias')]
        norm=RMSNorm(2240,eps=1.e-5,elementwise_affine=True).bfloat16()
        norm.weight.copy_(f.get_tensor('caption_norm.weight'))
    names=[f'transformer_blocks.{i}.attn2.to_{k}' for i in range(20) for k in ('k','v')]
    ix=torch.linspace(0,599,13).long()
    result={}
    for split in ('activations','heldout_activations'):
        folder=ROOT/'artifacts/calibration/sana'/split
        hashes={}
        reference=None
        prompt_records=[]
        for name in names:
            path=folder/(name+'.pt')
            cap=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            meta=cap['metadata']
            rows=meta['prompts']
            x=cap['x'].view(8,20,13,2240)
            if (meta['model']!='sana' or meta['encoder_provenance']!=enc or cap['token_info']['shapes']!=[(2,300,2240)]
                    or cap['token_info']['calls']!=160 or meta['manifest_sha256']!=digest(ROOT/meta['manifest'])
                    or not torch.equal(x,x[:,:1].expand_as(x))):
                raise ValueError('Unexpected archive or step-dependent text rows '+name)
            hashes[name]=digest(path)
            if reference is not None:
                if not torch.equal(x[:,0],reference) or refs!=rows:
                    raise ValueError('Text K/V inputs or manifest differ across blocks')
                continue
            reference=x[:,0].clone()
            refs=rows
            for i,r in enumerate(rows):
                path=ROOT/'artifacts/embeddings/sana'/(encoder_cache_key(r)+'.pt')
                state=torch.load(path,map_location='cpu',weights_only=True)
                if state['model']!='sana' or state['prompt']!=r['prompt'] or state['encoder_provenance_sha256']!=enc['sha256']:
                    raise ValueError('Wrong cached SANA prompt')
                kw=state['kwargs']
                mask=torch.cat((kw['negative_prompt_attention_mask'],kw['prompt_attention_mask'])).bool()
                text=torch.cat((kw['negative_prompt_embeds'],kw['prompt_embeds'])).view(600,-1)
                target=reference[i]
                raw=F.linear(F.gelu(F.linear(text[ix],*teacher[:2]),approximate='tanh'),*teacher[2:])
                y=norm(raw)
                discrepancy=float((y.float()-target.float()).norm()/target.float().norm())
                if mask.shape!=(2,300) or discrepancy>.01:
                    raise ValueError(f'Unverified SANA projection or CFG order on {r["id"]}, gap={discrepancy}')
                active=[int(mask.flatten()[ix[ix//300==b]].sum()) for b in range(2)]
                prompt_records.append(dict(id=r['id'],seed=r['seed'],valid_tokens=mask.sum(1).tolist(),sampled_valid=active,
                                           sampled_caption_relative_l2=discrepancy,embedding_sha256=digest(path)))
        result[split]=dict(rows=prompt_records,archives=hashes,covered_blocks=20,covered_projections=len(hashes),
              sampled_caption_sha256=sha_tensor(reference),steps_with_identical_captions=20,
              totals={k:[sum(row[k][i] for row in prompt_records) for i in range(2)] for k in ('valid_tokens','sampled_valid')})
    if {v['id'] for v in result['activations']['rows']} & {v['id'] for v in result['heldout_activations']['rows']}:
        raise ValueError('Archive sets overlap')
    record(OUT/'coverage.json',dict(results=result,indices=ix.tolist(),encoder_sha256=enc['sha256'],model_sha256=digest(MODEL),
            source_sha256=digest(Path(__file__)),scope='Original BF16 QDiff capture. Branch order negative, positive. '
            'Each count uses one copy per prompt; all 20 denoising calls preserved the exact same sampled caption tensor '
            'at all 40 K/V projections. CPU BF16 caption projection and RMS norm numerically checked on sampled GPU rows. '
            'No new image, no SANA FID measured.'),immutable=True)
    for label,v in result.items():
        print(label,v['totals'],max(r['sampled_caption_relative_l2'] for r in v['rows']),flush=True)


if __name__=='__main__':
    measure()
