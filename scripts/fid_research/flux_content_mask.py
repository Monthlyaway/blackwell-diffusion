"""Pool existing FLUX T5 hidden states over the registered tokenizer's attended input positions."""
from hashlib import sha256
from importlib.metadata import version
import inspect
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import FluxPipeline
from diffusers.loaders import TextualInversionLoaderMixin
from transformers import T5TokenizerFast

from blackwell_quant.research import flux_dev
from blackwell_quant.runtime import encoder_cache_key, model_path
import flux_context_gain as ctx
from verify_flux_prompt_gain import digest, read, require


WIDTH = {'schnell':256, 'dev':512}
MODELS = {'schnell':'flux', 'dev':'flux_dev'}


def tokenizer_for(model, encoder_sha):
    require(model in WIDTH, 'Expected schnell or dev')
    design_path = ctx.design_path(model)
    design = read(design_path)
    encoder = design['source']['official']['encoder_provenance']
    signature = sha256(json.dumps({k:v for k,v in encoder.items() if k!='sha256'},sort_keys=True).encode()).hexdigest()
    require(design['model'] == model and design['text_length'] == WIDTH[model] and encoder['model'] == MODELS[model]
            and encoder['dtype'] == 'bfloat16' and encoder_sha == signature == encoder['sha256']
            and all(encoder[k] == version(k) for k in ('transformers','diffusers')), 'Different source T5 encoder or software')
    base = model_path(MODELS[model])
    folder = base/'tokenizer_2'
    index = base/'model_index.json'
    require(read(index)['tokenizer_2'] == ['transformers','T5TokenizerFast'], 'Different FLUX tokenizer class')
    if model == 'schnell':
        source = encoder['components']['tokenizer_2']
        require(folder.resolve() == Path(source['source']) and
                read(ctx.ROOT/'artifacts/embeddings/flux/provenance.json') == encoder, 'Different schnell embedding provenance')
        expected = {k:v['sha256'] for k,v in source['files'].items()}
    else:
        require(encoder['max_sequence_length'] == WIDTH[model] and base == flux_dev.BASE and
                digest(flux_dev.BASE_RECEIPT) == design['source']['official']['base_receipt_sha256'],
                'Different native dev source directory or cache provenance')
        expected = {p.split('/',1)[1]:h for p,h in encoder['component_sha256'].items() if p.startswith('tokenizer_2/')}
    hashes = {p.name:digest(p) for p in folder.iterdir() if p.is_file()}
    require(hashes == expected and {'tokenizer_config.json','tokenizer.json','special_tokens_map.json','spiece.model'} <= set(hashes),
            'Tokenizer configuration or vocab bytes differ from original encoder')
    tok = T5TokenizerFast.from_pretrained(str(folder),local_files_only=True)
    require(tok.is_fast and tok.padding_side == tok.truncation_side == 'right' and
            tok.pad_token_id != tok.eos_token_id and issubclass(FluxPipeline,TextualInversionLoaderMixin),
            'Unexpected original FLUX tokenizer contract')
    paths = [Path(inspect.getfile(k)) for k in (FluxPipeline._get_t5_prompt_embeds,
             TextualInversionLoaderMixin.maybe_convert_prompt,T5TokenizerFast)]
    proof = dict(directory=str(folder.relative_to(ctx.ROOT)),files=hashes,model_index_sha256=digest(index),
                 design_sha256=digest(design_path),tokenizer_class=type(tok).__name__,pad_id=tok.pad_token_id,eos_id=tok.eos_token_id,
                 backend_sha256=sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
                 packages={k:version(k) for k in ('tokenizers','sentencepiece','transformers','diffusers')},
                 code={p.name:digest(p) for p in paths})
    return tok, proof


def tokenize(tok, prompt, width):
    require(isinstance(prompt,str) and width > 0,'Expected a prompt string and positive token width')
    # The pinned FluxPipeline passes a batch of one through this exact mixin before tokenizing prompt_2.
    converted = TextualInversionLoaderMixin().maybe_convert_prompt([prompt],tok)
    encoded = tok(converted,padding='max_length',max_length=width,truncation=True,return_attention_mask=True,
                  return_length=False,return_overflowing_tokens=False,return_tensors='pt')
    full = tok(converted,padding='longest',truncation=False,return_tensors='pt').input_ids[0]
    ids, mask = encoded.input_ids[0], encoded.attention_mask[0]
    valid = int(mask.sum())
    require(ids.shape == mask.shape == (width,) and valid == min(len(full),width) and valid > 0
            and torch.equal(mask,torch.arange(width)<valid) and torch.all(ids[valid:] == tok.pad_token_id).item()
            and full[-1].item() == ids[valid-1].item() == tok.eos_token_id
            and torch.equal(ids[:valid-1],full[:valid-1]), 'T5 content, EOS, truncation or pad mask changed')
    info = dict(input_ids=ids.tolist(),valid_length=valid,untruncated_length=len(full),truncated=len(full)>width,
                attention_mask_sha256=ctx.array_hash(mask.numpy().astype(np.uint8)),
                untruncated_ids_sha256=ctx.array_hash(full.numpy().astype('<i8',copy=False)),
                converted_prompt_sha256=sha256(converted[0].encode()).hexdigest())
    return mask.bool(), info


def hidden(cache, row, model, encoder_sha):
    # The digest and deserialization refer to the same bytes, including the source prompt metadata.
    raw = cache.read_bytes()
    state = torch.load(BytesIO(raw),weights_only=True,map_location='cpu')
    emb = state['kwargs']
    key = 'encoder_sha256' if model == 'dev' else 'encoder_provenance_sha256'
    require(state['model']==MODELS[model] and state['prompt']==row['prompt'] and state[key]==encoder_sha
            and emb['prompt_embeds'].shape==(1,WIDTH[model],4096) and emb['pooled_prompt_embeds'].shape==(1,768)
            and all(x.dtype == torch.bfloat16 for x in emb.values()),'Cached T5 words, prompt or source mismatch at '+row['id'])
    x = emb['prompt_embeds'][0]
    return x, sha256(raw).hexdigest()


def pool(x, mask):
    require(x.ndim == 2 and x.dtype == torch.bfloat16 and x.device.type == 'cpu' and mask.shape == (len(x),)
            and mask.dtype == torch.bool and torch.any(mask).item(), 'Expected cached BF16 T5 rows and a valid token mask')
    full = x.mean(0,dtype=torch.float64).numpy()
    content = x[mask].mean(0,dtype=torch.float64).numpy()
    require(np.isfinite(full).all() and np.isfinite(content).all(),'Nonfinite cached T5 means')
    return full, content


def collect(model, rows, encoder_sha):
    tok, provenance = tokenizer_for(model,encoder_sha)
    ids = [r['id'] for r in rows]
    require(len(set(ids)) == len(ids) and len(ids)>0, 'Expected an ordered nonempty set of unique prompt IDs')
    full, pooled, records = [], [], []
    for row in rows:
        key = encoder_cache_key(row)
        cache = ctx.ROOT/'artifacts/embeddings'/MODELS[model]/(key+'.pt')
        mask, t = tokenize(tok,row['prompt'],WIDTH[model])
        x, cache_hash = hidden(cache,row,model,encoder_sha)
        all_tokens, content = pool(x,mask)
        full.append(all_tokens)
        pooled.append(content)
        records.append(dict(id=row['id'],prompt_sha256=sha256(row['prompt'].encode()).hexdigest(),
                            cache_key=key,cache_path=str(cache.relative_to(ctx.ROOT)),cache_sha256=cache_hash,
                            t5_bf16_sha256=ctx.array_hash(x.view(torch.uint16).numpy()),**t,
                            full_mean_sha256=ctx.array_hash(all_tokens),pooled_sha256=ctx.array_hash(content)))
    matrix = np.stack(pooled)
    return matrix,dict(model=model,ids=ids,width=WIDTH[model],encoder_sha256=encoder_sha,tokenizer=provenance,
                       full_mean_sha256=ctx.array_hash(np.stack(full)),pooled_sha256=ctx.array_hash(matrix),rows=records,
                       pooling='FP64 mean over tokenizer attention-mask positions, including EOS. The original T5 '
                               'encoder received padded input IDs without an attention mask. The stored hidden states '
                               'retain that original conditioning, including width-dependent context.')
