"""Check actual wheel host loaders and scalar native tile addresses without allocating CUDA tensors."""
from pathlib import Path
import os

from nunchaku.models.transformers import transformer_sana
from nunchaku.utils import get_precision
from safetensors import safe_open
import torch

import sana_cross_value_gauge as study


def word_at(raw,i,j):
    # The physical tensor holds 32-bit words; this directly addresses a single physical nibble.
    n,k=raw.shape[0],2*raw.shape[1]
    word=raw.view(torch.int32).reshape(n//128,k//64,8,8,4,2,2)[i//128,j//64,i%128//16,i%8,j%32//8,i//8%2,j//32%2]
    return (int(word)>>(4*(j%8)))&15


def run():
    require=study.require
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized(),'Use CPU')
    cls=transformer_sana.NunchakuSanaTransformer2DModel
    release=study.audit.release
    path=release.DIRECTORY/release.WEIGHT
    model,loaded,meta=cls._build_model(path)
    public_dir=study.audit.fp4.MODELDIR
    other,shell,blocks=cls._build_model_legacy(str(public_dir),torch_dtype=torch.bfloat16,local_files_only=True)
    require(Path(shell)==public_dir/'unquantized_layers.safetensors' and Path(blocks)==public_dir/'transformer_blocks.safetensors' and
            meta['model_class']==cls.__name__ and all(p.device.type=='meta' and p.dtype==torch.bfloat16 for m in (model,other) for p in m.parameters()) and
            model.config.num_layers==other.config.num_layers==20 and model.config.mlp_ratio==other.config.mlp_ratio==2.5 and
            get_precision('int4',pretrained_model_name_or_path=path)=='int4', 'Unexpected host loader, source path or config')
    with safe_open(path,framework='pt',device='cpu') as ints, safe_open(blocks,framework='pt',device='cpu') as fps:
        require(set(loaded)==set(ints.keys()) and all(v.device.type=='cpu' and torch.equal(v.view(torch.uint8),ints.get_tensor(k).view(torch.uint8))
                for k,v in loaded.items()), 'Official Python checkpoint loader changed words')
        checked=0
        for block in range(20):
            name=f'transformer_blocks.{block}.cross_attn.out_proj.'
            for f,kind in [(ints,'int'),(fps,'fp')]:
                raw,sc=f.get_tensor(name+'qweight'),f.get_tensor(name+'wscales')
                full=study.Integer(f,name[:-1]) if kind=='int' else study.prior.response.PackedProjection(f,name[:-1])
                groups_per_tile=(2*raw.shape[1])//64
                n=raw.shape[0]//128
                for q in range(73):
                    i=(block*113+q*179+11)%study.W
                    j=(block*277+q*157+31)%study.W
                    val=word_at(raw,i,j)
                    if kind=='int':
                        code=(val^8)-8
                        s=sc.reshape(n,groups_per_tile,8,4,2,2)[i//128,j//64,i%128//16,i%8//2,i//8%2,i%2]
                        require(code==int(full.codes[i,j]),'Wrong logical INT4 code')
                    else:
                        code=study.E2M1[val]
                        s=sc.view(torch.uint8).reshape(n,groups_per_tile,8,4,4,4)[i//128,j//64,i%8,i//8%4,i//32%4,j//16%4].view(torch.float8_e4m3fn)
                    require(float(full.main_weight[i,j])==float(s)*code,'Scalar address does not reproduce matrix')
                    checked+=1
    require(checked==2920 and not torch.cuda.is_initialized(),'Wrong scalar witness count or CUDA touched')
    study.stock.freeze(study.OUT/'loader_checks.json',dict(
        python_loader=str(Path(transformer_sana.__file__).name),wrapper_sha256=study.digest(Path(transformer_sana.__file__)),
        code_sha256=study.digest(Path(__file__).resolve()),execution_sha256=study.digest(study.OUT/'execution.json'),
        host_official_tensors_identical=len(loaded),legacy_block_file=str(Path(blocks).relative_to(study.ROOT)),
        scalar_microscale_code_checks=checked,cuda_initialized=False))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        run()
