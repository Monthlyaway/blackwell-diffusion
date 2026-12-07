"""Capture the first two BF16 dev text MLP output-projection inputs at denoising step one."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps
import numpy as np
from safetensors import safe_open
import torch

from blackwell_quant.research import flux_dev
from flux_dev_repeat_inputs import read, tensor_hash
from search_fid_features import ROOT, digest
from search_flux_gains import save

OUT = ROOT/'results/flux_dev/text_ff_inputs_v1'
PARENT = ROOT/'results/flux_dev/direct_fid_gains_v1'
NOISE = ROOT/'results/flux_dev/repeat_features4_v1/input_audit.json'
LAYERS = [f'transformer_blocks.{i}.ff_context.net.2' for i in range(2)]


def load_prefix():
    folder = flux_dev.BASE/'transformer'
    raw_config = FluxTransformer2DModel.load_config(folder)
    if raw_config['num_layers'] != 19 or raw_config['num_single_layers'] != 38:
        raise ValueError('Unexpected full dev transformer')
    with torch.device('meta'):
        model = FluxTransformer2DModel.from_config(raw_config, num_layers=2, num_single_layers=0)
    index = read(folder/'diffusion_pytorch_model.safetensors.index.json')['weight_map']
    names = model.state_dict().keys()
    subset = {k:index[k] for k in names}
    with ExitStack() as scope:
        files = {name:scope.enter_context(safe_open(str(folder/name), framework='pt', device='cpu'))
                 for name in sorted(set(subset.values()))}
        state = {k:files[name].get_tensor(k) for k,name in subset.items()}
    if any(t.dtype != torch.bfloat16 for t in state.values()):
        raise ValueError('Unexpected teacher dtype')
    model.load_state_dict(state, strict=True, assign=True)
    if len(model.transformer_blocks)!=2 or model.single_transformer_blocks or any(p.is_meta for p in model.parameters()):
        raise ValueError('Incomplete BF16 prefix')
    return model.eval()


@torch.inference_mode()
def capture(model, row, proof, encoder):
    emb = flux_dev.read_embeddings(row, encoder)
    if proof['id'] != row['id'] or proof['seed'] != row['seed'] or digest(flux_dev.embedding_path(row)) != proof['embedding_sha256']:
        raise ValueError('Noise or text identity changed')
    vae_scale = 2**(len(read(flux_dev.BASE/'vae/config.json')['block_out_channels'])-1)
    state = SimpleNamespace(vae_scale_factor=vae_scale, _pack_latents=FluxPipeline._pack_latents,
                            _prepare_latent_image_ids=FluxPipeline._prepare_latent_image_ids)
    z, img_ids = FluxPipeline.prepare_latents(state, 1, 16, 1024, 1024, torch.bfloat16, torch.device('cpu'),
                                              torch.Generator(device='cpu').manual_seed(row['seed']))
    if tensor_hash(z) != proof['packed_bf16_sha256_by_cpu_threads']['4'] or z.shape != (1,4096,64):
        raise ValueError('Input differs from the audited dev inference noise')
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(flux_dev.BASE/'scheduler', local_files_only=True)
    cfg = scheduler.config
    mu = calculate_shift(z.shape[1], cfg.base_image_seq_len, cfg.max_image_seq_len, cfg.base_shift, cfg.max_shift)
    times,n = retrieve_timesteps(scheduler, 50, 'cpu', sigmas=np.linspace(1.,1/50,50), mu=mu)
    if n!=50 or times[0].item()!=1000.:
        raise ValueError('Unexpected first timestep of the 50-step schedule')
    features = {}
    def hook(name):
        def observe(_module, args):
            x, = args
            if x.dtype != torch.bfloat16 or x.shape!=(1,512,12288) or not torch.isfinite(x).all():
                raise ValueError('Unexpected dev text MLP input')
            features[name] = x[0].clone()
        return observe
    with ExitStack() as scope:
        for name in LAYERS:
            scope.callback(model.get_submodule(name).register_forward_pre_hook(hook(name)).remove)
        model(hidden_states=z, timestep=times[:1].to(z.dtype)/1000, guidance=torch.tensor([3.5]),
              pooled_projections=emb['pooled_prompt_embeds'], encoder_hidden_states=emb['prompt_embeds'],
              txt_ids=torch.zeros(512,3,dtype=z.dtype), img_ids=img_ids, return_dict=False)
    if list(features)!=LAYERS:
        raise ValueError('Missed text MLP inputs')
    return features


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    design = read(PARENT/'design.json')
    source = design['source']['official']
    rows = read(Path(design['search']['path']))[:4]
    if source!=flux_dev.provenance('native') or digest(Path(design['search']['path']))!=design['search']['sha256']:
        raise ValueError('Different dev base, embeddings or search manifest')
    prefix = load_prefix()
    OUT.mkdir(parents=True,exist_ok=True)
    registry = dict(layers=LAYERS, rows=[r['id'] for r in rows], forward='CPU BF16, first timestep of dev 50-step '
                    'schedule; complete image and text streams through two unchanged teacher blocks',
                    inputs=digest(NOISE), design=digest(PARENT/'design.json'), source=digest(Path(__file__)),
                    runtime=digest(Path(__import__(FluxTransformer2DModel.__module__,fromlist=['x']).__file__)),
                    torch=str(torch.__version__), threads=torch.get_num_threads())
    save(OUT/'capture_protocol.json',registry,immutable=True)
    receipts = []
    for i,(row,proof) in enumerate(zip(rows,read(NOISE)['rows'],strict=True)):
        path = OUT/(f'input_{i}.pt')
        marker = path.with_suffix('.json')
        if marker.exists():
            receipt = read(marker)
            if receipt['capture_protocol']!=digest(OUT/'capture_protocol.json') or receipt['sha256']!=digest(path):
                raise ValueError('Capture bytes or provenance changed')
        else:
            x = capture(prefix,row,proof,source['encoder_provenance']['sha256'])
            tmp = path.with_suffix('.tmp')
            torch.save(x,tmp)
            tmp.replace(path)
            receipt = dict(id=row['id'], seed=row['seed'], sha256=digest(path), activation={k:tensor_hash(v) for k,v in x.items()},
                           capture_protocol=digest(OUT/'capture_protocol.json'))
            save(marker,receipt,immutable=True)
        receipts.append(receipt)
        print('Validated BF16 text MLP inputs',i+1,'/',len(rows),flush=True)
    save(OUT/'capture.json',dict(rows=receipts,layers=LAYERS,tokens_per_layer=512*len(rows)),immutable=True)


if __name__=='__main__':
    main()
