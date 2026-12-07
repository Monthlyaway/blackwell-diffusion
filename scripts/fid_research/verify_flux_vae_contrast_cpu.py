"""Synthetic local CPU check on the original BF16 VAE after endpoint registration."""
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from diffusers.image_processor import VaeImageProcessor

import flux_vae_contrast as study
from flux_vae_contrast_physics import DecoderWeights, tensors_sha, conv_state


@torch.inference_mode()
def main():
    proto=study.register()
    spec=study.read(study.OUT/'protocol.json')
    torch.set_num_threads(2)
    vae=AutoencoderKL.from_pretrained(study.MODEL/'vae',torch_dtype=torch.bfloat16,local_files_only=True).eval()
    installer=DecoderWeights(vae,{k:study.ROOT/v['path'] for k,v in spec['physics'].items()},spec['physics'])
    processor=VaeImageProcessor(vae_scale_factor=16)
    z=torch.randn((1,16,8,8),generator=torch.Generator().manual_seed(2026120812)).to(torch.bfloat16)
    outputs={}
    for key in ('stock','teacher','real','stock'):
        installer.activate(key)
        observed=[]
        hook=vae.decoder.conv_out.register_forward_hook(lambda module,inputs,out: observed.append(out.detach().clone()))
        try:
            raw=vae.decode(z,return_dict=False)[0]
        finally:
            hook.remove()
        study.require(len(observed)==1 and torch.equal(raw,observed[0]) and raw.dtype==torch.bfloat16
                    and raw.shape==(1,3,64,64),'Last RGB conv did not return the raw decoder output')
        actual=np.asarray(processor.postprocess(raw,output_type='pil')[0])
        expected=((raw*.5+.5).clamp(0,1).float()[0].permute(1,2,0).numpy()*255).round().astype(np.uint8)
        study.require(np.array_equal(expected,actual),'Different library postprocessing')
        study.require(tensors_sha(conv_state(vae.decoder.conv_out))==spec['physics'][key]['tensors'],'Physical words changed')
        if key in outputs:
            study.require(torch.equal(raw,outputs[key][0]) and np.array_equal(actual,outputs[key][1]),'Stock rollback failed')
        outputs[key]=(raw.clone(),actual.copy())
    measurements={}
    stock,stock_im=outputs['stock']
    for k,(raw,im) in outputs.items():
        scale=torch.tensor(spec['geometry']['scales'][k],dtype=torch.float64)[None,:,None,None]
        center=torch.tensor(spec['geometry']['center'],dtype=torch.float64)[None,:,None,None]
        ideal=scale*stock.double()+(1-scale)*center
        measurements[k]=dict(changed_rgb_codes=int(np.count_nonzero(im!=stock_im)),
                             max_abs_deviation_from_unrounded_affine=float((raw.double()-ideal).abs().max()))
    study.require(all(measurements[k]['changed_rgb_codes']>0 for k in ('teacher','real')),
                  'Synthetic decoder probe did not distinguish a nonstock endpoint')
    study.save(study.OUT/'cpu_preflight.json',dict(protocol=proto,script=study.digest(Path(__file__)),device='cpu',
               latent_shape=list(z.shape),raw_shape=list(stock.shape),torch_threads=2,seed=2026120812,
               stock_restore_exact=True,final_conv_is_last_decoder_output=True,postprocess_exact=True,
               physical_response=measurements,scope='Single synthetic small CPU BF16 latent; no training image, FID or latency.'))


if __name__=='__main__':
    main()
