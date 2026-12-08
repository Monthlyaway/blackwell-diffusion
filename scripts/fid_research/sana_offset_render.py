"""Score a single frozen direct-FD offset on previously captured SANA native and repeat suffixes."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import ImageEvaluator
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_poll_winner import store_result
from sana_mjhq_channel_optimizer import save_bank
from sana_offset_gradients import OUT, ROOT, bind, decode, decoder_model, native_state, scalar, source, updated
from sana_offset_mjhq import shifted
from single_image_io import atomic_save_png
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require


def register():
    spec=dict(cpu_gradient_protocol=digest(OUT/'protocol.json'),implementation=digest(Path(__file__)),
              scalar_features=digest(scalar.OUT/'features.npz'),
              design='Use the single saved fit8 L2 step regardless of its gradient half-split diagnostic. '
                     'Render actual PNGs for eight training suffixes and both native and repeated velocities of the '
                     'eight previously studied QDiff development holdout prompts. Score FD of each new eight-image set '
                     'combined with the identical 400 native MJHQ anchor features vs fixed real2500. '
                     'No alternative magnitude or direction and no change in the separately registered MJHQ GPU trigger.')
    store_result(OUT/'pilot_render_protocol.json',spec)
    return digest(OUT/'pilot_render_protocol.json')


def run():
    pin=register()
    pilot=read(OUT/'pilot.json')
    require(pilot['protocol']==digest(OUT/'protocol.json'),'Different proposed pilot')
    binding=dict(pilot=digest(OUT/'pilot.json'),protocol=pin)
    design=bind()
    model=decoder_model()
    evaluator=ImageEvaluator(device='cpu',batch_size=1)
    anchor,real=scalar.reference_banks()
    b=torch.as_tensor(pilot['proposed_offset'],dtype=torch.float32)
    outputs={}
    for split,runs in [('fit',('native',)),('heldout',('native','native_repeat'))]:
        rows=scalar.load_split(design,split)
        for execution in runs:
            tag=split+'_'+execution
            directory=OUT/'pilot_png'/tag
            directory.mkdir(parents=True,exist_ok=True)
            imgs=[]
            for index,r,d in rows:
                p=directory/(r['filename']+'.png')
                marker=directory/(r['filename']+'.json')
                origin=dict(**binding,id=r['id'],seed=r['seed'],execution=execution)
                if not marker.exists():
                    state=native_state(index,r,d,execution)
                    z=updated(state,np.zeros(32))
                    entry,arm=state[-2:]
                    require(source.tensor_sha(z[0])==entry['latent'][arm],'Different stock terminal latent')
                    with torch.no_grad():
                        rgb=decode(model,shifted(z,b,float(state[1].sigmas[-2])))
                        atomic_save_png(Image.fromarray(decoded_rgb_uint8(rgb)[0]),p)
                    store_result(marker,dict(**origin,png=digest(p)))
                s=read(marker)
                require(all(s[k]==v for k,v in origin.items()) and s['png']==digest(p),'Stale pilot image')
                imgs.append(p)
            x=evaluator.fid_features(imgs)
            with np.load(scalar.OUT/'features.npz',allow_pickle=False) as f:
                key=tag+'_stock'
                original=f[key]
                require([r['id'] for _,r,_ in rows]==f[split+'_ids'].tolist(),'Different heldout source')
            score=gaussian_fid(np.vstack((anchor,x)),real)
            base=gaussian_fid(np.vstack((anchor,original)),real)
            feat=OUT/(tag+'_offset.npz')
            save_bank(feat,ids=np.asarray([r['id'] for _,r,_ in rows]),features=x,stock=original)
            outputs[tag]=dict(stock=base,offset=score,delta=score-base,generated=408,real=2500,new_pngs=len(imgs),
                              image_hashes=[digest(p) for p in imgs],feature_sha256=digest(feat))
            print(tag,score,score-base,flush=True)
    store_result(OUT/'pilot_image_fd.json',dict(**binding,scored=outputs))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','render'))
    if cli.parse_args().stage=='register':
        register()
    else:
        run()
