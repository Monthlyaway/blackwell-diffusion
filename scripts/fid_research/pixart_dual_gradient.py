"""Measure whether physical loss gradients and their preconditioned steps agree across the same 400 images."""
from pathlib import Path

import numpy as np
import torch

from pixart_large_real_fit import OUT as FID, PARENT
from pixart_large_real_kid_fit import OUT as KID
from pixart_last_step_fit import read
from pixart_reference_weight_gradient import cos
from pixart_shrunk_fid import direction
from pixart_terminal_gradient import checked_checkpoint, digest, record

OUT=FID.parent/'large_real_objective_geometry'


def main():
    folders={'FID':FID,'KID':KID}
    rows=read(PARENT/'fit_manifest.json')
    refs=[read(folder/'direction.json') for folder in folders.values()]
    if refs[0]['real_features_sha256']!=refs[1]['real_features_sha256']:
        raise ValueError('Real training bank differs')
    parts, moments={key:[] for key in folders},[]
    for row in rows:
        data=[checked_checkpoint(folder/'gradients'/(row['filename']+'.pt'),dict(run=entry['design_sha256'],id=row['id']))
              for folder,entry in zip(folders.values(),refs,strict=True)]
        if (data[0]['capture_sha256']!=data[1]['capture_sha256'] or data[0]['original_up_sha256']!=data[1]['original_up_sha256']
                or not torch.equal(data[0]['second_moment'],data[1]['second_moment'])):
            raise ValueError('Native activation or weight differs')
        for key,item in zip(folders,data,strict=True):
            parts[key].append(item['gradient'])
        moments.append(data[0]['second_moment'])
    gradients={k:torch.stack(v).double() for k,v in parts.items()}
    cov=torch.stack(moments).double().mean(0)
    ev,V=torch.linalg.eigh(cov)
    root=(V*ev.sqrt())@V.T
    rms=read(PARENT/'gradient_diagnostics.json')['statistics']['equivalent_output_rms']
    steps={key:direction(g,cov,rms)[0] for key,g in gradients.items()}
    raw=cos(gradients['FID'].sum(0),gradients['KID'].sum(0))
    angle=cos(steps['FID']@root,steps['KID']@root)
    slopes={k:{direction_name:float((g.sum(0)*step).sum()) for direction_name,step in steps.items()} for k,g in gradients.items()}
    overlap={}
    for k,f in folders.items():
        keep=np.array(read(f/'direction.json')['statistics']['shrinkage'])>0
        overlap[k]=np.flatnonzero(keep).tolist()
    record(OUT/'joint.json',dict(sources={k:digest(f/'direction.json') for k,f in folders.items()}, source_sha256=digest(Path(__file__)),
        raw_weight_gradient_cosine=raw, activation_metric_step_cosine=angle,
        per_image_weight_gradient_cosine_p10_p50_p90=np.quantile([cos(a,b) for a,b in zip(gradients['FID'],gradients['KID'],strict=True)],[.1,.5,.9]).tolist(),
        first_order_loss_delta_at_one_rms=slopes,activation_directions_retained=overlap,
        scope='Comparisons use the same 400 full-panel native training prefixes, identical physical parameter, '
              'and same 2500 real references. Each signed slope predicts loss change for a single native-equivalent '
              'output-RMS update before weight rounding. FID and unscaled polynomial KID have different units. '
              'Actual finite checkpoint effects and independent performance are measured separately.'),immutable=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
