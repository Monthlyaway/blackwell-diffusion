"""Use the official CUDA scorer in original batch context when a CPU feature exceeds the backend guard."""
from types import SimpleNamespace

from cleanfid.resize import build_resizer
import numpy as np
from PIL import Image
import torch

from pixart_clean_vjp import clean_features_from_decoded
import sana_ff_up_fid as prior


class BatchRow(torch.nn.Module):
    def __init__(self,model,batch,index):
        super().__init__()
        self.model,self.batch,self.index = model,batch,index

    def forward(self,x):
        exact = self.batch[self.index:self.index+1]
        prior.require(torch.equal(x,exact),'Surrogate image does not reproduce original clean resize')
        batch = torch.cat((self.batch[:self.index],x,self.batch[self.index+1:]),dim=0)
        return self.model(batch)[self.index:self.index+1]


def check_feature(x,target,context):
    diff = (x.detach().cpu()-torch.as_tensor(target)).float()
    high,ratio = float(diff.abs().max()),float(diff.norm()/torch.as_tensor(target).norm())
    prior.require(high<1e-5 and ratio<2e-6,context+f' max_abs={high}, relative_l2={ratio}')
    return dict(max_abs=high,relative_l2=ratio)


def image_vjp(rows,official,index,pixels,cot,evaluator):
    first = index//8*8
    whole = rows[first:first+8]
    require = prior.require
    require(len(whole)==8 and len(rows)%8==0,'Need original clean scoring batch')
    resize = build_resizer('clean')
    arrays = []
    for row in whole:
        with Image.open(prior.paths(row)[1]) as im:
            arrays.append(torch.from_numpy(resize(np.asarray(im.convert('RGB'))).copy()).permute(2,0,1).float())
    batch = torch.stack(arrays).cuda()
    position = index-first
    with prior.cap.score_precision():
        model = evaluator._inception().eval().requires_grad_(False)
        with torch.inference_mode():
            raw = model(batch)
        true = check_feature(raw,official[first:first+8], 'Ordinary CUDA PNG batch changed')
        receiver = BatchRow(model,batch,position)
        draw = pixels.detach().cpu().requires_grad_()
        wrapped = SimpleNamespace(device='cuda',_inception=lambda:receiver)
        with torch.enable_grad(),torch.jit.optimized_execution(False):
            feat = clean_features_from_decoded(draw,wrapped)
            forward = check_feature(feat,official[index:index+1], 'Gradient-enabled CUDA forward changed')
            ig, = torch.autograd.grad(feat,draw,grad_outputs=torch.as_tensor(cot[None]).to(feat))
    require(torch.isfinite(ig).all() and ig.float().norm()>0,'Invalid actual CUDA feature VJP')
    return ig,dict(backend='official_cuda_batch8',batch=[r['id'] for r in whole],position=position,
                   true_batch= true,vjp_forward=forward)
