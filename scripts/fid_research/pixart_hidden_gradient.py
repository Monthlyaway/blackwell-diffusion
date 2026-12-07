"""Evaluate whether prompt-varying native terminal low-rank activations predict image or FID-gradient variation."""
from pathlib import Path

import numpy as np
import torch

from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from pixart_last_step_fit import read
from pixart_terminal_gradient import ROOT, checked_checkpoint, digest, load_tensors, record

RUN = ROOT / "results/pixart/last_step_replay_v2"
UP = ROOT / "results/pixart/terminal_up_fid_v1"
ANCHOR = ROOT / "results/fid_protocol/anchor1000.json"


def evaluate(x, y, folds):
    predictions = np.empty_like(y)
    null = np.empty_like(y)
    for valid in folds:
        train = ~valid
        xm = x[train].mean(0)
        ym = y[train].mean(0)
        centered = x[train] - xm
        # Normalize the group as a whole, retaining physical relative scales across rank directions.
        gram = centered @ centered.T
        ridge = np.trace(gram) / len(gram)
        if not ridge > 0:
            raise ValueError("Unvarying input descriptor")
        alpha = np.linalg.solve(gram + ridge*np.eye(len(gram)), y[train] - ym)
        predictions[valid] = ym + (x[valid]-xm) @ centered.T @ alpha
        null[valid] = ym
    def cosine(a, b):
        return (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(1.e-20)
    improvement = np.square(null-y).sum(1) - np.square(predictions-y).sum(1)
    return dict(heldout_R2_vs_train_mean=float(improvement.sum()/np.square(null-y).sum()),
                cosine_mean_baseline=float(cosine(null,y).mean()),
                cosine_mean_predicted=float(cosine(predictions,y).mean()),
                fraction_reduced_squared_error=float(np.mean(improvement>0)))


def main():
    torch.set_num_threads(2)
    base = read(RUN/"design.json")
    current = read(UP/"design.json")
    if current["parent"] != digest(RUN/"design.json") or base["anchor_manifest_sha256"] != digest(ANCHOR):
        raise ValueError("Source changed")
    allrows = {r["id"]:r for r in read(ANCHOR)}
    ids = base["fit_ids"]
    categories = np.array([allrows[i]["category"] for i in ids])
    layout = analytic_offsets()
    source = read(RUN/"training.json")["iterations"][0]["starting_bias_sha256"]
    grad_receipt = read(RUN/"gradient_transfer.json")["row_hashes"]
    gradients, embeddings, descriptors, means, moments = [], [], [], [], []
    for ident in ids:
        name=allrows[ident]["filename"]
        path=RUN/"capture"/(name+".pt")
        sha=current["capture_sha256"][name]
        if digest(path)!=sha:
            raise ValueError("Capture changed")
        cap=checked_checkpoint(path,dict(run=current["parent"],id=ident))
        saved=checked_checkpoint(path.with_suffix(".baseline.pt"),dict(run=current["parent"],id=ident,capture_sha256=sha))
        h=unpack_hidden(cap["packed"]["lora_act"],layout).bfloat16().float().reshape(2,-1,32)
        if list(h.shape[:2])!=list(cap["ff"].shape[:2]):
            raise ValueError("Unexpected padding or CFG layout")
        # Both branches see the same latent. Separate conditional and unconditional token moments.
        mu=h.mean(1)
        v=(h-mu[:,None,:]).square().mean(1).sqrt()
        descriptors.append(torch.cat((mu.flatten(),v.flatten())).double().numpy())
        means.append(mu.double().numpy())
        flat=h.reshape(-1,32).double()
        moments.append((flat.T@flat/len(flat)).numpy())
        embeddings.append(saved["feature"].double().numpy().reshape(-1))
        grad_path=RUN/"gradients"/source/(name+".pt")
        if digest(grad_path)!=grad_receipt[str(grad_path.relative_to(RUN))]:
            raise ValueError("Gradient changed")
        gradients.append(load_tensors(grad_path)["gradient"].double().numpy())
    x, y, e=np.stack(descriptors),np.stack(gradients),np.stack(embeddings)
    # Each of four folds holds out one sample from every category. The second scheme holds out each complete category.
    folds_balanced=[np.arange(len(ids))//10==i for i in range(4)]
    if any(len(set(categories[f]))!=10 for f in folds_balanced):
        raise ValueError("Expected interleaved samples from ten categories")
    folded={}
    for key,folds in (("balanced_4fold",folds_balanced),("leave_category_out",[categories==c for c in sorted(set(categories))])):
        folded[key]={n:evaluate(x,z,folds) for n,z in (("fid_bias_gradient",y),("generated_inception",e))}
    mu=np.stack(means)
    cov=np.stack(moments).mean(0)
    eigen=np.linalg.eigvalsh(cov)
    branch_mean_second=np.einsum("pbi,pbj->ij",mu,mu)/(mu.shape[0]*mu.shape[1])
    within_spectrum=np.linalg.eigvalsh(cov-branch_mean_second)
    record(UP/"hidden_signal.json",dict(fit_design_sha256=digest(UP/"design.json"),source_code_sha256=digest(Path(__file__)),
           rows=len(ids),physical_rank=32,activation_second_moment_eigenvalues=eigen.tolist(),
           activation_participation_ratio=float(eigen.sum()**2/(eigen@eigen)),
           leading_direction_fraction=float(eigen[-1]/eigen.sum()),
           within_branch_centered_participation_ratio=float(within_spectrum.sum()**2/(within_spectrum@within_spectrum)),
           within_branch_centered_leading_fraction=float(within_spectrum[-1]/within_spectrum.sum()),
           token_within_branch_variance_fraction=float(1-np.square(mu).sum(2).mean()/np.trace(cov)),
           between_prompt_branch_mean_variance_fraction=float(mu.var(0).sum(1).mean()/np.trace(cov)),
           heldout_predictions=folded,
           scope="Descriptive fixed 40 training captures; gradients share one fitted FID bank. Ridge and descriptors fixed. "
                 "Predictions use only the two branches' token mean and standard deviation of the existing rank32 hidden. "
                 "The inference up projection itself acts on every token."))


if __name__ == "__main__":
    main()
