"""Compare the deployed 20-step scheduler with prefix replay on captured native SANA outputs."""
from pathlib import Path

import torch

from blackwell_quant.research import sana_terminal_blend as deployment
from pixart_poll_winner import store_result
import sana_terminal_blend as study
from sana_terminal_blend_register import CAPTURE, GRID, OUT, SOURCE, read, require, sha

render = study.render


def audit():
    design = read(OUT/'design.json')['design']
    binding = read(CAPTURE/'fit/binding.json')
    source = read(SOURCE/'render.json')
    solvers = {}
    stock = render.source.DPMSolverMultistepScheduler.from_pretrained(render.source.SCHEDULER,local_files_only=True)
    for alpha in GRID:
        solvers[alpha] = deployment.SanaTerminalBlendScheduler.from_scheduler(stock,alpha)
    results = []
    for split in ('fit','heldout'):
        for index, row, data in study.load_split(design,split):
            marker = SOURCE/'rows'/(row['filename']+'.json')
            require(sha(marker) == source['row_sha256'][index], 'Different captured terminal state')
            saved = read(marker)
            prefix, baseline = render.prefix(data,row['seed'],saved['prefix'])
            flows = [render.source.guided(raw,4.5).unsqueeze(0) for raw in data['native']]
            by_alpha = {}
            for alpha, solver in solvers.items():
                solver.set_timesteps(20,device='cpu')
                latent = torch.randn(prefix.shape,dtype=prefix.dtype,generator=torch.Generator().manual_seed(row['seed']))
                different_words = 0
                for i, timestep in enumerate(solver.timesteps):
                    different_words += int(torch.count_nonzero(latent[0].bfloat16() != data['latent'][i]))
                    if i == 19:
                        require(torch.equal(latent,prefix),'Deployment changed the original FP32 prefix')
                    latent = solver.step(flows[i],timestep,latent).prev_sample
                _, expected = render.suffix(data,'native',alpha,prefix,baseline)
                require(different_words == 0 and torch.equal(latent[0],expected),
                        'Deployment differs from native input words or the FID-fit suffix')
                by_alpha[str(alpha)] = render.source.tensor_sha(latent[0])
            results.append(dict(id=row['id'], split=split, capture=binding['ordered_receipts'][index],
                                original_row=sha(marker), terminal_latent_sha256=by_alpha))
    require(len(results) == len({r['id'] for r in results}) == 16,'Expected all 16 measured trajectories')
    store_result(OUT/'deployment_cpu.json',dict(scheduler_sha256=sha(Path(deployment.__file__)),
        checker_sha256=sha(Path(__file__)), source_render_sha256=sha(SOURCE/'render.json'), rows=results,
        alpha=list(GRID), guided_velocity_calls_per_trajectory=20, bitwise_equal_terminal_latents=16*len(GRID),
        device='CPU scheduler, using previously measured native RTX 5090 guided-velocity branches.'))


if __name__ == '__main__':
    audit()
