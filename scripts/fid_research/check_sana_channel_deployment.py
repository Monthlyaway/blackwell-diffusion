"""Verify a deployed per-channel SANA scheduler against the registered offline FD update."""
from pathlib import Path

import torch

from blackwell_quant.research import sana_terminal_channel as deployment
import sana_terminal_channel_poll as poll
from sana_terminal_blend_register import CAPTURE, SOURCE, read, require, sha


def equal_words(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def audit():
    channel = poll.channel
    design = read(channel.parent/'design.json')['design']
    plan_path = poll.OUT/'protocol.json'
    plan = read(plan_path)
    directions = poll.signed_basis(plan['permutation'], plan['walsh_masks'])
    require(directions.tolist() == plan['directions'] and plan['poll_radius'] == .25, 'Different registered poll')
    half = plan['proposal_radii'][1]
    require(half == .5, 'Different channel proposal radius')
    gains = dict(stock=[0.]*32, h0_plus=(plan['poll_radius']*directions[0]).tolist(),
                 half=(-half*directions[1]).tolist(),
                 mixed=[float(x*r) for x,r in zip(directions[2], [0., .25, .5, -.25]*8, strict=True)])
    stock = channel.source.DPMSolverMultistepScheduler.from_pretrained(channel.source.SCHEDULER, local_files_only=True)
    solvers = {name:deployment.SanaTerminalChannelScheduler.from_scheduler(stock, a) for name,a in gains.items()}
    rows = []
    for split in ('fit','heldout'):
        for index, row, data in channel.scalar.load_split(design, split):
            # The offline FD evaluator reconstructs the first-draw prefix and exact step-20 update independently.
            state = channel.native_state(index, row, data, 'native')
            stock.set_timesteps(20)
            x = torch.randn(state[0].shape, dtype=torch.float32, generator=torch.Generator().manual_seed(row['seed']))
            latents = {name:x for name in solvers}
            for solver in solvers.values():
                solver.set_timesteps(20)
                require(equal_words(solver.timesteps, stock.timesteps) and equal_words(solver.sigmas, stock.sigmas),
                        'Different deployment schedule')
            for i, t in enumerate(stock.timesteps):
                require(equal_words(x[0].bfloat16(), data['latent'][i]), 'Different native transformer input')
                if i == 19:
                    require(equal_words(x,state[0]), 'Different final FP32 prefix')
                flow = channel.source.guided(data['native'][i], 4.5).unsqueeze(0)
                for name, solver in solvers.items():
                    require(equal_words(latents[name],x), 'Channel solver changed a prefix state')
                    latents[name] = solver.step(flow, t, latents[name]).prev_sample
                x = stock.step(flow,t,x).prev_sample
            require(equal_words(latents['stock'],x), 'Zero channel policy differs from stock')
            for name, value in latents.items():
                require(equal_words(value, channel.updated(state, gains[name])), 'Different FD replay for '+name)
            hashes = {k:channel.source.tensor_sha(v[0]) for k,v in latents.items()}
            require(len(set(hashes.values())) == len(gains), 'Check did not distinguish the channel policies')
            rows.append(dict(id=row['id'], split=split, terminal_latent_sha256=hashes))
    require(len(rows) == len({r['id'] for r in rows}) == 16, 'Incomplete capture panel')
    result = dict(device='CPU replay of archived native RTX 5090 guided velocities',
                  source_capture_binding=sha(CAPTURE/'fit/binding.json'), source_render=sha(SOURCE/'render.json'),
                  poll_protocol=sha(plan_path), gains=gains, scheduler_sha256=sha(Path(deployment.__file__)),
                  scalar_scheduler_sha256=sha(Path(deployment.__file__).with_name('sana_terminal_blend.py')),
                  checker_sha256=sha(Path(__file__)), independent_update_sha256=sha(Path(channel.__file__)),
                  exact_prefix_states=20*len(rows)*len(gains), exact_terminal_states=len(rows)*len(gains), rows=rows)
    poll.store_result(channel.out/'deployment_cpu.json',result)
    print(result['exact_prefix_states'], 'bitwise prefix states;', result['exact_terminal_states'], 'bitwise terminal states')


if __name__ == '__main__':
    audit()
