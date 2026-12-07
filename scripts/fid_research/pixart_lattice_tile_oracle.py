"""Compare fused rank32 buffers with a sum of actual GPU tensor-core partials."""
import hashlib

import torch

from pixart_rank32_atomic_lattice import GRID_EXP, TILE, require


def bits_identical(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def words_sha(tensor):
    values = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def bounded_sum(x, ordinary):
    """Keep one contiguous K tile live per original kernel call; zero tiles add exactly zero."""
    require(x.ndim == 2 and x.shape[1] > 0 and x.shape[1] % TILE == 0, 'Expected a complete padded K extent')
    tiles = x.shape[1] // TILE
    cap = (1 << 24) // tiles
    require(cap >= 1, 'No exactly representable integer left for a single input tile')
    masked = torch.zeros_like(x)
    total = None
    clipped = torch.zeros((), dtype=torch.int64, device=x.device)
    peak = torch.zeros((), dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[1], TILE):
        stop = start + TILE
        masked[:, start:stop] = x[:, start:stop]
        partial = ordinary(masked)[2]
        require(partial.dtype == torch.float32, 'Wrong native accumulator type')
        # FP64 allows a finite FP32 extreme to be scaled safely before clamping to int64.
        magnitude = partial.double() * (2. ** -GRID_EXP)
        rounded = magnitude.round()
        clipped += (rounded.abs() > cap).sum()
        peak = torch.maximum(peak, magnitude.abs().amax())
        ints = rounded.clamp(-cap, cap).to(torch.int64)
        total = ints if total is None else total + ints
        masked[:, start:stop] = 0
    require(torch.isfinite(peak).item() and total.abs().max().item() <= (1 << 24), 'Invalid native partial or integer sum')
    return total.float() * (2. ** GRID_EXP), dict(tiles=tiles, cap=cap, clipped_words=int(clipped.item()),
            peak_units=float(peak.item()), partial_words=total.numel()*tiles)


def compare(x, ordinary, plain, snapped, repeats=8):
    """All callables take the same inputs and the same physical, power-of-two-folded rank weights."""
    require(repeats >= 2, 'At least two genuine calls are needed')
    base = ordinary(x)
    control = plain(x)
    exact, audit = bounded_sum(x, ordinary)
    require(base[2].shape == control[2].shape == exact.shape, 'Different packed hidden shape')
    reference = snapped(x)
    require(all(bits_identical(base[i], candidate[i]) for i in (0,1) for candidate in (control,reference)),
            'A fused kernel modified the FP4 activation bytes or E4M3 group scales')
    require(bits_identical(reference[2], exact), 'Snapped fused hidden differs from the exact sum of native tile outputs')
    differences = []
    for _ in range(repeats-1):
        again = snapped(x)
        require(all(bits_identical(a,b) for a,b in zip(reference,again,strict=True)), 'Nondeterministic fused lattice buffers')
        other = ordinary(x)
        require(all(bits_identical(base[i],other[i]) for i in (0,1)), 'Ordinary FP4 activation bytes changed')
        differences.append(int((base[2].view(torch.int32) != other[2].view(torch.int32)).sum().item()))
    magnitude = torch.linalg.vector_norm(base[2].double()).item()
    require(magnitude > 0, 'No rank-down signal on the real capture')
    plain_error = torch.linalg.vector_norm(control[2].double()-base[2].double()).item()/magnitude
    require(plain_error <= 1e-5, 'Control wrapper changed the original BF16 rank-down beyond summation tolerance')
    return dict(**audit, repeats=repeats, shape=list(x.shape), packed_shape=list(exact.shape),
                codes_sha256=words_sha(base[0]), scales_sha256=words_sha(base[1]), exact_hidden_sha256=words_sha(exact),
                ordinary_vs_repeats_changed_fp32_words=differences, plain_relative_l2=plain_error,
                snapped_relative_l2=torch.linalg.vector_norm(exact.double()-base[2].double()).item()/magnitude)
