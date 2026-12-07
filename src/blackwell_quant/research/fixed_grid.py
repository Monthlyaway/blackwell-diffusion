"""Fixed NVFP4 weight grid shared by future I2/GPTAQ/Qronos controls.

This is a numerical projection, not a native kernel or a scale calibrator.
The grid is in the saved residual's physical column order, after any stored
model permutation. A solver's visit order must be passed as physical_columns;
it must not create new blocks from that visit order.
"""
from __future__ import annotations

import torch

from blackwell_quant.quantizer import round_e2m1


class FixedNVFP4Grid:
    """Saved E4M3 block16 scales times one FP32 tensor-global scale.

    Projection uses FP32 normalized coordinates and the existing E2M1
    round-to-nearest/even encoder. Results are FP32 legal scaled values, with
    no BF16 writeback. Zero-scale blocks contain only zero. This does not
    emulate NativeQuantLinear's BF16 cast or the vendor exporter's argmin
    tie rule; CUDA export/execution equivalence needs separate validation.
    """

    def __init__(self, block_scales: torch.Tensor, global_scale: torch.Tensor):
        scales = block_scales.detach().float()
        outer = global_scale.detach().float()
        if scales.ndim != 2 or min(scales.shape) < 1:
            raise ValueError("Expected nonempty [out,in/16] block scales")
        if outer.numel() != 1 or outer.device != scales.device:
            raise ValueError("Expected one global scale on the block-scale device")
        if not bool(torch.isfinite(scales).all()) or bool((scales < 0).any()):
            raise ValueError("Block scales must be nonnegative and finite")
        if not torch.equal(scales, scales.to(torch.float8_e4m3fn).float()):
            raise ValueError("Saved block scales must be exact E4M3 values")
        if not bool(torch.isfinite(outer).all()) or not bool(outer > 0):
            raise ValueError("Global scale must be finite and positive")
        self.block_scales = scales.clone()
        self.global_scale = outer.reshape(()).clone()
        self.shape = (scales.shape[0], scales.shape[1] * 16)
        self._effective = self.block_scales * self.global_scale
        if not bool(torch.isfinite(self._effective).all()):
            raise ValueError("Effective scales must be finite in FP32")

    @classmethod
    def from_state(cls, state: dict) -> "FixedNVFP4Grid":
        """Read grid metadata from an existing expanded or compact state.

        No weights are quantized and no scales are estimated. The legacy
        artifact scale_floor is not a physical scale: native zero remains zero.
        """
        if "residual_storage" in state:
            storage = state["residual_storage"]
            if storage["format"] != "nvfp4_e2m1_packed_v1":
                raise ValueError("Unknown compact residual format")
            shape = tuple(storage["shape"])
        else:
            shape = tuple(state["residual"].shape)
        if len(shape) != 2 or shape[1] % 16:
            raise ValueError("Expected saved [out,in%16==0] residual")
        grid = cls(state["scales"].reshape(shape[0], -1), state["global_scale"])
        if grid.shape != shape:
            raise ValueError("Saved scale count and residual shape disagree")
        return grid

    def scales_for(self, physical_columns=None, *, output_rows=slice(None)):
        """Return effective scales for original columns, optionally row-sliced.

        None means the entire [out,in] matrix; an integer returns [out]; a
        1D LongTensor returns [out,len(columns)] in the supplied visit order.
        output_rows is a slice, so output chunking preserves matrix axes.
        """
        if not isinstance(output_rows, slice):
            raise TypeError("output_rows must be a slice")
        scales = self._effective[output_rows]
        if physical_columns is None:
            return scales.repeat_interleave(16, dim=1)
        if isinstance(physical_columns, int):
            if not 0 <= physical_columns < self.shape[1]:
                raise IndexError("Physical column outside saved residual")
            return scales[:, physical_columns // 16]
        if (not isinstance(physical_columns, torch.Tensor)
                or physical_columns.ndim != 1 or physical_columns.dtype != torch.long
                or physical_columns.device != scales.device):
            raise TypeError("physical_columns must be a 1D LongTensor on the grid device")
        if bool(((physical_columns < 0) | (physical_columns >= self.shape[1])).any()):
            raise IndexError("Physical column outside saved residual")
        return scales.index_select(1, physical_columns // 16)

    def project(self, values: torch.Tensor, physical_columns=None, *, output_rows=slice(None)):
        """Nearest/even projection using saved scales, returning exact FP32 values.

        For a sequential solver use project(w[:, j], int(order[j])); for a
        reordered block use project(w[:, first:last], order[first:last]).
        Inputs and scales must have identical shapes; broadcasting is refused.
        """
        scales = self.scales_for(physical_columns, output_rows=output_rows)
        if values.shape != scales.shape or values.device != scales.device:
            raise ValueError("Values must match selected grid shape and device")
        values = values.float()
        if not bool(torch.isfinite(values).all()):
            raise ValueError("Projection values must be finite in FP32")
        nonzero = scales != 0
        denominator = torch.where(nonzero, scales, torch.ones_like(scales))
        codes = round_e2m1(values / denominator)
        # round_e2m1 uses sign(), which canonicalizes an already-negative zero.
        # Restore its sign so reprojecting saved values preserves nibble bytes.
        projected = torch.copysign(codes * scales, values)
        return torch.where(nonzero, projected, torch.zeros_like(projected))

    def candidates(self, physical_columns, *, output_rows=slice(None)):
        """All 15 distinct signed E2M1 levels on the selected physical grid.

        The last axis contains sorted levels. A zero-scale block repeats zero.
        I2 can enumerate these while retaining its incumbent on objective ties;
        that optimizer rule differs from nearest/even projection ties.
        """
        scales = self.scales_for(physical_columns, output_rows=output_rows)
        levels = scales.new_tensor([-6., -4., -3., -2., -1.5, -1., -.5,
                                   0., .5, 1., 1.5, 2., 3., 4., 6.])
        return scales[..., None] * levels
