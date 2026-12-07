"""CPU mechanics regression for packed replay, complete-pipeline agreement and a nonzero-point VJP."""
from io import BytesIO
from unittest.mock import patch

from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, PixArtSigmaPipeline, PixArtTransformer2DModel
import numpy as np
import torch
from torch import nn

from blackwell_quant.evaluation import ImageEvaluator
import pixart_terminal_packed as replay
from pixart_terminal_gradient import pack_bias


class CpuPackedFixture(nn.Module):
    """Toy CPU projection with native tensor layouts; CUDA kernel validation is a separate GPU check."""
    def __init__(self, features, channels, rank=32):
        super().__init__()
        self.precision, self.wtscale, self.act_unsigned = 'nvfp4', 1., False
        self.register_buffer('bias', pack_bias(torch.linspace(-1, 1, channels, dtype=torch.bfloat16)))
        self.register_buffer('inverse', pack_bias(torch.arange(channels)).long().argsort())
        self.rank, self.channels, self.features = rank, channels, features

    def forward_quant(self, quantized_x, ascales, lora_act, output=None):
        n = output.shape[0]
        val = quantized_x[:n, :self.channels].float() / 8
        val = val + ascales[0, :n].float()[:, None] + 0.2 * lora_act[:n, :1]
        output.copy_((val + self.bias[self.inverse].float()).to(output.dtype))
        return output

    def forward(self, x):
        flat = x.flatten(0, 1)
        n, c = flat.shape
        h = (n + 255) // 256 * 256
        q = torch.zeros(h, c // 2, dtype=torch.uint8)
        q[:n] = (flat[:, :c // 2].float() * 8 + 30).round().clamp(0, 255).to(torch.uint8)
        a = torch.ones(c // 16, h, dtype=torch.float8_e4m3fn)
        l = torch.zeros(h, self.rank)
        l[:n] = flat[:, :self.rank].float()
        out = torch.empty(n, self.channels, dtype=x.dtype)
        return self.forward_quant(q, a, lora_act=l, output=out).reshape(x.shape[0], x.shape[1], self.channels)


class CpuWrapper(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.physical_in, self.physical_out = layer.in_features, layer.out_features
        self.out_features, self.physical_rank = layer.out_features, 32
        self.outer, self.spatial = 'unit', False
        self.native = CpuPackedFixture(self.physical_in, self.physical_out)

    def forward(self, x):
        return self.native(x)


def main():
    torch.manual_seed(203031)
    torch.set_num_threads(2)
    t = PixArtTransformer2DModel(num_layers=1, num_attention_heads=4, attention_head_dim=32, cross_attention_dim=128,
                                 caption_channels=32, sample_size=8, interpolation_scale=1, use_additional_conditions=False)
    v = AutoencoderKL(down_block_types=('DownEncoderBlock2D', 'DownEncoderBlock2D'),
                      up_block_types=('UpDecoderBlock2D', 'UpDecoderBlock2D'), block_out_channels=(16, 16),
                      norm_num_groups=4, layers_per_block=1)
    t = t.bfloat16().eval().requires_grad_(False)
    layer = CpuWrapper(t.transformer_blocks[-1].ff.net[2])
    t.transformer_blocks[-1].ff.net[2] = layer
    pipe = PixArtSigmaPipeline(transformer=t, vae=v.float().eval().requires_grad_(False),
            scheduler=DPMSolverMultistepScheduler.from_pretrained(replay.pilot.ROOT / 'artifacts/models/pixart/scheduler'),
            text_encoder=None, tokenizer=None)
    pipe.set_progress_bar_config(disable=True)
    embed = torch.randn(1, 4, 32, dtype=torch.bfloat16)
    mask = torch.ones(1, 4, dtype=torch.long)

    def generate(pipeline, _model, _row, resolution, steps):
        with torch.inference_mode():
            return pipeline(prompt_embeds=embed, prompt_attention_mask=mask, negative_prompt_embeds=torch.zeros_like(embed),
                negative_prompt_attention_mask=mask, generator=torch.Generator().manual_seed(17), height=resolution, width=resolution,
                use_resolution_binning=False, guidance_scale=4.5, num_inference_steps=steps, negative_prompt=None).images[0]

    e = ImageEvaluator(device='cpu', batch_size=1)
    bias = layer.native.bias[layer.native.inverse].clone()
    changed = bias.clone() + 32 * torch.randn(128).bfloat16()
    with patch.object(replay.pilot, 'generate_one', generate):
        c, original_img = replay.capture_packed(pipe, {}, 3, 16)
        serialized = BytesIO()
        torch.save(c, serialized)
        serialized.seek(0)
        c = torch.load(serialized, map_location='cpu', weights_only=True)
        info = c['packed']
        assert info['padded_rows'] == 256 and info['padded_rows'] > info['unpadded_rows']
        assert info['keywords'] == ['lora_act','output'] and info['positional'] == ['quantized_x','ascales']
        image, feature, audit = replay.replay_packed(pipe,c,bias,e,verify_original=True)
        np.testing.assert_array_equal(np.asarray(image), np.asarray(original_img))
        assert audit['capture_bias_exact']
        physical, original = layer.native.bias, layer.native.bias.clone()
        count = 0

        def terminal_only(_m, _a):
            nonlocal count
            count += 1
            if count == 3:
                physical.copy_(pack_bias(changed))
        try:
            with t.register_forward_pre_hook(terminal_only):
                changed_img = generate(pipe, 'pixart', {}, 16, 3)
        finally:
            physical.copy_(original)
        updated, y, audit = replay.replay_packed(pipe,c,changed,e)
        np.testing.assert_array_equal(np.asarray(updated), np.asarray(changed_img))
        print(audit, "pixel mismatches", np.count_nonzero(np.asarray(updated) != np.asarray(original_img)), "feature max abs diff", float(np.max(np.abs(y-feature))))
        assert not audit['capture_bias_exact'] and not np.array_equal(y, feature)
        g, audit = replay.packed_bias_vjp(pipe,c,changed,e,e,torch.randn(2048),expected_feature=y)
        assert torch.isfinite(g).all() and g.shape==(128,) and g.norm()>0
        assert torch.equal(layer.native.bias, original)
    print('Exact baseline and updated full-trajectory terminal-only fixture RGB, nonzero-point VJP L2',float(g.norm()))


if __name__ == '__main__':
    main()
