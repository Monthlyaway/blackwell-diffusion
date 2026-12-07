"""Exercise the terminal capture, replay and Inception VJP with a small CPU PixArt pipeline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, PixArtSigmaPipeline, PixArtTransformer2DModel
import numpy as np
import torch

from blackwell_quant.evaluation import ImageEvaluator
import pixart_terminal_gradient as pilot


def main():
    torch.set_num_threads(1)
    torch.manual_seed(8080)
    transformer = PixArtTransformer2DModel(
        num_layers=1, num_attention_heads=2, attention_head_dim=16, cross_attention_dim=32,
        caption_channels=32, sample_size=8, interpolation_scale=1, use_additional_conditions=False)
    vae = AutoencoderKL(
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(16, 16), norm_num_groups=4, layers_per_block=1)
    pipe = PixArtSigmaPipeline(
        transformer=transformer.eval().requires_grad_(False), vae=vae.eval().requires_grad_(False),
        scheduler=DPMSolverMultistepScheduler.from_pretrained(pilot.ROOT / "artifacts/models/pixart/scheduler"),
        text_encoder=None, tokenizer=None)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_gradient_checkpointing()
    evaluator = ImageEvaluator(device="cpu", batch_size=1)
    embedding = torch.randn(1, 4, 32)
    mask = torch.ones(1, 4, dtype=torch.long)

    def generate(pipeline, _model, _row, resolution, steps):
        with torch.inference_mode():
            return pipeline(
                prompt_embeds=embedding, prompt_attention_mask=mask,
                negative_prompt_embeds=torch.zeros_like(embedding), negative_prompt_attention_mask=mask,
                height=resolution, width=resolution, num_inference_steps=steps, guidance_scale=4.5,
                use_resolution_binning=False, negative_prompt=None,
                generator=torch.Generator(device="cpu").manual_seed(5)).images[0]

    with patch.object(pilot, "generate_one", generate), TemporaryDirectory() as tmp:
        tensors, image = pilot.capture(pipe, {}, 3, 16)
        path = Path(tmp) / "terminal.pt"
        png = path.with_suffix(".png")
        pilot.save_tensors(path, tensors)
        image.save(png)
        # Compare against perturbing the actual frozen Linear bias at the
        # terminal call only. Test before RGB discretization, in FP32.
        channel = torch.zeros(32, requires_grad=True)
        actual_latent = pilot.replay_terminal(pipe, pilot.load_tensors(path), channel)
        cot_latent = torch.randn_like(actual_latent)
        analytic, = torch.autograd.grad(actual_latent, channel, grad_outputs=cot_latent)
        direction = torch.randn_like(channel)
        direction /= direction.norm()
        bias = transformer.transformer_blocks[-1].ff.net[2].bias
        original = bias.detach().clone()
        perturbed = []
        for sign in (1, -1):
            calls = 0

            def perturb(_module, _args):
                nonlocal calls
                calls += 1
                if calls == 3:
                    bias.copy_(original + sign * 0.05 * direction)

            try:
                with transformer.register_forward_pre_hook(perturb):
                    observed, _ = pilot.capture(pipe, {}, 3, 16)
                    perturbed.append(observed["x0"])
            finally:
                with torch.no_grad():
                    bias.copy_(original)
        fd = ((perturbed[0] - perturbed[1]) * cot_latent).sum() / 0.1
        predicted = analytic @ direction
        torch.testing.assert_close(fd, predicted, rtol=0.005, atol=2e-4)
        print({"physical_bias_central_difference": float(fd), "replay_derivative": float(predicted)})
        feature = evaluator.fid_features([png])[0]
        cotangent = np.random.default_rng(11).normal(size=2048)
        grad, audit = pilot.row_gradient(pipe, evaluator, path, png, feature, cotangent, torch.device("cpu"))
        assert torch.isfinite(grad).all() and grad.shape == (32,)
        assert audit["exact_guided_noise_latent_decoded_and_pil"] and audit["clean_feature_max_abs_error"] == 0
        print(audit)


if __name__ == "__main__":
    main()
