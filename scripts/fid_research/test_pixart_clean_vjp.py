"""CPU check of renderer RGB parity, saved-image feature parity, and a real VJP."""
import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor
from PIL import Image

from blackwell_quant.evaluation import ImageEvaluator
from pixart_clean_vjp import clean_features_from_decoded, decoded_rgb_uint8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+', type=Path, help='Same-resolution generated RGB PNG files')
    args = parser.parse_args()
    torch.set_num_threads(2)
    rng = torch.Generator(device='cpu').manual_seed(429)
    processor = VaeImageProcessor()
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        raw = torch.randn((2, 3, 67, 71), generator=rng).to(dtype)
        expected = np.stack([np.asarray(im) for im in processor.postprocess(raw, output_type='pil')])
        np.testing.assert_array_equal(decoded_rgb_uint8(raw), expected)
    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert('RGB')))
    pixels = np.stack(images)
    decoded = (torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 127.5 - 1).requires_grad_()
    np.testing.assert_array_equal(decoded_rgb_uint8(decoded), pixels)
    evaluator = ImageEvaluator(device='cpu', batch_size=len(images))
    expected = evaluator.fid_features(args.images)
    features = clean_features_from_decoded(decoded, evaluator)
    np.testing.assert_array_equal(features.detach().numpy(), expected)
    vjp, = torch.autograd.grad(features, decoded, torch.randn(features.shape, generator=rng))
    if not torch.isfinite(vjp).all() or vjp.norm() == 0:
        raise ValueError('Zero or nonfinite Inception input VJP')
    print(f'Exact RGB and {len(images)}×2048 clean features. VJP norm {vjp.norm().item():.8g}.')


if __name__ == '__main__':
    main()
