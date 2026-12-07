# PixArt-Σ direct512 baseline failed; campaign moved to1024

First real BF16512 generation had severe structured/color artifacts (32 search samples: CLIP18.8668, ImageReward-1.8352). These scores are invalid as a quality baseline and never enter I7. Root stopped the partial baseline calibration and archived all512 captures/artifacts under artifacts/calibration/pixart_invalid512; image outputs are under results/pixart/invalid512 with INVALID.json and invalid config flags.

Controlled test used the same red diamond heart prompt, seed, cached positive/negative embeddings and downloaded checkpoint:
- Same512 denoising latent decoded by fresh VAE BF16,FP32,FP16: all artifacted, so decoder precision is not sufficient explanation.
- Full512 pipeline FP32,FP16,BF16, explicit PixArtTransformer2DModel versus generic Transformer2DModel, and SDPA MATH: all artifacted.
- SameBF16 model/prompt/seed at1024: visually normal faceted red diamond heart on wood.

Source: scripts/diagnose_pixart_vae.py, scripts/diagnose_pixart_transformer.py. Images and logs are preserved. This demonstrates a resolution-dependent inference failure, not quantization degradation. It does not prove the precise trained-distribution/positional-encoding mechanism. The checkpoint is the1024 model; square1024 denoising is now required. No hidden1024 generation followed by512 resizing is used in latency reports.

Fresh campaign:8 calibration+8 independent heldout prompts at1024, token samples2048, spatial budget32768 per layer. That retains4 complete image calls including both CFG branches at varied denoising steps, maintaining comparable temporal coverage to the original512 capture. All candidates will use the identical new1024 calibration source and cached text.
