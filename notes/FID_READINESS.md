# Held-out FID readiness (no test scoring started)

- `artifacts/data/test5000.json` contains 5000 unique official selected MJHQ IDs; all 5000 real reference files exist (606,367,523 bytes total). This inspection reads availability and manifest metadata only, not generated test scores.
- Existing `ImageEvaluator.fid_features()` reads and resizes image batches (default 8) before Inception, rather than keeping original 1024px images in RAM. A 5000 x 2048 float32 feature matrix is about 39 MiB; two matrices plus float64 covariance easily fit this host. There is no memory need to change the validated FID estimator.
- Existing clean-FID implementation uses clean resize and exact downloaded NVIDIA Inception weights, compares generated images to real MJHQ, and flags non-5000 scoring as exploratory. LPIPS and PSNR use paired BF16 instead.
- Current `score_runs.py` can score the entire test manifest by omitting `--limit`, and ImageEvaluator reuses loaded models across candidate runs. FID itself is recalculated for real references per candidate; a later reference-feature/stat cache can save repeated Inception passes, but should be keyed to ordered IDs, all source-image hashes, evaluator source hash, checkpoint hash and resize protocol.
- ImageReward currently executes scalar upstream `.score()` per image. `scripts/benchmark_reward_batch.py` checks batches 2/4/8 against scalar scores on 8 actual **search** images, with upstream preprocessing, tokenizer max_length=35, float MLP and normalization unchanged. It does not alter evaluation.py or invalidate current search score fingerprints. Batched adoption should require measured benefit plus tolerance verification.
- Do not start test generation/scoring until I7 search confirmation freezes configurations. Root owns that synchronization.

Eventual CPU command after freeze (paths chosen by root):

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src \
  .venv/bin/python scripts/score_runs.py \
  --runs results/pixart/test1024/FROZEN_METHOD \
  --reference results/pixart/test1024/bf16 \
  --manifest artifacts/data/test5000.json \
  --device cpu --threads 4 --metrics clip_score image_reward lpips psnr fid
```

This command is documented, not executed. The search watcher explicitly rejects test5000, so it cannot accidentally score a held-out run during exploration.

## Measured ImageReward batching result

CPU4, 8 actual search images, scalar warmed first, model load excluded:

| Mode | Seconds | Relative speed |
| --- | ---: | ---: |
| Upstream scalar | 2.9348 | 1.00x |
| Batch2 | 2.5345 | 1.158x |
| Batch4 | 2.7425 | 1.070x |
| Batch8 | 3.0998 | 0.947x |

All maximum absolute score deviations were at most `7.16e-7` (tolerance `1e-4`). Batch8 was slower on this host under concurrent workloads. This short diagnostic supports numerical equivalence but does not establish a robust throughput win; the validated scalar evaluator remains unchanged. Results: `results/reward_batch_validation.json`.

## End-to-end prerequisite audit after full data verification

`results/final_readiness.json` records successful full JPEG decode for all5000 references, exact official split/seed equality, and all evaluation asset hashes. Test embeddings are currently absent (0/5000 for PixArt, SANA and FLUX). The score command is ready once matched images exist; direct generation is not ready until GPU encoding is queued by root.

Concrete PixArt encoding command preserving the current encoder fingerprint:

```bash
PYTHONPATH=src:vendor/deepcompressor .venv/bin/python scripts/run_experiments.py encode \
  --model pixart --manifest artifacts/data/test5000.json \
  --encoder-override /home/agiuser/ycy/blackwell-diffusion/artifacts/models/flux/text_encoder_2
```

SANA and FLUX use the same command with their model name and **without** `--encoder-override`. Encoding is model-specific and must precede each model's generation. None of these commands has been executed by the CPU evaluation worker.

The new independent confirmation pool is `artifacts/data/search_confirm256.json`. Use it with `--limit 128` first, and omit the limit (or set256) for expansion. Its first128 and second128 were fixed before any scores; its full256 are disjoint from all original search128, calibration128 and test5000 captions/IDs. This pool also needs encoding with the same model provenance before generation. No reference-image download remains necessary.
