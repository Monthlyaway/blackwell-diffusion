Root runtime implementation status

- scripts/run_experiments.py encode/capture/generate and scripts/campaign.py prepare-pixart or generate-pixart-search.
- runtime target counts from actual pretrained PixArt / meta architecture others: PixArt 280 matrices, 594,542,592 weights; SANA 200 matrices, 1,559,756,800 weights (includes 40 true1x1 FFN convolutions); FLUX 418 matrices, 8,606,711,808 weights. FLUX norm projections remain BF16 in custom wrapper backend, while official Nunchaku checkpoint uses W4A16 there. Must disclose this difference in system comparisons.
- PointwiseQuant adapts SANA FFN1x1 conv to native Linear; tested CPU algebraic equivalence. Depthwise3x3 stays original.
- Native I6 integrated spatial/image_tokens flags; text and mixed sequence layers explicitly excluded. Reference passes round_scale_first=False.
- Capture includes bounded full2D frames across calls for I6 and exact I4 raster grouping, normal x tokens across ALL calls, profiles allsteps. Independent --activation-dir supported.
- State config primitive torch version string avoids weights_only serialization failures. BF16 reference holds BF16 factors rather than duplicating fullfloat32 FLUX model.
- Replacing layers iterates names only, releasing old layers progressively, to avoid retaining 24GB original FLUX plus full packed replacement.
- Pipeline textual prompt preprocessing matches public __call__ defaults (PixArt clean_caption=True; SANA complex_human_instruction; FLUX256 tokens at4steps guidance0).

2026-12-06 continuation:
- Encoder caches now fingerprint complete encoder weights, tokenizers, package versions, and preprocessing. Generation configs include that provenance and resume requires equality. Explicit PixArt T5 override supported and disclosed.
- First PixArt T5 F32 shard cast to BF16 exactly matches entire pinned FLUX BF16 shard SHA; results/t5_shard_reuse.json. Second shard not yet compared.
- Generation preserves cumulative prompt/seed registry, rejects unverifiable existing PNGs. Campaign validates capture protocol, encoder/runtime hashes, full280 files before reuse; stale captures are archived.
- scripts/ready_first_images.py is running (session16794), waits for verified FLUX T5 then runs actual native FLUX32@512 and8@1024, then PixArt16capture+32search preparation. GPU otherwise reserved for this root queue.
- MJHQ data complete and all5128 selected references extracted, SHA verified. No generated-model quality measurement yet.
- Download engine now uses smaller2MiB HTTP ranges inside persisted16MiB blocks and per-file advisory locks. Background remaining FLUX BF16 shards/SANA encoder+VAE prefetch runs session4239; mainFLUX session1343, SANA78009, PixArt82402, BF16T5second48064. Old sessions10621/28543/90661 were terminated/replaced deliberately. ready queue session16794.
