Immediate ready sequence owned by root:
1. Wait until FLUX text_encoder_2 both verified shards exist. CLIP and VAE now complete. First T5 shard is proven byte-identical BF16 cast from PixArt.
2. Run encode --model flux first16 calibration +32 search; then actual native fused FLUX generate32 at512 and selected at1024. This runs while BF16 transformer still downloading.
3. Run PixArt prepare-pixart --encoder-override artifacts/models/flux/text_encoder_2 if its own F32 second shard is not yet complete; explicit override provenance retained. Matched baseline/candidates share embeddings. Later compare entire F32->BF16 second shard equality.
4. Calibrate actual PixArt all methods and strong baselines; run native images and evaluate search. Continue SANA/FLUX full downloads concurrently.
The standalone native synthetic full forward already passed; do not duplicate.
