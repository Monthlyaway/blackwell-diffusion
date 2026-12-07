# Pipeline design

All methods saved per layer in artifacts/calibration/{model}/{method}/{layer}.pt with tensors: down [r,in], up [out,r], residual [out,in] dequantized quantized residual, smooth [in], optional permutation [in], optional scales [out,in/16], global_scale scalar. State metadata names method/config, simulation activation convention. Calibration activations live artifacts/calibration/{model}/activations/{layer}.pt dictionary x [T,C] CPU BF16, profiles [denoising_steps,C], token_info. Native wrapper takes same state.

Root builds scripts/run_experiments.py for model loading, prompt encoding cache, per-layer hooks, calibrating all attention/feedforward nn.Linear under transformer_blocks (exclude output projection, embeddings, normalization). Full-model generation uses fixed prompts and seeds. Baseline images plus per-method images and per-sample timings record JSON. Official prompts eval manifest agent supplies JSON; handle first exploration short qdiff subset if pending.

Methods: naive; svd_iter rank32/16/8; I1 activation/error/combined; I2 ridge compensation; I3 four_over_six/weight_mse/output_mse; I4 outer token/group; I5 magnitude/temporal; I6 spatial2 strength4; I7 chosen configuration/combinations. Initial explore resolution512, full benchmark1024 separate labels. Do not mistake exploratory 512 results for official1024.
