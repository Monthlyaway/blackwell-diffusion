CUDA validation finished successfully in 31.20 seconds. GPU process exited; nvidia-smi shows no compute processes. Only scripts/validate_cuda_metrics.py was modified; evaluation/runtime source hashes unchanged.

Report: results/cuda_metric_validation.json
Log: artifacts/logs/cuda_metric_validation_resume.log

Original tolerances were kept. Eight existing PixArt search images were scored twice each on CPU, default CUDA, and strict FP32 CUDA. Two existing images were used to compare Inception features; no FID estimate and no test5000 evaluation.

Diagnosis: default torch.backends.cudnn.allow_tf32=True, while cuda.matmul.allow_tf32=False. Disabling cuDNN TF32 reduced LPIPS CPU/CUDA max error from 2.7239322662353516e-5 to 5.960464477539063e-8. Default Inception relative L2 error 9.756319974368633e-4 also failed the original 1e-4 bound; strict FP32 reduced it to 6.134790925737976e-5 and passed. Thus default CUDA is NOT validated to original tolerances; strict FP32 CUDA is validated.

Strict CUDA versus fresh CPU maximum absolute errors:
- CLIPScore: 3.0517578125e-5 (tolerance 1e-3)
- ImageReward: 6.794929504394531e-6 (tolerance 1e-4)
- LPIPS: 5.960464477539063e-8 (tolerance 1e-5)
- PSNR: 0 (tolerance 1e-9)
- Inception features: max abs 1.6498565673828125e-4; relative L2 6.134790925737976e-5 (relative tolerance 1e-4)
All repeated CPU/CUDA scores and repeated CPU/strict CUDA features were bitwise identical. Fresh CPU versus saved CPU also passes (CLIP max 1.1444091796875e-5, ImageReward 5.066394805908203e-7, LPIPS and PSNR exactly identical).

Use both torch.backends.cuda.matmul.allow_tf32=False and torch.backends.cudnn.allow_tf32=False before metric evaluation. To avoid changing frozen evaluator source, configure these in the scoring runner/wrapper. NVIDIA_TF32_OVERRIDE=0 has not been separately validated here. The script records full per-sample scores, hashes, backend settings, package/asset provenance, and writes progress/failure status atomically rather than losing evidence at an assertion.
