To root: CPU audit complete; see notes/FLUX_FUSED_VALIDATION.md and results/flux_fused_schema.json.
New script scripts/validate_flux_fused.py schema passed against actual 12B BF16 and native checkpoint headers: exactly304fusedgroups from418originaltargets, noCUDAinitialized.
Ready CPU full structural check once realgroups exist; ready numeric mode for GPU after customsvdstates. Numeric mode installs304actualgroups and checks realheldout X, Q/K/Vslices, scale serialization, bias, fusednorm/RoPE, and fusedGELU pairs. Notyet GPUrun.
Important fairness: officialcheckpoint uses perchannel wcscales + E4M3blockscale, custom uses FP32globalscale + identitychannel. Compare ideas to our customSVD as cleancontrol. Fusedpath retains officialW4A16adaptive norms, generic I4/I5/I6 retains BF16norms and has 9.375%more lowrankparams pernominalrank (418vs304group convention); run matched genericSVDcontrol.
No runtime/source fingerprints changed. Only own newscript andnotes/results.
