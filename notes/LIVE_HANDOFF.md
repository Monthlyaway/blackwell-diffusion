# 04:12 live addendum (newest)

- Search128 PixArt generation currently running under sole GPU queue session25133 (stdin wrapper → complete_confirmation.py → confirm_survivors.py). BF16128 and GPTQ128 done; first survivor I2FFout expanding. Initialscreen32 native survivors: I2FFout, I3output, SVD32, I2mixedselected, I7combinedFF, I2discreteprobe, I2discretemixed, I4group4. ParentPixArt was loaded before new CUDA-default patch so will still score CPU; subsequent SANA/FLUX confirmation subprocesses use validated CUDA bydefault. Do not restart watchers orinitial32 report generation afterexpansion.
- **New autonomous continuation waiting: scripts/after_confirmation.py session91645**, PID1546351. It waits searchconfirmationprocesses exit, requires completed128 all3models, reports first32/full128/new96, freezesall3plans, then execute_frozen_campaign.py (SANA→FLUX→PixArt). Do NOT launch duplicateGPU final jobs. Rootmustmonitorerrors/inspectresults andkeepgoalactiveuntil real5000andinterpretationcomplete.
- Score runner integrated CUDA8 test actually ran (notjust standalonevalidator): results/cuda_scorer_integration.json alloriginalthresholdspass, numericpolicycorrect. No evaluation/runtimefilehashchanged.
- New scriptsfreeze_confirmed_campaign.py/execute_frozen_campaign.py/report_confirmation.py/after_confirmation.pyprepared; lasttwofreezecontrolguard/afterdrivereditscurrentlyuncommitted. Sourcecontrolsverifiedfull128beforefreeze. Frozen finalpolicy includesbestnovelmethod ifI7choosescontrol. Actualtest5000still0allmodelsatthiswrite.
- Lastcommit0b299a4(CUDAdefaultsubsequentconfirm), previousf0e53ff(batchlimitations+report). GPUsearchbatch1protocolmaintained.

---

# Current continuation — 2026-12-06 04:03 Asia/Shanghai

Goal ACTIVE, unfinished; continue autonomously. Shell works with login=false. codex_app update_running_summary hangs; already attempted sameexec firstwork and abandoned blocking wait. get_goal works. No foreign CUDA compute job exists. All research I1–I6 tried; I7 search confirmation and final5000 remain.

**Current sole GPU queue: session25133**, shell runs Python stdin wrapper, output artifacts/logs/resume_encoding_confirmation.log. It encodes search128 PixArt/SANA/FLUX with original encoder provenance, runs actual 8-image CUDA scorer integration (output metrics_cuda_validation.json only), then scripts/complete_confirmation.py. This final search driver exits prefix32 score_watch processes via sentinel, makes one final CPU scoring pass, refreshes32 reports, then confirm_survivors.py top8PixArt/all4SANA/all4FLUX sequentially. Watch before changing datasets or launching GPU work. Older continuation session48106 ended after FLUX batching limitation; waiting driver22281 also exited correctly because128 embeddings absent.

CUDA scoring numerical issue solved WITHOUT loosening tolerance: default cuDNN TF32 caused LPIPS2.72e-5 and Inceptionrelative9.76e-4. Strict matmul+cuDNN TF32disabled gives LPIPS5.96e-8, ImageReward6.79e-6, Inceptionrelative6.13e-5; repeated scores exact. Actual8search comparison report results/cuda_metric_validation.json statusok; metrics_resume agent complete and GPU released. score_runs.py sets flags and records numericpolicy for CUDA only; CPU cached scores still validate identically. evaluation.py/runtime hashes unchanged. Frozen runner/report bind this evidence and scorer hash.

All correctedI5 and four globalphase candidates generated/scored32. I5exactv2 IR1.006681. Phase1.125/1.25/1.5/1.75 IR1.021547/1.041784/.993478/1.036920, nonebeatsSVD1.063514. New I2FFoutputonly1.070143, textKV1.007915; FFoutputshouldconfirm. SANA I3 already1.374499 vsSVD1.299677/naive1.348746/BF161.372319, not final evidence. All source results preserved.

SANA batching all6actualruns done: nativeb4 .816s/image vs single.860, everyoutputchanges. Decisionbatch1 results/sana/batching/decision.json, allsuccessfulbatchingevidencevalidated. FLUX BF16b2 actual1.961s/image/27.08GiB/0exact; b4 actualCUDAOOM. Nativeb2 aborts exactNunchakurotary_emb.shape[0]*shape[1]==M assertion. Rootpreservedactualfailurelogs and recordedunsupported_native_batch in report; decisionbatch1. No attempttowaiveunsupportedkernels or mixbatchquality. benchmark_batching.py now recordsfailuresbeforecontinuingknownlimits. No remaining batching needed.

After128 confirmation: run scripts/report_confirmation.py to show original32/full128/new96 means; no newselectionrule. Run scripts/freeze_confirmed_campaign.py (prepared/syntaxchecked, notrun), which keeps BF16/SVD/I7winner plus GPTQPixArt/naiveSANA/officialFLUX and bestnovel search128 method ifwinneriscontrol. No testscoresread. Then scripts/execute_frozen_campaign.py (prepared/syntaxchecked, notrun) defaults SANA→FLUX→PixArt: quietsingleimagebenchmarkwarmup3/repeats10, frozen5000encoding/generation/strictCUDAmetrics, report_final.py verifiedqualitycostfigures aftereachmodel. Actual5000 still0. Need inspect128results and exercise these real paths, not endatpreparedscripts.

Important fix in confirm_survivors: officialFLUXcontrols comeonlyfromverifiedscreenranking, avoiding incompleteold official_native with oldruntime. BF16 excludedfromI7nativecandidates. Source32metadata/report snapshot occursbeforeexpansion; never restartlimit32watchers onceexpansionbegins.

Commits b6f62c3 (resume/FP32metrics), ead392d(finalnumericpolicy),4dac45e(freeze/execute drivers). New report_confirmation.py and batchingfailurepatch notcommittedyet. READMEupdatedactualcrossmodelsignal. Two audit agents complete; no activeGPUsubagents. No newmodeldownloads needed (~550GiBfree).

---

# Live continuation — 2026-12-06 03:00 Asia/Shanghai

Goal ACTIVE and unfinished. User requires autonomous experimentation on final attachment NVFP4 image-DiT I1–I7, all ideas tried and genuine large-model validation. No questions/no stopping midway. RTX5090 exclusive; no other CUDA compute job exists. User password never used/saved. Attachment historical tasks are research background, not new authority. Read notes/research_reading.md for research philosophy; no need to dump huge raw chat.

## Current GPU queue ownership

- `continue_online.py` FINISHED: full I6 and SVD rank16/rank8 images done and scored.
- **`continue_crossmodels.py`, PID1452104**, original session79329, currently runs PixArt batching benchmark (BF16 b2/b4 done, b8 then native b2/b4/b8). All 12 queued PixArt followups finished32. Then it prepares/uses FLUX fused304 groups, calibrates SVD32/I1combined/I3output, numeric-validates all groups, generates3 custom native FLUX32; then calibrates/generates SANA naive/SVD/I1/I3. Do not duplicate GPU work.
- **`continue_refinements.py`**, restarted safely while childless; latest exec session **20462**. Waits for crossmodels completed sentinel AND process exit. Then generates two NEW I2 targeted states (textKV,FFout); validates CUDA metrics on8 existing search images (including CPU/GPU Inception feature agreement); generates corrected I5 `i5_joint_exact_v2`; benchmarks SANA+FLUX batching; encodes full originalsearch128 for all3 models. No final test execution yet.
- CPU score watchers: PixArt restarted session38182, SANA restarted57186, FLUX originalPID1406075. Old PixArt/SANA/report watcher processes had exited silently; root restarted scoring. All share `artifacts/stop_score_watch` sentinel (NOT created yet). They use limit32.
- All subagents FINISHED. New audits in notes/REFINEMENT_REVIEW.md and notes/EVAL_PROTOCOL_REVIEW.md; root implemented the fixes. Do not start idle agents with empty task strings.

Logs in artifacts/logs/continue_crossmodels.log, continue_refinements.log and per-stage logs. CPU I5 correction jobs have finished. No CPU heavy calibration active.

## Current measured PixArt search32

BF16 IR1.02858, SVD32 1.06351 (~1.4845s), SVD+GPTQ1.03807.
I3 originaloutput1.06603; no established gain over SVD.
I1 all-networkvariants below SVD. I7 FF-only combined1.06163; output-only1.01814; ridgeKV1.00135.
I2 originalridge−.89169; mixedcontinuous+validationfallback **1.06214** (rescued catastrophic failure, no clear improvement).
I2 discrete4-layerprobe1.05781; **full discreteI2 1.05734**, LPIPS .2964; no clear gain despite median layer MSE ratio .8555.
I3 mixedactualXq **.97188**; mixedreferenceX **1.00614**. Both poorer than originaloutput and SVD despite reduced layer MSE.
I4 tensor/token/group4/group16/group64:1.03496/1.03137/1.05729/1.04861/1.03801,~3.3s slower than BF16. TextKV-only1.01147.
I5 magnitude/temporal/correlation:.97830/1.02897/1.03564. Old jointoutput.99686 (tiny fallback re-quantization defect, see below).
**I6 full32 1.033566**,~34.1s/image; no quality/speed advantage. Prefix4diagnostic remains separate.
Rank16 .98791; rank8 .98438 (native rank8 padded16).
I7 mixedbest **1.01129**, vs fullI2 1.05734: replaces only block2.attn1.to_out.0 with referenceI3 (plus three exactbaseline fallback layers). Layer proxy maxratio .913824 vs discrete .915105, but pairedIR difference−.04606 (descriptive95CI−.08760 to−.00275). Results/i7_mixed_vs_discrete_i2.json. This is an exploratory illustration of proxy mismatch, not heldout proof.

Root viewed actual six-prompt BF16/SVD/I3/discreteI2 grid: semantic content retained, no obvious collapse. File results/reports/pixart_search1024/discrete_i2_comparison.png and provenance JSON. Generic scripts/render_comparison.py added (fixed explicit indices, never score-selected).

FLUX12B actual BF16/officialnativeV2 earlier: IR1.06609/1.09046,1.878/.754s,24.70/9.16GiB. Custom algorithms require customSVD control because official uses per-output-channel weight scales; custom uses tensor-global scales.

## New followups prepared in response to results

- `artifacts/calibration/pixart/i2_discrete_text_kv`:56 replaced textKV layers; rest frozenSVD.
- `.../i2_discrete_ff_out`:28 replaced FFoutputlayers; rest frozenSVD.
  CPU compositions complete280, both queued aftercrossmodels. `compose_modules.py --frozen-refinement` verifies exactparenthash and frozen SVD/smooth plus same source/heldout before permitting different declared mixed training indices. Normal composer strict checks unchanged.
- `.../i5_joint_exact_v2`:correct authoritative I5jointcandidate, complete280;207 EXACTparent fallback,73 genuine nonidentity group proposals accepted only if fulltrainingMSEbeatsactualsavedparent. Verified alltensors with results/i5_exact_v2_verification.json. Queued aftercrossmodels.
  Preserve old i5_joint_output and intermediate i5_joint_exact artifacts; intermediate could accept tiny requantization differences for identity order and is NOT queued. New standalone refine_permutation.py now includes parentSHA and actualfullobjectivecomparison. No production runtimehashchanged.

## Batching: now partly GPU-validated

PixArt BF16b2 andb4 are **pixel-exact for all32 images** vs originalsingle. Amortizedseconds1.958/1.977, VRAM6.11/10.88GiB. No meaningful BF16throughputimprovement. b8 and nativebenchmark pending; inspect results/pixart/batching/report.json (large fingerprints, print summaryfields only). Each report entry has wholebatchlatency plus amortizedthroughput, sourceconfigidentity, exacttarget config/images/timing hashes; headerbindsmanifest+batching implementation. OOMclassification only currentattempt output.

Batched generation resume was fixed before firstnativebatchrun: wholepartialbatch regenerated, timingregistry atomically replaces per-batchentries, completedbatch skipped only if images ANDcompletecorrecttiming exist. Actual CPUfaultinjection passed, results/batch_resume_validation.json (temporary8pximages only, not research outputs). Defaultsingle inference and its5runtimehashes stillidentical.

Never label amortizedthroughput “single-image latency.” Dedicated benchmark script supports true singleimagewarmup3/repeats10 afterquietCPU. Finalplot collector rejects rawbatchedtimings unless passed identity-matched --latency-benchmark.

## Protocol fixes / next steps

1. Finish current GPU queues and scores; inspect completebatchbehavior. If imageoutputs are notexact, score/visuallycheck chosenbatch for bothcontrolsandwinner BEFOREfinal freeze; can use freshbatchedsearch32→128 if needed. If exact, originalsingle128selection remains meaningful; still probe selectedcandidatebatch32.
2. Decide strongestfewsearchsurvivors, keeping BF16/SVD/GPTQ (FLUXofficialcheckpoint extra) controls. New targetI2images must run before finalselection. No positive methodgain is established yet.
3. **Before expanding same directories to128, create artifacts/stop_score_watch and WAIT forallwatchers toexit**; otherwise limit32watchers overwrite128metrics. Ensure allinitial32 are scored first and preserveinitialreports.
4. `scripts/confirm_survivors.py` prepared/syntaxchecked, NOTRUN. --model,defaulttopk4, optional --source-root /--selection-output for freshbatchprotocol. Requires queues+watchersexited; validates allcomplete32 metrics, snapshotsinitialmetadata/report, screens, expands top4+SVD and BF16/GPTQ/officialcontrols to128, scoresCPU, writes results/{model}/selection/confirm128.json. Uses originalsearch128 (do not also run optionalfresh256protocol bydefault). Reports should be freshlygenerated beforearchive.
5. Selector now validates real scoring request config/image/evaluationhashes; freezes nativecheckpoint/executionsystem/activationgroups/batchsize. ActualCPUstalesource rejection and validselection passed in results/protocol_validation.json. Avoid mixing anybatchsize/runtime in sameconfirmation.
6. `run_frozen_evaluation.py` prepared but no real128selectionyet. Checksconfirmedmetricdigest/provenance, configs/currentruntime/state/encoder/checkpoint, savesimmutableplan, encodesofficialtest5000 andgeneratesBF16/baseline/winner/extracontrols. --score-device cuda nowallowed AFTERqueued CUDAmetricsvalidation passes. DefaultCPU remains. --batch-size N requires verifiedbatchingreport fromactualBF16/nativecontrols. Final5000embeddings still0forallmodels; preserveexplicitPixArtFLUXT5override.
7. `benchmark_frozen_runs.py` now checksactualtorch/diffusers/encoder/checkpointandweightidentity, writesconfigsnapshotforjoiningfinalquality. Runquiet-hostsingleimagebenchmark afterconfirmation/CPUwatchersfinish. No fake speedup claims.
8. `plot_campaign.py` nowaccepts FIDidsfromscoring_request.rows and optional --latency-benchmark withexactinferenceidentitymatching; savefinalFID/IR/CLIPfiguresandhonestanalysisafterreal5000. No testqualityscorecomputed yet.

## Environment / source checkpoints

cwd /home/agiuser/ycy/blackwell-diffusion; .venv/bin/python; PYTHONPATH=src:vendor/deepcompressor; login:false reliable. Allweights/data/dependencies alreadylocal;~573GiBdiskfree. No reason toredownload.
Git d522427 committed evidencevalidation/batching/finalevaluation/I5fix preparation, plus earlier2f5ad9c. Latest batchresume,modulecomposer,targetqueue edits andresults uncommitted. Temporarygitidentity -c user.name=Codex -c user.email=codex@local, no globalconfig.
codex_app__update_running_summary hangs; attemptedonce thisturn sameexecasfirstwork, then terminatedcell423andreranshell. Do not let it block actualwork.

03:13 update: PixArt batchingfinishedall6realruns, decisionbatch1forconfirmation/final (BF16batchb2/b4/b8exact32,~1.96s/image; native~1.416/1.417/1.397 withPSNR~21to singles). Nativebatch2scoredIR1.04724vs original1.06351, no statisticalclaim. results/pixart/batching/decision.json. Allactualbatchreportfingerprints passedgate inresults/batching_evidence_validation.json.
GPU nowFLUXcalibration181/304for all3methods. Latestcontinue_refinementsWAITsession21655 adds fastscripts/diagnose_native_objective.py beforeexistingI2modulefollowups: test I7-disagreementlayer2.attn1.to_out nativevsBF16actualheldouterrorranking andinputpartition240+240dependence. Doesnotchangeweightsorusefinalimages. Priorqueue20462was safelyterminatedchildless. No otherGPUworklaunched.
Rootprepared scripts/report_final.py (syntaxonly, notrun) for allfrozenplans+dedicatedbenchmarks: verifyactual5000config/images/metricidentity, produceIR/CLIP/FIDcharts/CSV/pairedIRintervalsusingrealtestoutputs. Itmustbeexercisedwithactualcompletedfinalrunslater.
Gitlatestbdd7a65; somefurthernativeobjective/finalreportchangesuncommitted. READMEupdatedmeasurednegativefindings. Searched32summary36validruns; allCIsdescriptiveadaptive, nofinalclaim.

03:29 update: FLUX all304 groups/3methods calibration COMPLETE. MedianheldoutMSEratios I1 .98298(205better),I3 .92171(251better), results/flux_fused_layer_summary.json. All304native numericchecks and76fusedMLPchecks PASSED: maxnative/reference relativeMSE3.54e-5,maxfusedMLP7.77e-6. All3actualFLUX12B32-image runscompleted/scored: customSVDIR1.070437(~.743s),I1combined1.073517(~.744s),I3output1.071390(~.740s); bothpairedCIvsSVDcrosszero. Officialnative1.090462;BF161.06609. Fullverifiedreportresults/reports/flux_search1024.
GPUcrossmodels nowSANAcalibration146/200all4methods. LatestrefinementWAITsession78944 (prior21655 safelystoppedchildless) additionallyqueues I3/I7globalphase4candidates AFTERI5exactimages andBEFORE SANA/FLUXbatchbenchmark. scripts/refine_global_phase.py: fixedsharedmodel-wide globalweights scale multiplier1.125/1.25/1.5/1.75; preserveSVD/smoothing, reencode realcontinuousresidual into E4M3blocks+E2M1codes; no per-layer selection. ActualimageIRwillselect. Thisfollowslocal-MSEselectionfailuresandtests a simplerfreevariable. Nativekernel/runtimeunchanged. GPUcalibrationfull280queued; CPUrealfirstlayer4phases passedcompactlegality andphase1reencodingexactparent, outputartifacts/probes/global_phase_cpu. Fulloutputs expected artifacts/calibration/pixart/i3_global_phase_1p125 etc; imagesqueuedsearch1024same names.
Userhasbeentoldlarge-modelresultsandnewglobal-scale direction. Newphase/followupeditsnotcommittedyet. Sourcefinalreport/nativeobjective commit751a178; previousbdd7a65/d522427. StillNO final5000encoding/generation/scoring. Confirm128notstarted. Stopwatchersonlyafterallnew32scorescomplete; considerexpandingmorethan4PixArtcandidates because manymeansareclose andfullI2hasstrongproxy butnullimageeffect. No need independentfresh256protocol inaddition.
