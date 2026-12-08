# Repeated-pass FID selection on independent SANA generations

The two scores were frozen with timing classified as **prospective**. On 400 independent prompts, selector B minus A was **+0.0000 FID** (paired ten-group 95% interval [+0.0000, +0.0000]).

Both criteria chose the same physical head. Their held-out difference is zero by construction.

| Physical head | Search A | Search B | Held-out FID400 | Median s/image |
|---|---:|---:|---:|---:|
| stock | 103.6518 | 99.4723 | 104.7048 | 0.5603 |
| static | 104.5406 | 100.3136 | 105.1836 | 0.5607 |
| moment | 103.8501 | 99.5864 | 105.6689 | 0.5611 |

| Selector | Choice | Regret vs measured best | Three-margin MAE |
|---|---|---:|---:|
| mean_fid | stock | 0.0000 | 0.7838 |
| moment_fid | stock | 0.0000 | 0.8083 |

The three pairwise margins share arms. Their errors are descriptive. The interval conditions on the measured generation seeds.

[Frozen choices and Jensen decomposition](fit.json) · [Fit timing](fit_chronology.json) · [All held-out contrasts](holdout.json)
