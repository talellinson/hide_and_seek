# Mask collapse: investigation record

Working notes from the investigation that produced the collapse check in
`HideAndSeek._check_for_collapse`. Kept because the numbers here are what the check's
constants are calibrated against, and because one follow-up idea (`baseline_gap`) is
designed but deliberately not implemented.

Everything here ran on an NVIDIA L4. Results are **not** reproducible across devices — the
same seed gives a different model on CPU — so treat the absolute numbers as device-specific.

## Why this started

Syn6 scored TPR 89.34 in `tests/baselines/syn_metrics.json` against ~97.6 from the frozen
AISTATS/ICML repo. Three hypotheses: a porting bug, seed variance, or the reworked
perturbation sampling.

### It was none of the three — it was the data draw

Feeding *identical* data to both models settles it:

| model | data generator | Syn6 seed 0 TPR |
|---|---|---|
| frozen | frozen | 97.6340 (matches the frozen repo's own table to 4 dp) |
| new | frozen | 97.5000 |
| new | new (`tests/synthetic.py`) | 89.3360 (matches our baseline) |

`tests/synthetic.py` is *logically* identical to the frozen `Data_Generation.py` — on the
same X the class probabilities agree to 2.2e-16 and the ground-truth masks are bit-identical
for all six datasets. The only difference is the X draw itself: legacy `np.random.randn`
(MT19937) versus `default_rng` (PCG64).

**No porting bug.** On identical data the median per-seed |TPR difference| between the frozen
and new model is 0.008-0.243 points, and on five of six datasets no seed differs by more
than 1 point.

**Sampling is irrelevant to TPR, and cannot be otherwise.** The mask is `net_hide(true_x)` and
never sees perturbed values, so test-time sampling cannot affect TPR/FDR. Confirmed anyway:
reverting the lambda ramp, the sampling, or both moves the Syn6 20-seed mean by 0.07 points.

**Seed variance is the whole story.** Syn6 is bimodal — seeds land at either ~88-89% or
~97-99%, nothing between. 5/20 seeds in the low mode for the frozen model, 6/20 for the new
one. 20-seed means agree: 95.938 (frozen/frozen), 95.572 (new/frozen), 95.144 (new/new).

A single seed is not a characterisation of these datasets. Seed 0 flatters the frozen repo's
published table by +3.11 (Syn3), +3.16 (Syn4) and +1.70 (Syn6) relative to its own 20-seed
mean.

## Collapse

Separately from the Syn6 question, some runs fail outright. Syn4 seed 15: TPR 42.06 (frozen
model) and 9.56 (new model) against ~98.8 median.

What collapse *is*, from the final per-feature selection rates:

```
seed    f0    f1    f2    f3    f4    f5   f6-f9   f10 (switch)
 15   0.01  0.00  0.00  0.00  0.70  0.00   0.00      0.00
  0   0.49  0.49  0.53  0.52  0.53  0.54   0.00      0.99
```

It kept one arbitrary feature and never found the switch feature. The unmasked baseline on
seed 15 reaches roc_auc 0.7822, the same as every other seed — so the signal was there and
learnable. The hider threw it away.

The mechanism is visible early. Healthy runs *grow* the mask while the penalty is still
negligible, then get pruned back; collapsed runs only ever shrink:

```
mask_mean   epoch 0    50     100    150    499
seed 0        0.509  0.616  0.813  0.804  0.368
seed 15       0.508  0.455  0.318  0.201  0.063
```

At epoch 100 the effective lambda is 0.012 — essentially no sparsity pressure — yet seed 15
is already shrinking.

## Detector selection

Three candidates were measured against the 240-run sweep (6 datasets x 20 seeds x 2 data
generators, lambda=0.3, 500 epochs). Exactly **one** of those runs is a severe collapse
(Syn4 seed 15, TPR 9.56). The next-worst are four Syn3 seeds at TPR ~74, which are *not*
collapsed -- normal mask size (0.27), normal roc_auc (0.89) -- but a different failure, the
same bimodality Syn6 shows.

| rule | flags | true | false pos | note |
|---|---|---|---|---|
| `growth_ratio < 0.5` | 14 | 4 | **10** | rejected |
| `final/initial mask < 0.2` | 1 | 1 | 0 | rejected on principle, see below |
| **`baseline_gap > 0.1`** | **1** | **1** | **0** | shipped |

### Why the mask-shape rules were rejected

Both are confounded by the dataset's target sparsity rather than by run health.

**Growth.** Syn1 seed 5 scores `growth_ratio = 0.000` -- the mask never grew at any point --
with TPR 99.98 and FDR 0.00. Syn1 needs 2 of 11 features, so the honest answer (0.18) is below
the ~0.5 the mask initialises at, and the correct trajectory is monotone shrinkage. No
threshold repairs this: the worst possible score belongs to a perfect run. Healthy growth
ratios by dataset make the confound plain:

```
dataset  median kept   growth min   growth median   below 0.5
Syn1        0.181        0.000         0.618         5 of 40
Syn2        0.364        0.318         0.836         3 of 39
Syn3        0.360        0.618         0.782         0 of 36
Syn4        0.377        0.264         0.955         1 of 37
Syn5        0.365        0.809         0.945         0 of 35
Syn6        0.473        0.564         1.000         0 of 28
```

**Final mask size.** Scores zero false positives on these six datasets, but only because they
all keep 18-47% of features. Scale the problem up -- 2 informative features in 100 -- and the
correct answer is `kept = 0.02`, i.e. 0.04 of the starting size, far under any workable
threshold. It would flag every healthy run on a wide dataset. Not shipped.

## The shipped check: `baseline_gap`

```
gap = score(unmasked SeekNet) - score(hide-and-seek),   on held-out data
```

Measuring against what the data itself supports is what makes it portable across datasets of
different width and sparsity. Healthy runs score at or *below* zero -- the masked model
usually beats the unmasked one, because masking regularises.

```
over 240 runs, lambda=0.3:
  flagged                     1 (Syn4 seed 15, TPR 9.56, gap +0.2087)
  false positives             0
  healthy (TPR>90, n=216)     gap in [-0.0395, +0.0212]
  threshold 0.1               9.8x above the worst non-collapsed run
```

Opt-in via `HideAndSeek(collapse_check=True)`, because it roughly doubles training time. The
verdict is produced by `evaluate()`, not `fit()`: on held-out data the margin is 9.8x, but
measured in-sample it falls to 2.9x (collapse +0.2472 against +0.0849 for Syn1 seed 5),
because the unmasked reference overfits the training set more than the masked model does.

### What it does not catch

Merely degraded runs. The four Syn3 seeds at TPR ~74 have gaps of +0.007 to +0.011, inside
the healthy range. Their masks are not collapsed; they recover a subset of the right features
on a hard mechanism. Detecting that would need a different signal, and nothing tested here
separated it from healthy variation.

## Files

| file | what |
|---|---|
| `exp_common.py` | loads the frozen `Data_Generation.py` by path so both environments generate identical data |
| `run_frozen.py` | runs the frozen model (needs the frozen repo's conda env) |
| `run_new.py` | runs this package, with ablation variants and either data generator |
| `diagnose.py` | faithful replica of `fit` with per-epoch instrumentation (gradients, saturation, mask stats) |
| `baseline.py`, `baseline_all.py` | unmasked SeekNet references |
| `results/` | raw JSON from every sweep described above |

`run_frozen.py` needs the frozen repo, which cannot share an environment with this package --
both answer to the import name `hide_and_seek`. See the main README's install section.
