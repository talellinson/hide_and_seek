# hide-and-seek

Feature selection with a mask network, per instance or once for the whole dataset.

Two networks train jointly against one objective. The **hider** proposes a soft mask over the
input features. The **seeker** sees a mixture — the true value where the mask is on, a "null"
draw from a perturber where it is off — and has to predict the target from that. A penalty on
how much the mask keeps forces the hider to surrender every feature the seeker does not
genuinely need.

What survives is a feature selection. By default it is per instance: different rows can select
different features, which is the point of asking a network for the mask. Set
`feature_selection="global"` and the hider becomes a single vector instead, giving one feature
subset for the whole dataset — see [Global selection](#global-selection).

The method was first described in *Hide&Seek: Learning to Explain in an End-to-End
Differentiable Network*. This is a port of the ICML 2026 implementation, restructured as
a class to build on — see [Differences from the paper code](#differences-from-the-paper-code).

## Install

Install into a virtualenv of its own, **not** into the `hide-and-seek` conda env the frozen
ICML 2026 repo runs in:

```bash
python -m venv --system-site-packages .venv   # reuses the conda env's torch / scikit-learn
source .venv/bin/activate
pip install -e ".[dev]"
```

`--system-site-packages` means torch and scikit-learn come from the underlying environment
instead of being reinstalled, so the venv costs nothing but keeps the two projects apart.
Needs Python ≥ 3.9; CUDA is used automatically and is required by the tests.

### Why the separate env

Both this package and the frozen repo answer to the import name `hide_and_seek`, and the
frozen one has no `__init__.py` — it is a PEP 420 *namespace* package. When Python scans
`sys.path` it records a namespace portion and keeps looking, and a regular package found
later wins outright. So installing this package anywhere in the same environment shadows the
frozen one no matter that the frozen repo's own `repo_paths.py` (in `AISTATS_2026/`) puts the frozen root at `sys.path[0]`:

```
ImportError: cannot import name 'train_nn' from 'hide_and_seek.model'
             (~/projects/hide_and_seek/src/hide_and_seek/model.py)
```

Neither `PYTHONPATH` nor `sys.path.insert` can fix that — position is not what decides it.
Keeping this package out of the conda env is what keeps the frozen repo runnable.

## Use

```python
from hide_and_seek import HideAndSeek

hs = HideAndSeek(task="classification", lmbda=0.3, n_epochs=500, seed=0)
hs.fit(x_train, y_train)

mask   = hs.explain(x_test)                       # (n, p) soft mask in (0, 1)
binary = hs.binary_mask_                          # (n, p) thresholded at 0.5
proba  = hs.predict_proba(x_test)
scores = hs.evaluate(x_test, y_test, g=g_test)    # TPR/FDR/F1 + accuracy/roc_auc/pr_auc
```

`x` is `(n_samples, n_features)`. For classification `y` is either a label vector or one-hot
rows; for regression it is a value per row (`predict_proba` is for classification only; it raises
`AttributeError` for regression, where `predict` gives the values). `g` is optional per-instance ground truth, same
shape as the mask, with 1 where a feature genuinely drives that row's target — supply it and
`evaluate` scores the masks themselves, not just the predictions.

Everything works down to a single row, including `explain` and `evaluate`. A one-vs-rest AUC
is undefined when a class has no positive examples, so on a slice missing a class — a single
instance among them — `roc_auc` and `pr_auc` come back as `nan` with a warning rather than
silently. Accuracy and the mask metrics are unaffected.

`python examples/toy_example.py` runs the whole thing on the Syn4 benchmark.

### Global selection

`feature_selection="global"` swaps the hider MLP for a single learnable vector, so one mask is
shared by the whole dataset instead of one being read off each instance:

```python
hs = HideAndSeek(feature_selection="global", lmbda=0.3, n_epochs=500, seed=0)
hs.fit(x_train, y_train)

hs.global_mask_        # (p,) the one soft mask
hs.explain(x_test)     # (n, p) still — every row identical
```

The mask is `sigmoid(theta / T)` and the penalty is its mean over the `p` features, which is
the same `[0, 1]` scale the instance-wise penalty uses, so `lmbda` carries over between modes
(its best *value* still needs retuning per dataset). The per-row shape is kept so `evaluate`,
`mask_metrics` and `g` all keep working — scoring one shared mask against per-instance ground
truth is exactly how you see what a global selection can and cannot express.

**`mask_temperature` defaults to 0.1 here rather than 1.0**, and that matters more than it
looks. A global mask value is a single parameter, and Adam moves one parameter by at most
about `lr` per step whatever its gradient — so at `T=1.0` its logit travels only `n_epochs *
lr` over a run and the mask is measured stuck in `[0.30, 0.65]`, never separating. Temperature
divides into the gradient too, and Adam is invariant to a constant gradient rescale, so the
step in the logit is unchanged while the *effective* logit travels `1/T` times as far. Across
Syn1–Syn3 the two settings pick the same features — the ordering survives even near 0.5 — but
saturating is worth 0.05–0.09 `roc_auc`, because a mask at 0.5 never lets the seeker see a
clean feature. Giving the hider its own learning rate buys the same travel; it was not added,
because it needs a second knob to say what temperature already says.

Syn4–Syn6 switch which features matter on the sign of feature 10, so no single global mask can
be right on them — they are the instance-wise benchmarks, and a global run on them shows the
ceiling rather than a bug.

### What you get back

| Attribute | |
|---|---|
| `mask_`, `binary_mask_`, `pct_selected_` | the most recent `explain` |
| `mask_train_`, `binary_mask_train_` | masks over the training set |
| `feature_importances_` | column means of `mask_train_` — how often each feature survives |
| `global_mask_` | the one shared mask, `feature_selection="global"` only |
| `x_mean_`, `x_scale_` | feature standardisation actually applied (`None` if off) |
| `y_mean_`, `y_scale_` | target standardisation, regression only |
| `history_` | per-epoch `loss`, `task_loss`, `mask_mean`, `lmbda_eff` |
| `net_`, `net_.hide`, `net_.seek` | the torch modules |
| `perturber_` | fitted perturber; `perturber_.reference_` is the bank it draws from |
| `n_features_in_`, `num_classes_`, `classes_` | fitted data shape |
| `mask_collapsed_`, `baseline_gap_` | collapse verdict, when `collapse_check=True` |

`get_params()` returns the full config, `summary()` prints a readable dump, and
`save(path)` / `HideAndSeek.load(path)` round-trip a fitted model including its scalers and
perturbation bank.

### Knobs that matter

**`lmbda`** is the one to tune. It weights the mask-size penalty, so it sets how sparse the
masks come out. The default 0.3 was tuned for the paper's 11-feature synthetic data and does
not transfer — the same paper used 2.8 for a 100-feature version. Retune it for your data.

`lmbda_warmup` and `lmbda_exponent` shape how the penalty phases in. The mask is left
unpenalised early so the seeker can first learn something worth masking; the penalty then
ramps up, reaching full strength at the end of training by default. Set `lmbda_warmup=0.5` to
reach it halfway and hold.

`mask_temperature` divides the hider's logits before the sigmoid — below 1.0 pushes masks
toward hard 0/1. It defaults to 1.0 instance-wise and 0.1 for global selection, for the reason
in [Global selection](#global-selection).

`feature_selection` chooses between a mask per instance (`"instancewise"`, the default) and one
mask for the dataset (`"global"`).

## Detecting a collapsed run

Occasionally the hider gives up the informative features instead of pruning the useless ones,
and the resulting mask means nothing. It is rare — 1 run in 240 across the six benchmarks at
the tuned λ — but silent, and the masks still look like masks.

```python
hs = HideAndSeek(collapse_check=True)      # off by default: roughly doubles training time
hs.fit(x_train, y_train)
scores = hs.evaluate(x_test, y_test)       # warns here if the run collapsed
scores["baseline_gap"], scores["collapsed"]
```

`collapse_check` trains a second seeker on the *unmasked* features as a reference, and
`evaluate` reports how much predictive score the masking cost:

```
gap = score(unmasked reference) - score(hide-and-seek)
```

Healthy runs come out at or **below** zero — masking usually beats the unmasked model, because
it regularises. A clearly positive gap means masking destroyed signal rather than removing
noise. Over 240 runs the one genuine collapse scored +0.209 while every healthy run fell in
[-0.040, +0.021], so the 0.1 default sits with a ~10× margin.

The verdict comes from `evaluate` rather than `fit` because it needs held-out data; measured
in-sample the margin shrinks from 9.8× to 2.9×, since the unmasked reference overfits more
than the masked model does.

This catches *severe* collapse only. It will not flag a merely degraded run, and rules based
on the mask itself — did it grow, did it end up small — were tested and rejected: whether a
healthy mask grows or shrinks depends on the dataset's target sparsity, not the run's health.
`experiments/collapse/README.md` has the measurements.

## Perturbations

The perturber supplies the null values that stand in for hidden features, and it decides what
"this feature matters" actually means.

- **`draw_marginal`** (default) draws each feature independently from its training marginal,
  destroying all dependence between features. A feature is selected if it carries information
  about `y` at all.
- **`conditional_rf`** draws each feature from its training conditional given the other
  features, via random-forest leaf co-occurrence. Dependence between features is preserved, so
  a feature is selected only if it carries information *beyond* what the others already carry.
  Slower — it fits one forest per feature.

```python
HideAndSeek(perturbation="conditional_rf",
            perturbation_kwargs={"n_estimators": 100, "min_samples_leaf": 30})
```

Both obey one contract: **a perturber is fit once on the training features, and every value it
emits comes from that bank, with replacement.** `sample(X)` returns one null row per row of
`X`, for any number of rows down to one — it uses `X` only for its row count and, in the
conditional case, for the other columns of each row as conditioning context.

This matters in both directions. The seeker is trained against the training-set null, so
prediction has to use that same null or the model is scored against a reference it never saw.
And a single-instance explanation has no distribution of its own to draw from.

To add a method, subclass `Perturber` and implement `_fit` / `_sample`, then register it in
`PERTURBATION_METHODS`.

## Layout

```
src/hide_and_seek/
  model.py           HideAndSeek — the class you use
  nets.py            HideNet, GlobalHideNet, SeekNet, HideAndSeekNet
  perturbations.py   Perturber, MarginalPerturber, ConditionalRFPerturber
  losses.py          lambda_schedule, task_loss, mask_penalty, total_loss
  metrics.py         mask_metrics, classification_metrics, regression_metrics
experiments/
  collapse/          the mask-collapse study (its own README)
  synthetic/         the synthetic-data runs and the lambda tuning notebook
examples/            toy_example.py
tests/               the suite; baselines/ holds the recorded Syn1-Syn6 numbers
```

The package's public API (`hide_and_seek/__init__.py`) also exports `MaskCollapseWarning`,
`make_perturber`, `PERTURBATION_METHODS`, `mask_penalty` and `regression_metrics`.

`pytest -q` runs the suite. It needs a CUDA device — the same seed does not give the same
model on CPU, so there is one device and one set of recorded numbers rather than a second
set that would have to be kept in step.

## Benchmark baselines

`tests/test_syn_baselines.py` runs the six Syn1–Syn6 benchmarks and checks TPR/FDR/F1 against
numbers recorded in `tests/baselines/syn_metrics.json`, to 8 decimal places. It is the safety
net for refactoring: a change meant to preserve behaviour should leave every number untouched.

The tolerance is not as delicate as it looks. Masks are thresholded at 0.5, so the metrics are
a discrete function of the trained model — either the binary masks come out identical and the
scores match to full float64 precision, or one row flipped and the scores move in the third
decimal or sooner. Nothing lands in between, so 1e-8 sits in an empty gap.

Baselines are keyed by the GPU model they were recorded on — the same seed does not give the same
model on different hardware. A device with no recorded baseline is skipped, with a message
saying so. Baselines exist for the NVIDIA L4, the L40 and the RTX PRO 6000 Blackwell (the GPU the
structure-learning project runs on); the results of two GPU models agree only within seed noise.
`tests/syn_seed_spread.py` measures that noise (Syn1-Syn6 over a range of model seeds; its
outputs are in `tests/baselines/seed_spread/`).

```bash
python tests/record_syn_baseline.py                  # default CUDA device
python tests/record_syn_baseline.py --device cuda:1  # a specific GPU
python tests/record_syn_baseline.py --dry-run        # print the table, write nothing
```

Re-record only when a behaviour change is intended — the diff on the JSON is then the record
of exactly what moved. `pytest -m "not slow"` skips these.

The table is the L4's baseline (one of the three); recorded on an NVIDIA L4, 10k train / 10k test, λ=0.3, 500 epochs, seed 0:

| dataset | TPR % | FDR % | F1 % | kept | roc_auc |
|---|---|---|---|---|---|
| Syn1 | 97.5500 | 0.0000 | 97.8167 | 0.1774 | 0.6774 |
| Syn2 | 99.9900 | 0.0000 | 99.9943 | 0.3636 | 0.8866 |
| Syn3 | 98.6350 | 0.0000 | 99.2200 | 0.3587 | 0.9016 |
| Syn4 | 98.2373 | 2.7598 | 97.5575 | 0.3701 | 0.7952 |
| Syn5 | 97.7313 | 2.8828 | 97.2165 | 0.3671 | 0.8034 |
| Syn6 | 89.3360 | 3.3386 | 92.3645 | 0.4256 | 0.8771 |

Syn1–Syn3 use a single mechanism, so every row depends on the same features. Syn4–Syn6 switch
between two mechanisms on the sign of feature 10, so *which* features matter changes per row —
that is what the instance-wise mask has to recover, and the FDR there is the cost of also
having to identify the switch feature itself.

## Differences from the paper code

Ported from `causal_flow/event_causality/AISTATS_2026/`, where the model lived behind
`utils/tools.py::run_feature_selection_model`. The paper repo stays frozen; this one is the
base for new work. The toy example reproduces the frozen notebook's Syn4 numbers closely
(TPR 98.2% vs 98.6%, FDR 2.8% vs 2.9%, F1 97.6% vs 97.6%, features kept 0.370 vs 0.374).
Exact equality is not expected — the RNG restructuring changes the draw sequence.

### Removed

Batch-norm, mini-batching, the validation split and `losses_on_val`, class weighting,
knockoff perturbations, the ensemble / column-subsampling path, the LIME `predict_proba`
adapter, `train_baseline`, the `multilabel` task, and the commented-out dead code. Synthetic
data generation stayed behind too; the toy example carries a small inline generator.

### Fixed

**The λ schedule never reached λ.** The penalty was annealed as `lmbda * (epoch/n_epochs)**2`,
which peaks at `((n-1)/n)**2 · λ` on the last epoch and is exactly 0 on the first. The
schedule now reaches the λ you asked for, and the ramp is configurable.

**`conditional_rf` discarded its own conditioning at predict time.** In training,
`perturbed_x[i, j]` was drawn from `P(X_j | X_-j)` conditioned on train row `i` — the correct
conditional null. At predict, the sampler could only emit `n_train` rows (it hard-required
`len(sampler.y) == n_samples`), so those rows were resampled down to `n_test`. The value
served to test row `i` was therefore conditioned on a *random training row*, not on row `i` —
the conditional structure was thrown away exactly where it was being evaluated, and
explaining a single instance raised `ValueError`. Conditioning now follows the rows being
explained, in training and prediction alike; the values returned are still training values.

**Train and predict took different perturbation paths.** Training drew each cell i.i.d. with
replacement; prediction permuted each column and then resampled whole rows. Both honoured the
train-bank contract and gave each row the same distribution, so this was not a bug — but it
was two code paths for one concept, and the predict path duplicated rows wholesale. Now one
path serves both.

**Prediction was not reproducible across calls.** The seeker's output depends on which null
values get drawn, so `predict` and `predict_proba` could disagree. The draw now comes from a
fixed inference stream, separate from the one training consumes. (That stream is `seed + 1`,
which is also the *training* stream of a model with seed `seed + 1`: a seed's validation draw is the
first rows of the next seed's epoch-0 training draw on the same bank. Each model's own training and
validation draws stay distinct, so no number is affected, but seeds `s` and `s + 1` are not fully
independent streams. Deriving the inference stream from `SeedSequence([seed, 1])` would fix that and
move every validation R^2 at noise level, so it was left alone; code review 2026-11, A-03.)

**Perturbation reseeded the global RNG mid-training.** `shuffle_tensor_cols` called
`torch.manual_seed(seed + epoch)` every epoch, resetting torch's global generator inside the
training loop, and the resulting seed streams collided (training epoch 1 shared a stream with
prediction; `conditional_rf`'s per-column offset `seed + epoch + j` self-collided). Each
perturber now owns a private RNG and touches no global state. The collision within one run is gone;
see the note on the inference stream above for the one across seeds.

**Tensors were built on mismatched devices.** `pred_nn` built its tensors on CPU with no
`.to(DEVICE)` while training ran on GPU, mixing two RNG streams in one run. Everything now
stays on one device.

**Standardisation parameters were thrown away.** `tools.py` fit a `StandardScaler`, used it,
and dropped it on the floor — leaving pickled results permanently in standardised space with
no way back to raw units. `x_mean_` / `x_scale_` and `y_mean_` / `y_scale_` now live on the
model, and `predict` returns regression values in original units.

**Logging silently skipped checkpoints.** `epoch % (n_epochs/5)` is a float modulo and only
matched when `n_epochs` divided evenly by 5. Replaced with an integer `log_every`.

**`lr` was hardcoded** at 0.001 inside the training function; it and `weight_decay` are now
constructor arguments.

### Changed

`y` may be a label vector or one-hot — the frozen code required the caller to `argmax` first.
Class labels need not be contiguous; `classes_` maps them back. `explain()` draws no
perturbation at all (the mask depends only on `x`), so it is deterministic. Conditional-RF
sampling is vectorised rather than looping over rows in Python, and caches the training
leaves so the cost is paid once instead of every epoch.
