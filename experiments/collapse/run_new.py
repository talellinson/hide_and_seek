"""Run the NEW model (and ablations) over datasets x seeds on shared data. Venv only.

Variants isolate the two training-time changes made during the port:
  new        - as shipped
  oldlambda  - frozen lambda ramp: lmbda*(epoch/n_epochs)**exp  (never reaches lmbda)
  oldperturb - frozen training draw: torch.manual_seed(seed+epoch), per-column randint
  both       - both of the above; should reproduce the frozen model
"""
import argparse, json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_common import DATASETS, make_data, save

import torch
import hide_and_seek.model as hsm
from hide_and_seek import HideAndSeek
from hide_and_seek.perturbations import Perturber
assert "projects/hide_and_seek/src" in hsm.__file__, f"wrong package: {hsm.__file__}"

_ORIGINAL_LAMBDA = hsm.lambda_schedule


def frozen_lambda(epoch, n_epochs, lmbda, warmup_frac=1.0, exponent=2.0):
    """The frozen schedule: 0 at epoch 0, and never quite reaching lmbda."""
    return float(lmbda) * (epoch / n_epochs) ** exponent


class FrozenMarginalPerturber(Perturber):
    """Replicates shuffle_tensor_cols(replace=True, random_state=seed+epoch) exactly."""

    def __init__(self, seed=None):
        super().__init__(seed=seed)
        self._epoch = 0

    def _sample(self, X):
        ref = self.reference_
        n, p = ref.shape
        if X is not ref:                      # predict-time; irrelevant to the mask
            idx = torch.randint(0, n, (X.shape[0], p), device=ref.device)
            return torch.gather(ref, 0, idx).to(device=X.device, dtype=X.dtype)
        torch.manual_seed(self.seed + self._epoch)   # frozen reseeds the global RNG
        self._epoch += 1
        out = ref.clone()
        for col in range(p):
            idx = torch.randint(0, n, (n,)).to(ref.device)
            out[:, col] = ref[idx, col]
        return out


def make_data_new_generator(dataset, seed, n=10_000):
    """The new repo's own generator (tests/synthetic.py), same train/test seed convention."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
    import synthetic
    xtr, ytr, _ = synthetic.generate(dataset, n=n, seed=seed)
    xte, yte, g = synthetic.generate(dataset, n=n, seed=seed + 1)
    return xtr, ytr, xte, yte, g


def run_one(dataset, seed, variant, device, generator="frozen"):
    gen = make_data if generator == "frozen" else make_data_new_generator
    xtr, ytr, xte, yte, g = gen(dataset, seed)
    hsm.lambda_schedule = frozen_lambda if variant in ("oldlambda", "both") else _ORIGINAL_LAMBDA
    perturbation = (FrozenMarginalPerturber(seed=seed)
                    if variant in ("oldperturb", "both") else "draw_marginal")
    try:
        model = HideAndSeek(
            task="classification", lmbda=0.3, n_epochs=500,
            hide_hidden_dim=32, seek_hidden_dim=32,
            hide_num_hidden_layers=2, seek_num_hidden_layers=2,
            perturbation=perturbation, lmbda_exponent=2.0, lmbda_warmup=1.0,
            scale_x=True, seed=seed, device=device, verbose=False,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(xtr, ytr)
            warned = any("Mask collapse" in str(c.message) for c in caught)
        scores = model.evaluate(xte, yte, g=g)
    finally:
        hsm.lambda_schedule = _ORIGINAL_LAMBDA

    out = {k: float(scores[k]) for k in
           ("tpr_mean", "fdr_mean", "f1", "pct_selected", "accuracy", "roc_auc")}
    report = model.collapse_report()
    out.update(collapsed=report["collapsed"], growth_ratio=report["growth_ratio"],
               expansion=report["expansion"], free_epochs=report["free_epochs"],
               warned=warned)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="new",
                    choices=["new", "oldlambda", "oldperturb", "both"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--generator", default="frozen", choices=["frozen", "new"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(f"new model [{a.variant}] | data={a.generator} | device={a.device} | "
          f"{len(a.datasets)} datasets x {a.seeds} seeds", flush=True)
    out, t0 = {}, time.time()
    for ds in a.datasets:
        out[ds] = {}
        for s in range(a.seeds):
            r = run_one(ds, s, a.variant, a.device, a.generator)
            out[ds][str(s)] = r
            flag = "FLAG" if r["collapsed"] else ""
            print(f"  {ds} seed={s:<3} TPR {r['tpr_mean']:7.4f}  FDR {r['fdr_mean']:6.4f}"
                  f"  growth {r['growth_ratio']:.3f}  {flag:<4} ({time.time()-t0:6.1f}s)",
                  flush=True)
        save(a.out, out)
    save(a.out, out)
    print(f"done in {time.time()-t0:.1f}s -> {a.out}", flush=True)
