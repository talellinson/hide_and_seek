"""Sweep HideAndSeek over Syn1-Syn6 x seeds x lambda, one JSON per run.

The regression target is the log-odds (``out="Logit"``), the quantity with
``prob_0 = sigmoid(logit)``. Predicting the odds ``exp(logit)`` instead is not viable: it
carries a std up to 3.4e12 and a skew near 100, so the MSE would be decided by a handful of
rows. ``y`` is standardised (``scale_y=True``) because the target's spread varies ~3x across
the six datasets, and without that one lambda would mean something different on each --
which is exactly what averaging across datasets to tune lambda assumes it does not.

Results land one file per run so a killed sweep keeps what it had and ``--skip-existing``
resumes it. Read them with ``results_io.load_results``.

    python experiments/synthetic/run_regression.py --dry-run
    python experiments/synthetic/run_regression.py --datasets Syn1 Syn4 --lmbdas 0.0 0.3
    python experiments/synthetic/run_regression.py --n-jobs 8
"""

import os

# Each worker gets one BLAS thread; 8 processes fighting over 32 cores is slower than this.
# Set before torch is imported, and only if the caller has not chosen already.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "data_generation_hs", _HERE / "data_generation_hs.py"
)
data_generation_hs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data_generation_hs)

DEFAULT_LMBDAS = [round(v, 2) for v in np.arange(0.0, 1.001, 0.05)]
DEFAULT_OUT_DIR = Path.home() / "Data" / "structure_learning" / "regression"

# What each task predicts, and which metric the lambda choice is judged on. R^2 for
# regression: within one dataset it ranks lambda identically to RMSE (it is 1 - MSE/Var and
# the variance is fixed), but it is scale-free, so pooling it over datasets whose targets
# have very different spreads does not quietly weight the widest ones highest.
TASK_TARGET = {"regression": "Logit", "classification": "Y"}
TASK_METRIC = {"regression": "r2", "classification": "roc_auc"}


def result_path(out_dir, task, dataset, seed, lmbda):
    return Path(out_dir) / f"{task}_{dataset}_seed{seed}_lmbda{lmbda:.2f}.json"


def run_one(dataset, seed, lmbda, device, config):
    """Fit and score one (dataset, seed, lambda). Returns the record to be written."""
    import torch

    from hide_and_seek import HideAndSeek

    torch.set_num_threads(1)
    target = TASK_TARGET[config["task"]]
    started = time.time()

    # The repo's (seed, seed + 1) train/test convention.
    x_train, y_train, _ = data_generation_hs.generate_data(
        n=config["train_n"], data_type=dataset, seed=seed, out=target,
        num_features=config["num_features"],
    )
    x_test, y_test, g_test = data_generation_hs.generate_data(
        n=config["test_n"], data_type=dataset, seed=seed + 1, out=target,
        num_features=config["num_features"],
    )

    model = HideAndSeek(
        task=config["task"],
        lmbda=lmbda,
        n_epochs=config["n_epochs"],
        perturbation=config["perturbation"],
        scale_y=config["scale_y"],
        collapse_check=config["collapse_check"],
        seed=seed,
        device=device,
        verbose=False,
    )
    model.fit(x_train, y_train)

    # A collapse warning is a result, not a message: 126 workers writing to stderr is noise.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scores = model.evaluate(x_test, y_test, g=g_test)
    warned = [str(w.message).splitlines()[0] for w in caught]

    switch = data_generation_hs.SWITCH_FEATURE
    below = x_test[:, switch] < 0

    record = {
        "dataset": dataset,
        "seed": seed,
        "lmbda": lmbda,
        "task": config["task"],
        "target": target,
        "scale_y": config["scale_y"],
        "perturbation": config["perturbation"],
        "n_epochs": config["n_epochs"],
        "num_features": config["num_features"],
        "train_n": config["train_n"],
        "test_n": config["test_n"],
        "device": device,
        "seconds": round(time.time() - started, 3),
        "warnings": warned,
        # RMSE and MAE are in target units, and the target's spread differs ~3x across the
        # six datasets -- so averaging them over datasets needs this to normalise by.
        "y_test_std": float(np.asarray(y_test, dtype=float).std()) if target == "Logit" else None,
        # mask trajectory, for telling a shrunk mask from a collapsed one
        "mask_mean_initial": model.history_["mask_mean"][0],
        "mask_mean_final": model.history_["mask_mean"][-1],
        "shrinkage": model.mask_shrinkage_,
        "task_loss_final": model.history_["task_loss"][-1],
        "feature_importances": [float(v) for v in model.feature_importances_],
        # instance-wise check: the two halves of the switch should disagree
        "sel_rate_below": [float(v) for v in model.binary_mask_[below].mean(axis=0)],
        "sel_rate_above": [float(v) for v in model.binary_mask_[~below].mean(axis=0)],
    }
    record.update({name: float(value) for name, value in scores.items() if name != "collapsed"})
    record["collapsed"] = scores.get("collapsed")
    return record


def _worker(dataset, seed, lmbda, device, config, out_dir):
    """Run one job, write its file, and never raise -- a bad job must not kill the sweep."""
    try:
        record = run_one(dataset, seed, lmbda, device, config)
    except Exception as exc:  # noqa: BLE001 - the traceback is the deliverable here
        return {
            "ok": False,
            "dataset": dataset, "seed": seed, "lmbda": lmbda,
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        }
    path = result_path(out_dir, config["task"], dataset, seed, lmbda)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return {"ok": True, "record": record}


def summarise(records, task):
    """Mean over datasets at each lambda -- the table lambda gets chosen from."""
    metric = TASK_METRIC[task]
    by_lmbda = {}
    for record in records:
        by_lmbda.setdefault(record["lmbda"], []).append(record)

    header = (
        f"{'lmbda':>7}{'TPR %':>9}{'FDR %':>9}{'F1 %':>9}"
        f"{metric:>9}{'kept':>8}{'gap':>8}{'n':>4}{'clpsd':>7}"
    )
    lines = ["", header, "-" * len(header)]
    for lmbda in sorted(by_lmbda):
        rows = by_lmbda[lmbda]

        def mean(name, rows=rows):
            return float(np.mean([r[name] for r in rows]))

        gaps = [r["baseline_gap"] for r in rows if r.get("baseline_gap") is not None]
        collapsed = sum(1 for r in rows if r.get("collapsed"))
        lines.append(
            f"{lmbda:>7.2f}{mean('tpr_mean'):>9.1f}{mean('fdr_mean'):>9.1f}{mean('f1'):>9.1f}"
            f"{mean(metric):>9.4f}{mean('pct_selected'):>8.3f}"
            f"{(np.mean(gaps) if gaps else float('nan')):>8.3f}"
            f"{len(rows):>4}{collapsed:>7}"
        )
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(data_generation_hs.DATASETS),
                        choices=data_generation_hs.DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--lmbdas", nargs="+", type=float, default=DEFAULT_LMBDAS)
    parser.add_argument("--task", default="regression", choices=sorted(TASK_TARGET))
    parser.add_argument("--n-epochs", type=int, default=500)
    parser.add_argument("--perturbation", default="draw_marginal",
                        choices=["draw_marginal", "conditional_rf"])
    parser.add_argument("--scale-y", dest="scale_y", action="store_true", default=True)
    parser.add_argument("--no-scale-y", dest="scale_y", action="store_false")
    parser.add_argument("--collapse-check", dest="collapse_check", action="store_true", default=True,
                        help="also fit an unmasked baseline, for the R^2 headroom (~2x runtime)")
    parser.add_argument("--no-collapse-check", dest="collapse_check", action="store_false")
    parser.add_argument("--train-n", type=int, default=10_000)
    parser.add_argument("--test-n", type=int, default=10_000)
    parser.add_argument("--num-features", type=int, default=data_generation_hs.NUM_FEATURES)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"],
                        help="round-robin over these, assigned by sorted job order")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-existing", action="store_true",
                        help="leave runs that already have a result file alone")
    parser.add_argument("--dry-run", action="store_true", help="list the jobs and stop")
    return parser.parse_args()


def main():
    args = parse_args()
    config = {
        "task": args.task, "n_epochs": args.n_epochs, "perturbation": args.perturbation,
        "scale_y": args.scale_y, "collapse_check": args.collapse_check,
        "train_n": args.train_n, "test_n": args.test_n, "num_features": args.num_features,
    }
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sorted, so the device a job lands on is the same on a rerun.
    jobs = sorted(
        (dataset, seed, lmbda)
        for dataset in args.datasets
        for seed in args.seeds
        for lmbda in args.lmbdas
    )
    skipped = 0
    if args.skip_existing:
        total = len(jobs)
        jobs = [j for j in jobs if not result_path(out_dir, args.task, *j).exists()]
        skipped = total - len(jobs)

    print(f"task        {args.task} (target {TASK_TARGET[args.task]}, scale_y={args.scale_y})")
    print(f"datasets    {' '.join(args.datasets)}")
    print(f"seeds       {' '.join(str(s) for s in args.seeds)}")
    print(f"lmbdas      {' '.join(f'{v:g}' for v in args.lmbdas)}")
    print(f"jobs        {len(jobs)}" + (f" ({skipped} already done, skipped)" if skipped else ""))
    print(f"devices     {' '.join(args.devices)}  x{args.n_jobs} workers")
    print(f"out-dir     {out_dir}")

    if args.dry_run:
        print("\n--dry-run: nothing was run.")
        return
    if not jobs:
        print("\nNothing to do.")
        return

    started = time.time()
    outcomes = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(
        delayed(_worker)(dataset, seed, lmbda, args.devices[i % len(args.devices)], config, out_dir)
        for i, (dataset, seed, lmbda) in enumerate(jobs)
    )

    records = [o["record"] for o in outcomes if o["ok"]]
    failures = [o for o in outcomes if not o["ok"]]
    elapsed = time.time() - started
    print(f"\n{len(records)}/{len(jobs)} runs succeeded in {elapsed:.1f}s "
          f"({elapsed / max(len(jobs), 1):.1f}s per job wall-clock)")

    if failures:
        log = out_dir / f"failed_jobs_{datetime.now():%Y-%m-%d_%H-%M-%S}.log"
        log.write_text("\n\n".join(
            f"{f['dataset']} seed={f['seed']} lmbda={f['lmbda']}\n{f['error']}" for f in failures
        ))
        print(f"{len(failures)} failed; see {log}")

    if records:
        print(summarise(records, args.task))
        print("\n'gap' is the unmasked baseline's score minus this model's: how much "
              "predictive power the mask cost.")


if __name__ == "__main__":
    main()
