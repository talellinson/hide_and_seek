"""How much Syn1-Syn6 move across model seeds, to judge GPU-to-GPU differences against them.

The baseline test pins one seed on one GPU model. A different GPU changes the arithmetic slightly,
and a hard case (Syn6) can then land in a different solution -- the question is whether that is
larger than what changing the seed does anyway. This runs the baseline's exact fit
(`run_benchmark`) over a range of model seeds, data fixed at the baseline's `data_seed`:

    python tests/syn_seed_spread.py run --seeds 0-19                 # on the GPU in question
    python tests/syn_seed_spread.py compare tests/baselines/seed_spread/*.json

`run` appends to tests/baselines/seed_spread/<gpu>.json (or --out) after every fit and skips
fits already there, so an interrupted run resumes. `compare` groups runs by GPU, merging files,
and prints median, mean, SD and range per dataset and metric, plus seconds per fit.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from synthetic import DATASETS  # noqa: E402
from test_syn_baselines import BASELINE_PATH, RUN_CONFIG, run_benchmark  # noqa: E402

SPREAD_DIR = BASELINE_PATH.parent / "seed_spread"
METRICS = (("tpr_mean", "TPR %"), ("fdr_mean", "FDR %"), ("f1", "F1 %"))


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def run(args):
    device = args.device
    gpu = torch.cuda.get_device_name(torch.device(device))
    out = Path(args.out) if args.out else SPREAD_DIR / (re.sub(r"[^a-z0-9]+", "_", gpu.lower()).strip("_") + ".json")
    data = json.loads(out.read_text()) if out.exists() else {"gpu": gpu, "config": RUN_CONFIG, "runs": []}
    if data["gpu"] != gpu or data["config"] != RUN_CONFIG:
        raise SystemExit(f"{out} holds runs from {data['gpu']} / another config; use --out for a new file.")
    data["torch"], data["cuda"], data["cudnn"] = torch.__version__, torch.version.cuda, torch.backends.cudnn.version()
    done = {(r["dataset"], r["model_seed"]) for r in data["runs"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{gpu}: seeds {args.seeds} -> {out}")
    for seed in parse_seeds(args.seeds):
        for dataset in DATASETS:
            if (dataset, seed) in done:
                continue
            t0 = time.perf_counter()
            metrics = run_benchmark(dataset, device, {**RUN_CONFIG, "model_seed": seed})
            seconds = time.perf_counter() - t0
            data["runs"].append({"dataset": dataset, "model_seed": seed, "seconds": round(seconds, 3), **metrics})
            out.write_text(json.dumps(data, indent=1) + "\n")
            print(f"  seed {seed:3d} {dataset}: TPR {metrics['tpr_mean']:8.4f}  FDR {metrics['fdr_mean']:7.4f}  ({seconds:.1f} s)", flush=True)


def compare(args):
    by_gpu = {}
    for path in args.files:
        data = json.loads(Path(path).read_text())
        by_gpu.setdefault(data["gpu"], []).extend(data["runs"])
    gpus = sorted(by_gpu)
    short = {g: g.replace("NVIDIA ", "").replace(" Server Edition", "") for g in gpus}
    for key, label in METRICS:
        print(f"\n{label}: median / mean / SD [min, max] over model seeds (n = seeds)")
        print(f"{'':6s}" + "".join(f"{short[g]:>44s}" for g in gpus))
        for dataset in DATASETS:
            cells = []
            for g in gpus:
                v = np.array([r[key] for r in by_gpu[g] if r["dataset"] == dataset])
                cells.append(f"{np.median(v):7.2f} / {v.mean():6.2f} / {v.std(ddof=1) if len(v) > 1 else 0:5.2f} "
                             f"[{v.min():6.2f},{v.max():6.2f}] n={len(v):<3d}" if len(v) else "-")
            print(f"{dataset:6s}" + "".join(f"{c:>44s}" for c in cells))
    print("\nseconds per fit (median, one fit at a time): " +
          ", ".join(f"{short[g]} {np.median([r['seconds'] for r in by_gpu[g]]):.1f}" for g in gpus))
    if len(gpus) > 1:
        print("\nGPU vs GPU, per dataset: difference in mean, in units of the larger seed SD")
        for dataset in DATASETS:
            parts = []
            for key, label in METRICS:
                vals = {g: np.array([r[key] for r in by_gpu[g] if r["dataset"] == dataset]) for g in gpus}
                means = {g: v.mean() for g, v in vals.items()}
                sd = max(v.std(ddof=1) for v in vals.values())
                spread = max(means.values()) - min(means.values())
                parts.append(f"{label} {spread:.2f} ({spread / sd if sd > 0 else float('nan'):.2f} SD)")
            print(f"  {dataset}: " + "; ".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--seeds", default="0-19")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=run)
    p = sub.add_parser("compare")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=compare)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
