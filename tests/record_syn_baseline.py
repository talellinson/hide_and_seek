"""Record (or re-record) the Syn1-Syn6 baseline that test_syn_baselines.py compares against.

    python tests/record_syn_baseline.py                  # default CUDA device
    python tests/record_syn_baseline.py --device cuda:1  # a specific GPU
    python tests/record_syn_baseline.py --dry-run        # print the table, write nothing

Baselines are keyed by device, and recording one leaves any others untouched. Re-record only
when a behaviour change is intentional -- the diff on the JSON is then the record of exactly
what moved.
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402

from synthetic import DATASETS  # noqa: E402
from test_syn_baselines import (  # noqa: E402
    BASELINE_PATH,
    RUN_CONFIG,
    format_table,
    run_benchmark,
)


def default_device():
    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA device available. Baselines are recorded on the GPU the tests run on; "
            "a CPU recording would never be compared against."
        )
    return "cuda"


def environment(device):
    info = {
        "recorded": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if device.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="cuda, cuda:1, ...")
    parser.add_argument("--dry-run", action="store_true", help="print without writing")
    args = parser.parse_args()

    device = args.device or default_device()
    print(f"Recording Syn1-Syn6 baseline on {device}")
    print(f"config: {RUN_CONFIG}\n")

    results = {}
    for dataset in DATASETS:
        print(f"  {dataset} ...", end="", flush=True)
        results[dataset] = run_benchmark(dataset, device)
        row = results[dataset]
        print(f" TPR {row['tpr_mean']:.4f}%  FDR {row['fdr_mean']:.4f}%")

    print()
    print(format_table(results))

    if args.dry_run:
        print("\n(dry run -- nothing written)")
        return

    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text())
        if baseline.get("config") != RUN_CONFIG:
            print("\nRUN_CONFIG changed; discarding baselines for all other devices too.")
            baseline = {"config": RUN_CONFIG, "devices": {}}
    else:
        baseline = {"config": RUN_CONFIG, "devices": {}}

    existing = baseline["devices"].get(device, {}).get("results")
    if existing:
        moved = [
            name
            for name in DATASETS
            if any(
                abs(results[name][metric] - existing.get(name, {}).get(metric, float("nan")))
                > 1e-8
                for metric in results[name]
            )
        ]
        print(f"\nOverwriting existing {device} baseline. Datasets that moved: {moved or 'none'}")

    baseline["devices"][device] = {
        "environment": environment(device),
        "results": results,
    }
    baseline["devices"] = dict(sorted(baseline["devices"].items()))

    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote {BASELINE_PATH}")


if __name__ == "__main__":
    main()
