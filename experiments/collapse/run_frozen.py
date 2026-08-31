"""Run the FROZEN model over datasets x seeds on shared data. Conda env only."""
import argparse, contextlib, io, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_common import DATASETS, FROZEN_ROOT, make_data, save

sys.path.insert(0, str(FROZEN_ROOT))
import repo_paths  # noqa: F401
from tools import run_feature_selection_model

import hide_and_seek.model as _m
assert "AISTATS_2026" in _m.__file__, f"wrong hide_and_seek: {_m.__file__}"


def run_one(dataset, seed):
    xtr, ytr, xte, yte, g = make_data(dataset, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_feature_selection_model(
            full_data_dict={"x_train": xtr, "y_train": ytr, "x_test": xte,
                            "y_test": yte, "g_test": g},
            data_type=dataset, model_type="hide_and_seek",
            lmbda=0.3, epochs=500, task="classification",
            hide_hidden_dim=32, seek_hidden_dim=32,
            hide_num_hidden_layers=2, seek_num_hidden_layers=2,
            lmbda_exponent=2, perturbation_method="draw_marginal",
            seed=seed, scale_data=True, folder_for_pickle=None,
            num_important_features=None, save_experiment_data=True,
        )
    return {"tpr_mean": float(res["TPR_mean"]), "fdr_mean": float(res["FDR_mean"]),
            "f1": float(res["f1"]), "pct_selected": float(res["pct_sig"]),
            "accuracy": float(res["accuracy"]), "roc_auc": float(res["roc_auc"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(f"frozen model | device={_m.DEVICE} | {len(a.datasets)} datasets x {a.seeds} seeds",
          flush=True)
    out, t0 = {}, time.time()
    for ds in a.datasets:
        out[ds] = {}
        for s in range(a.seeds):
            r = run_one(ds, s)
            out[ds][str(s)] = r
            print(f"  {ds} seed={s:<3} TPR {r['tpr_mean']:7.4f}  FDR {r['fdr_mean']:6.4f}"
                  f"  ({time.time()-t0:6.1f}s)", flush=True)
        save(a.out, out)
    save(a.out, out)
    print(f"done in {time.time()-t0:.1f}s -> {a.out}", flush=True)
