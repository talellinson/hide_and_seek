"""Faithful replica of HideAndSeek.fit with per-epoch instrumentation.

Mirrors the library loop exactly (verified by reproducing final TPR), but records the
quantities that might reveal collapse WITHOUT ground truth: mask size, mask variability
across instances, gradient norms, and sigmoid saturation.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_common import make_data

import numpy as np, torch
from hide_and_seek.losses import lambda_schedule, total_loss
from hide_and_seek.metrics import mask_metrics, classification_metrics
from hide_and_seek.nets import HideAndSeekNet
from hide_and_seek.perturbations import make_perturber

LMBDA, EPOCHS, SEEDLESS = 0.3, 500, None


def grad_norm(module):
    t = 0.0
    for p in module.parameters():
        if p.grad is not None:
            t += float(p.grad.detach().norm()) ** 2
    return t ** 0.5


def run(dataset, seed, device="cuda", lmbda=LMBDA, n_epochs=EPOCHS, generator="frozen"):
    if generator == "frozen":
        xtr, ytr, xte, yte, g = make_data(dataset, seed)
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
        import synthetic
        xtr, ytr, _ = synthetic.generate(dataset, n=10_000, seed=seed)
        xte, yte, g = synthetic.generate(dataset, n=10_000, seed=seed + 1)

    X = np.asarray(xtr, dtype=np.float64)
    y = np.asarray(ytr).argmax(axis=1).astype(np.int64)
    num_classes = int(ytr.shape[1])

    mean, scale = X.mean(0), X.std(0)
    scale[scale < 1e-8] = 1.0
    Xs = (X - mean) / scale

    torch.manual_seed(seed)
    net = HideAndSeekNet(input_dim=X.shape[1], output_dim=num_classes,
                         hide_hidden_dim=32, seek_hidden_dim=32,
                         hide_num_hidden_layers=2, seek_num_hidden_layers=2,
                         mask_temperature=1.0).to(device)
    x_t = torch.as_tensor(Xs, dtype=torch.float32).to(device)
    y_t = torch.as_tensor(y, dtype=torch.long).to(device)
    perturber = make_perturber("draw_marginal", seed=seed).fit(x_t)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    hist = {k: [] for k in ("epoch","lmbda","loss","task_loss","mask_mean","mask_std_across_rows",
                            "mask_std_across_feats","g_hide","g_seek","frac_lt01","frac_gt99",
                            "mean_abs_logit")}
    for epoch in range(n_epochs):
        net.train(); opt.zero_grad(set_to_none=True)
        xp = perturber.sample(x_t)
        out, mask = net(x_t, xp)
        lam = lambda_schedule(epoch, n_epochs, lmbda, 1.0, 2.0)
        loss, task, mmean = total_loss(out, y_t, mask, "classification", lam)
        loss.backward()
        with torch.no_grad():
            logit = net.hide.net(x_t)
            hist["epoch"].append(epoch); hist["lmbda"].append(lam)
            hist["loss"].append(float(loss)); hist["task_loss"].append(float(task))
            hist["mask_mean"].append(float(mmean))
            hist["mask_std_across_rows"].append(float(mask.std(dim=0).mean()))
            hist["mask_std_across_feats"].append(float(mask.mean(dim=0).std()))
            hist["g_hide"].append(grad_norm(net.hide)); hist["g_seek"].append(grad_norm(net.seek))
            hist["frac_lt01"].append(float((mask < 0.01).float().mean()))
            hist["frac_gt99"].append(float((mask > 0.99).float().mean()))
            hist["mean_abs_logit"].append(float(logit.abs().mean()))
        opt.step()

    net.eval()
    with torch.no_grad():
        xte_s = (np.asarray(xte, dtype=np.float64) - mean) / scale
        xe = torch.as_tensor(xte_s, dtype=torch.float32).to(device)
        m_test = net.hide(xe).cpu().numpy()
        logits, _ = net(xe, perturber.sample(xe, seed=seed + 1))
        prob = torch.softmax(logits.cpu(), dim=1).numpy()
    binary = (m_test > 0.5).astype(float)
    res = mask_metrics(binary, g); res.update(classification_metrics(yte, prob))
    res["pct_selected"] = float(binary.mean())
    res["per_feature_kept"] = binary.mean(axis=0).round(4).tolist()
    return hist, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Syn4"); ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--generator", default="frozen"); ap.add_argument("--lmbda", type=float, default=LMBDA)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    payload = {}
    for s in a.seeds:
        hist, res = run(a.dataset, s, lmbda=a.lmbda, generator=a.generator)
        payload[str(s)] = {"history": hist, "result": res}
        print(f"{a.dataset} seed={s:<3} lmbda={a.lmbda}  TPR {res['tpr_mean']:7.3f}  "
              f"kept {res['pct_selected']:.4f}  roc_auc {res['roc_auc']:.4f}", flush=True)
    json.dump(payload, open(a.out, "w"))
