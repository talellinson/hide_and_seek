"""Unmasked reference: train SeekNet on raw X. Gives a per-(dataset,seed) ceiling for
how well the target is predictable, so the masked model's shortfall is interpretable
without any ground truth."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_common import make_data
import numpy as np, torch, torch.nn.functional as F
from hide_and_seek.nets import SeekNet
from hide_and_seek.metrics import classification_metrics

def run(dataset, seed, device="cuda", n_epochs=500):
    xtr, ytr, xte, yte, _ = make_data(dataset, seed)
    X = np.asarray(xtr, float); y = np.asarray(ytr).argmax(1).astype(np.int64)
    mean, scale = X.mean(0), X.std(0); scale[scale < 1e-8] = 1.0
    torch.manual_seed(seed)
    net = SeekNet(X.shape[1], 32, int(ytr.shape[1]), 2).to(device)
    xt = torch.as_tensor((X-mean)/scale, dtype=torch.float32).to(device)
    yt = torch.as_tensor(y).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(n_epochs):
        net.train(); opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(xt), yt).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        xe = torch.as_tensor((np.asarray(xte,float)-mean)/scale, dtype=torch.float32).to(device)
        prob = torch.softmax(net(xe).cpu(), 1).numpy()
    return classification_metrics(yte, prob)

if __name__ == "__main__":
    out = {}
    for ds in ["Syn4"]:
        out[ds] = {}
        for s in range(20):
            r = run(ds, s)
            out[ds][str(s)] = r
            print(f"{ds} seed={s:<3} baseline roc_auc {r['roc_auc']:.4f}  acc {r['accuracy']:.4f}", flush=True)
    json.dump(out, open(f"{os.path.dirname(os.path.abspath(__file__))}/baselines.json","w"))
