"""Unmasked SeekNet reference for every dataset/seed/generator, to test baseline_gap."""
import json, os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_common import make_data, DATASETS
import numpy as np, torch, torch.nn.functional as F
from hide_and_seek.nets import SeekNet
from hide_and_seek.metrics import classification_metrics

def data(ds, seed, generator):
    if generator == "frozen": return make_data(ds, seed)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
    import synthetic
    xtr,ytr,_ = synthetic.generate(ds, n=10_000, seed=seed)
    xte,yte,g = synthetic.generate(ds, n=10_000, seed=seed+1)
    return xtr,ytr,xte,yte,g

def run(ds, seed, generator, device="cuda", n_epochs=500):
    xtr,ytr,xte,yte,_ = data(ds, seed, generator)
    X=np.asarray(xtr,float); y=np.asarray(ytr).argmax(1).astype(np.int64)
    mean,scale=X.mean(0),X.std(0); scale[scale<1e-8]=1.0
    torch.manual_seed(seed)
    net=SeekNet(X.shape[1],32,int(ytr.shape[1]),2).to(device)
    xt=torch.as_tensor((X-mean)/scale,dtype=torch.float32).to(device)
    yt=torch.as_tensor(y).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    for _ in range(n_epochs):
        net.train(); opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(xt),yt).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        xe=torch.as_tensor((np.asarray(xte,float)-mean)/scale,dtype=torch.float32).to(device)
        prob=torch.softmax(net(xe).cpu(),1).numpy()
    return classification_metrics(yte, prob)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--generator",required=True)
    ap.add_argument("--out",required=True); a=ap.parse_args()
    out={}
    for ds in DATASETS:
        out[ds]={}
        for s in range(20):
            out[ds][str(s)]=run(ds,s,a.generator)
        print(f"  {ds} done", flush=True)
        json.dump(out, open(a.out,"w"))
    json.dump(out, open(a.out,"w"))
