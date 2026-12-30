import sys, numpy as np, torch
sys.path.insert(0, ".")
from fseg.model import load_model
torch.set_num_threads(4)
def f1(p, y, t):
    b = p > t; tp = (b & (y > .5)).sum(); return 2*tp/max(b.sum()+(y > .5).sum(), 1)
for m in sys.argv[1:]:
    net = load_model(m); P=[]; Y=[]; S=[]
    for k in range(6):
        ld = lambda d: np.fromfile(f"tp/fs/data/validation/{d}/{k}.dat", np.float32).reshape(128,128,128).T
        x = ld("seis"); x = (x - x.mean())/x.std()
        with torch.no_grad(): p = torch.sigmoid(net(torch.from_numpy(x.copy())[None,None]))[0,0].numpy()
        P.append(p); Y.append(ld("fault")); S.append(ld("predict"))
    P=np.array(P); Y=np.array(Y); S=np.array(S)
    print(m, "max|diff vs shipped predict| %.4f" % np.abs(P-S).max(),
          " F1:", " ".join("@%.1f %.3f" % (t, f1(P,Y,t)) for t in (.3,.5,.7,.8,.9)), flush=True)
