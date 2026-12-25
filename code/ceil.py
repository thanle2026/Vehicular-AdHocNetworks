from capsim import *; import json
out={}
for zone in ("bologna","lustA","lustB"):
    X,y,Xt,yt,nc,sh=drive(zone,100); g=torch.Generator().manual_seed(0); n=Net(X.shape[1],32,6); w=n.init(g); tr=sh[sh[:,0]>=0].reshape(-1)
    for i in range(12000):
        q=tr[torch.randint(0,len(tr),(1,256),generator=g)]; w-=.3*(.3 if i>8000 else 1)*n.grad(w[None],X[q],y[q])[0]
    out["drive_"+zone]=n.evaluate(w,Xt,yt); print(zone,out["drive_"+zone],(torch.bincount(yt)/len(yt)).tolist())
X,y,Xt,yt,nc=fmnist(); sh=fmnist_shards(.3,500,100,7).reshape(-1); g=torch.Generator().manual_seed(0); n=Net(784,32,10); w=n.init(g)
for i in range(6000): q=sh[torch.randint(0,len(sh),(1,128),generator=g)]; w-=.1*(.3 if i>4000 else 1)*n.grad(w[None],X[q],y[q])[0]
out["fmnist"]=n.evaluate(w,Xt,yt); print(out["fmnist"]); json.dump(out,open("../results_ref.json","w"))
