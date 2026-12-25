"""All experiment families. usage: python3 experiments.py <task|all> ; finished runs are skipped."""
import os, sys, json, time
from multiprocessing import Pool
from capsim import Cfg, run
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"); os.makedirs(OUT, exist_ok=True)
SEL = dict(random=dict(sel="random"), refine=dict(sel="refine"), powd=dict(sel="powd", score="loss"), oort=dict(sel="oort"), greedy=dict(sel="greedy"), lbs=dict(sel="dac"))
S10, S5 = range(100, 110), range(100, 105); NONE = dict(attack="none"); A = lambda a, lie=True, rho=.1: dict(attack=a, rho=rho, lie=lie)
def jobs(task):
    J = {}
    def add(fam, name, seeds, **kw):
        for s in seeds: J[f"{fam}__{task}__{name}__s{s}"] = (dict(task=task, **kw), s)
    for n, sk in SEL.items():
        for ag, sd in (("tmean", S10), ("nnm", S5), ("fltrust", S5)):
            add("main", f"{n}-{ag}-none", sd, agg=ag, **sk, **NONE)
            for at in ("ipm", "minmax", "alie", "labelflip") if ag == "tmean" else ("ipm", "minmax"):
                add("main", f"{n}-{ag}-{at}-lie", sd, agg=ag, **sk, **A(at))
                if ag == "tmean": add("main", f"{n}-{ag}-{at}-honest", sd, agg=ag, **sk, **A(at, False))
    for z in ("lustA", "lustB"):
        for n, sk in SEL.items():
            for at in ("none", "ipm", "minmax"): add("zone", f"{z}-{n}-{at}", S5, zone=z, **sk, **(NONE if at == "none" else A(at)))
    ks = (1.75, 2., 2.5, 3., 4., 6., 8.); sd = S10 if task == "drive" else S5
    for k in ks:
        for at in ("none", "ipm", "minmax"): add("lev", f"k{k}-{at}", sd, sel="fixed", kappa=k, **(NONE if at == "none" else A(at)))
    for n, sk in SEL.items():      # fine-grained learning curves (identical runs, evaluated every 2 rounds)
        for at in ("none", "ipm"): add("curve", f"{n}-{at}", S10, eval_every=2, **sk, **(NONE if at == "none" else A(at)))
    if task == "drive":   # radio-link study: bandwidth, model payload and shadowing
        for lab, kw in dict(bw25=dict(bw=25e6), bw50=dict(bw=50e6), bw200=dict(bw=200e6), pay4=dict(payload=4e6), pay16=dict(payload=16e6), pay32=dict(payload=32e6), sh4=dict(sh=4.), sh12=dict(sh=12.)).items():
            for n in ("random", "greedy", "lbs"):
                for at in ("none", "ipm"): add("net", f"{lab}-{n}-{at}", S5, **kw, **SEL[n], **(NONE if at == "none" else A(at)))
    if task != "drive": return J
    for rho in (.02, .05, .15, .2, .3):
        for n, sk in SEL.items(): add("rho", f"{n}-{rho}", S10, **sk, **A("ipm", rho=rho))
        add("rho", f"lbsm-{rho}", S10, sel="dac", rho_bar=rho, **A("ipm", rho=rho)); add("rho", f"lbsm-{rho}-none", S10, sel="dac", rho_bar=rho, **NONE)
    for n in ("random", "oort", "greedy", "lbs"): add("clust", n, S10, cluster=True, **SEL[n], **A("ipm"))
    for rb in (.15, .2): add("clust", f"lbs-rb{rb}", S10, cluster=True, sel="dac", rho_bar=rb, **A("ipm"))
    for q in (.05, .1, .25, .5):
        for n in ("powd", "oort", "greedy", "lbs"): add("claim", f"{n}-{q}", S10, claim=q, **SEL[n], **A("ipm"))
    for ag in ("mean", "median", "mkrum", "cclip", "nnm", "fltrust"):
        for n in ("greedy", "lbs"): add("agg", f"{n}-{ag}", S10, agg=ag, **SEL[n], **A("ipm"))
    for lab, kw in dict(noise3=dict(rep_noise=.3), sig3=dict(cmp_sig=.3), sig9=dict(cmp_sig=.9), K20=dict(K=20, f=8, Rmin=17), K60=dict(K=60, f=26, Rmin=53), d2=dict(delta=1e-2), d4=dict(delta=1e-4)).items():
        for n in ("random", "greedy", "lbs"):
            for at in ("none", "ipm"): add("sens", f"{lab}-{n}-{at}", S5, **kw, **SEL[n], **(NONE if at == "none" else A(at)))
    return J
def go(a):
    k, (kw, s) = a; p = f"{OUT}/{k}.json"
    if os.path.exists(p): return
    t = time.time(); d = run(Cfg(**kw), s); d.update(cfg=kw, seed=s, cpu=time.time()-t); json.dump(d, open(p+".tmp", "w")); os.replace(p+".tmp", p)
if __name__ == "__main__":
    for t in (("drive", "fmnist") if sys.argv[1] == "all" else (sys.argv[1],)):
        J = jobs(t); todo = [x for x in J.items() if not os.path.exists(f"{OUT}/{x[0]}.json")]; print(t, len(J), "todo", len(todo), flush=True); t0 = time.time()
        with Pool(2) as p:
            for i, _ in enumerate(p.imap_unordered(go, todo)):
                if i % 50 == 0: print(t, i, f"{time.time()-t0:.0f}s", flush=True)
