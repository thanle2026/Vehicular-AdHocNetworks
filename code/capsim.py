"""Report-driven client selection in vehicular federated learning: simulator.

Vehicles come from microscopic traffic traces (real street networks and demand). In each round
the edge server sees the vehicles inside its zone, collects their reports (step time, training
loss, remaining dwell), selects K, waits for the updates and aggregates what arrives in time.
Malicious vehicles poison their update and may also falsify their report."""
import os, math, gzip, struct, functools, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch
from scipy.stats import hypergeom, binom, norm
torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.abspath(__file__)); TR = f"{ROOT}/../traces"; DATA = f"{ROOT}/../data"

# ---------------------------------------------------------------- data
@functools.lru_cache(None)
def fmnist():
    def rd(n):
        b = gzip.open(f"{DATA}/{n}-ubyte.gz").read(); nd = b[3]; sh = struct.unpack(">" + "I"*nd, b[4:4+4*nd])
        return np.frombuffer(b, np.uint8, offset=4+4*nd).reshape(sh)
    X, y = rd("train-images-idx3").reshape(-1, 784)/255., rd("train-labels-idx1").astype(np.int64)
    Xt, yt = rd("t10k-images-idx3").reshape(-1, 784)/255., rd("t10k-labels-idx1").astype(np.int64)
    m, s = X.mean(), X.std(); f = lambda a: torch.from_numpy(((a-m)/s).astype(np.float32))
    return f(X), torch.from_numpy(y), f(Xt), torch.from_numpy(yt), 10

@functools.lru_cache(None)
def fmnist_shards(alpha, V, n, seed):
    """V client datasets of n samples with Dirichlet(alpha) label skew."""
    r = np.random.default_rng(seed); y = fmnist()[1].numpy(); idx = [np.where(y == c)[0] for c in range(10)]
    P = r.dirichlet([alpha]*10, V)
    return torch.from_numpy(np.stack([np.concatenate([r.choice(idx[c], k) for c, k in enumerate(r.multinomial(n, p)) if k]) for p in P]))

@functools.lru_cache(None)
def trace(zone):
    z = np.load(f"{TR}/{zone}.npz"); return {k: z[k] for k in z.files}

@functools.lru_cache(None)
def drive(zone, n):
    """Driving-manoeuvre task: each stint's own samples are its local data; 15% of vehicles are held out."""
    z = trace(zone); r = np.random.default_rng(0); X, y, c, vid = z["DX"], z["DY"], z["DC"], z["vid"]
    keep = (y != 0) | (r.random(len(y)) < .25); X, y, c = X[keep], y[keep], c[keep]       # thin out queueing
    held = r.random(vid.max()+1) < .15; te = held[vid[c]]; m, s = X[~te].mean(0), X[~te].std(0)+1e-6
    X = ((X-m)/s).astype(np.float32); Xt, yt = X[te], y[te]; k = r.permutation(len(yt))[:20000]
    order = np.argsort(c, kind="stable"); cs = c[order]; S = len(z["start"])
    lo, hi = np.searchsorted(cs, np.arange(S)), np.searchsorted(cs, np.arange(S), "right")
    sh = np.full((S, n), -1, np.int64)
    for i in range(S):
        if hi[i]-lo[i] >= 5 and not held[vid[i]]: sh[i] = order[lo[i] + r.integers(0, hi[i]-lo[i], n)]
    return torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(Xt[k]), torch.from_numpy(yt[k]), 6, torch.from_numpy(sh)

# ---------------------------------------------------------------- model: MLP with one hidden layer, batched over clients
class Net:
    def __init__(s, d, h, c): s.d, s.h, s.c = d, h, c; s.P = d*h + h + h*c + c
    def init(s, g):
        return torch.cat([(torch.randn(s.d*s.h, generator=g)*math.sqrt(2/s.d)), torch.zeros(s.h),
                          (torch.randn(s.h*s.c, generator=g)*math.sqrt(1/s.h)), torch.zeros(s.c)])
    def split(s, W):
        n = W.shape[0]; a = s.d*s.h; b = a+s.h; c = b+s.h*s.c
        return W[:, :a].view(n, s.d, s.h), W[:, a:b].view(n, 1, s.h), W[:, b:c].view(n, s.h, s.c), W[:, c:].view(n, 1, s.c)
    def fwd(s, W, X):
        A, a, B, b = s.split(W); H = torch.relu(torch.bmm(X, A)+a); return H, torch.bmm(H, B)+b
    def grad(s, W, X, y):
        A, a, B, b = s.split(W); n, m = y.shape; H = torch.relu(torch.bmm(X, A)+a); Z = torch.bmm(H, B)+b
        p = torch.softmax(Z, -1); p.scatter_add_(2, y.unsqueeze(-1), -torch.ones(n, m, 1)); p /= m
        gB = torch.bmm(H.transpose(1, 2), p); gb = p.sum(1); dH = torch.bmm(p, B.transpose(1, 2))*(H > 0)
        return torch.cat([torch.bmm(X.transpose(1, 2), dH).flatten(1), dH.sum(1), gB.flatten(1), gb], 1)
    def loss(s, w, X, y):
        n, m = y.shape; _, Z = s.fwd(w[None], X.reshape(1, n*m, -1))
        return torch.nn.functional.cross_entropy(Z[0], y.reshape(-1), reduction="none").view(n, m).mean(1).numpy()
    def evaluate(s, w, X, y):
        _, Z = s.fwd(w[None], X[None]); p = Z[0].argmax(1); acc = (p == y).float().mean().item()
        rec = [(p[y == c] == c).float().mean().item() for c in range(s.c)]; return acc, float(np.mean(rec))

# ---------------------------------------------------------------- certified cap
@functools.lru_cache(None)
def breach(n, m, K, f, rho):
    """Worst-case P(more than f malicious among K drawn uniformly from the top-m pool). n is the number of vehicles in
    COVERAGE, each malicious with probability rho; every one of them is assumed to have talked its way into the pool."""
    b = np.arange(n+1); return float((binom.pmf(b, n, rho)*hypergeom.sf(f, m, np.minimum(b, m), K)).sum())
@functools.lru_cache(None)
def safe_pool(n, nmax, K, f, rho, delta):
    """Smallest pool size meeting the breach target (breach is non-increasing in m); (m, certified)."""
    if breach(n, nmax, K, f, rho) > delta: return nmax, False
    lo, hi = K, nmax
    while lo < hi:
        mid = (lo+hi)//2
        if breach(n, mid, K, f, rho) <= delta: hi = mid
        else: lo = mid+1
    return lo, True

# ---------------------------------------------------------------- aggregation rules (f = tolerated malicious updates)
def agg_mean(U, f, **k): return U.mean(0)
def agg_median(U, f, **k): return U.median(0).values if len(U) % 2 else U.sort(0).values[len(U)//2-1:len(U)//2+1].mean(0)
def agg_tmean(U, f, **k):
    f = min(f, (len(U)-1)//2); return U.sort(0).values[f:len(U)-f].mean(0)
def _d2(U): q = (U*U).sum(1); return (q[:, None]+q[None]-2*U@U.T).clamp_min(0)
def agg_mkrum(U, f, **k):
    n = len(U); D = _d2(U).sort(1).values; s = D[:, 1:max(n-f-1, 2)].sum(1); return U[s.argsort()[:max(n-f, 1)]].mean(0)
def agg_nnm(U, f, **k):
    n = len(U); I = _d2(U).argsort(1)[:, :n-min(f, (n-1)//2)]; return agg_tmean(torch.stack([U[i].mean(0) for i in I]), f)
def agg_cclip(U, f, state=None, **k):
    v = state.get("v", torch.zeros(U.shape[1])); 
    for _ in range(3):
        d = U-v; nr = d.norm(dim=1); tau = nr.median(); v = v + (d*torch.clamp(tau/nr.clamp_min(1e-9), max=1.)[:, None]).mean(0)
    state["v"] = v; return v
def agg_fltrust(U, f, root=None, **k):
    c = torch.relu(torch.nn.functional.cosine_similarity(U, root[None], dim=1)); nr = U.norm(dim=1).clamp_min(1e-9)
    return (U*(c*root.norm()/nr)[:, None]).sum(0)/c.sum().clamp_min(1e-9)
AGG = dict(mean=agg_mean, median=agg_median, tmean=agg_tmean, mkrum=agg_mkrum, nnm=agg_nnm, cclip=agg_cclip, fltrust=agg_fltrust)

# ---------------------------------------------------------------- configuration
class Cfg:
    def __init__(s, **kw):
        s.zone = "bologna"; s.task = "fmnist"; s.rounds = 1000; s.K = 40; s.f = 17; s.Rmin = 35
        s.hidden = 32; s.E = 5; s.B = 32; s.lr = None; s.n_loc = 100; s.shards = 500; s.dir = 0.3
        s.Tmax = 20.; s.cmp_med = 6.; s.cmp_sig = .6; s.payload = 8e6; s.bw = 100e6; s.fc = 3.5; s.ptx = 23.; s.sh = 8.2; s.sh_err = 2.; s.budget = 1500.
        s.rep_noise = .1; s.dwell_noise = .3
        s.sel = "random"; s.score = "speed"; s.kappa = None; s.agg = "tmean"
        s.attack = "none"; s.rho = 0.; s.lie = True; s.claim = .01; s.cluster = False
        s.rho_bar = .1; s.delta = 1e-3
        s.eval_every = 10; s.t0 = 300
        s.__dict__.update(kw)

# ---- Oort, ported from the authors' training selector (oort/oort.py) with its default parameters.
# arm = [reward, duration, last round, times selected]; new clients register with equal reward (equal data size).
def oort_select(st, ids, dur, K, rnd, r, win=5., cut=.7, pen=2., clip=.98, emin=.2, dec=.95):
    if "arm" not in st: st.update(arm={}, eps=.9, thr=10., hist=[], last=[])
    A = st["arm"]
    for q, d in zip(ids, dur): A.setdefault(q, [1e2, d, 0, 0])[1] = d
    st["hist"].append(np.mean([A[q][0] for q in st["last"]]) if st["last"] else 0.); h = st["hist"]
    if rnd >= 40 and rnd % 20 == 0:                                       # pacer
        a, b = sum(h[-40:-20]), sum(h[-20:])
        if abs(b-a) <= .1*a: st["thr"] = min(100., st["thr"]+5)
        elif abs(b-a) >= 5*a: st["thr"] = max(5., st["thr"]-5)
    ds = np.sort([v[1] for v in A.values()]); pref = ds[min(int(len(ds)*st["thr"]/100), len(ds)-1)] if st["thr"] < 100 else np.inf
    rew = np.array([A[q][0] for q in ids]); cnt = np.array([A[q][3] for q in ids]); ts = np.array([A[q][2] for q in ids]); slow = np.where(dur > pref, (pref/np.maximum(dur, 1e-4))**pen, 1.)
    srt = np.sort(rew); cv = srt[min(int(len(srt)*clip), len(srt)-1)]; lo = srt[0]*.999; rg = max(srt[-1]-lo, 1e-4)
    st["eps"] = max(st["eps"]*dec, emin); old, new = np.where(cnt > 0)[0], np.where(cnt == 0)[0]; pick = np.empty(0, int)
    ne = min(int(K*(1-st["eps"])), len(old))
    if ne > 0:
        sc = ((np.minimum(rew[old], cv)-lo)/rg+np.sqrt(.1*np.log(rnd)/ts[old]))*slow[old]; o = np.argsort(-sc); c0 = sc[o[min(ne, len(o)-1)]]*cut
        ca = np.where(sc >= c0)[0]; p = np.maximum(sc[ca], 1e-9); pick = old[r.choice(ca, ne, False, p=p/p.sum())]
    st["last"] = [ids[q] for q in pick]; nx = min(len(new), K-len(pick))
    if nx > 0:
        sc = rew[new]*slow[new]; top = np.argsort(-(sc+1e-9*r.random(len(sc))))[:min(int(win*nx), len(sc))]; p = np.maximum(sc[top], 1e-9); pick = np.r_[pick, new[r.choice(top, nx, False, p=p/p.sum())]]
    if len(pick) < K: rest = np.setdiff1d(np.arange(len(ids)), pick); pick = np.r_[pick, r.choice(rest, K-len(pick), False)]
    return pick

def run(cfg, seed):
    c = cfg; c.lr = c.lr or dict(fmnist=.1, drive=.3)[c.task]; r = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed); z = trace(c.zone)
    if c.task == "fmnist":
        X, y, Xt, yt, nc = fmnist(); sh = fmnist_shards(c.dir, c.shards, c.n_loc, 7); own = r.integers(0, c.shards, len(z["start"])); has = np.ones(len(own), bool)
        root_i = torch.from_numpy(np.random.default_rng(99).choice(len(y), 100, False))
    else:
        X, y, Xt, yt, nc, sh = drive(c.zone, c.n_loc); own = np.arange(len(z["start"])); has = (sh[:, 0] >= 0).numpy()
        root_i = sh[torch.from_numpy(np.random.default_rng(99).choice(np.where(has)[0], 100, False)), 0]
    net = Net(X.shape[1], c.hidden, nc); w = net.init(g); V = z["vid"].max()+1
    S, En, off, xy = z["start"], z["end"], z["off"], z["xy"]
    med = c.cmp_med*np.exp(c.cmp_sig*r.standard_normal(V)); best = c.cmp_med*math.exp(float(norm.ppf(c.claim))*c.cmp_sig)   # claimed speed: a quantile of the honest fleet (default: fastest 1%)
    rnk = r.random(V)
    if c.cluster:      # malicious vehicles enter in waves (same total share)
        first = np.full(V, 1 << 30); np.minimum.at(first, z["vid"], S); wave = (first//120).astype(int); hot = r.random(wave.max()+1) < c.rho/.5; bad = hot[wave] & (rnk < .5)
    else: bad = rnk < c.rho
    if c.attack == "none": bad[:] = False
    byz = bad[z["vid"]]; t = float(c.t0 + r.integers(0, 300)); t_start = t; state = {}; oort = {}
    L = dict(N=[], n=[], m=[], B=[], R=[], RB=[], dur=[], cert=[], ok=[], bpool=[]); C = dict(rnd=[], t=[], acc=[], bal=[])
    rd = 0; guard = 0; collapsed = False
    while rd < c.rounds and guard < 20000 and t-t_start < c.budget:
        guard += 1; ti = int(t)
        if ti >= En.max()-30: break
        P = np.where((S <= ti) & (En > ti+2) & has)[0]; vd = z["vid"][P]; b = byz[P]
        cmp_ = med[vd]; dwell = En[P]-t; p = xy[off[P]+ti-S[P]]; d = np.maximum(np.hypot(p[:, 0]-z["cx"], p[:, 1]-z["cy"]), 10.)
        pl = 32.4+20*np.log10(c.fc)+31.9*np.log10(np.hypot(d, 8.5)); bw = c.bw/c.K; nf = -174+10*np.log10(bw)+9; pl = pl+r.normal(0, c.sh, len(P))
        up = c.payload/(bw*np.log2(1+10**((c.ptx-pl-nf)/10)))          # server-side estimate from the measured channel
        up_true = c.payload/(bw*np.log2(1+10**((c.ptx-pl-nf+r.normal(0, c.sh_err, len(P)))/10)))
        # ---- reports
        rc = cmp_*np.exp(r.normal(0, c.rep_noise, len(P))); rw = dwell*np.exp(r.normal(0, c.dwell_noise, len(P)))
        need_loss = c.score == "loss" or c.sel == "oort"
        rl = net.loss(w, X[sh[own[P]][:, :32]], y[sh[own[P]][:, :32]]) if need_loss else np.zeros(len(P))
        if c.lie and b.any():
            rc[b] = best*np.exp(r.normal(0, c.rep_noise, b.sum())); rw[b] = 600.
            if need_loss: rl[b] = np.quantile(rl[~b], 1-c.claim)*(1+.02*r.random(b.sum())) if (~b).any() else rl[b]
        fin = rc+up; F = np.where((fin <= c.Tmax) & (fin <= rw))[0]; n = len(F)
        if n < c.K: t += 5.; continue
        # ---- scores and selection
        spd = -fin[F]
        sc = {"speed": spd, "loss": rl[F], "dwell": rw[F]}.get(c.score, spd)
        tie = r.random(n)*1e-9; order = np.argsort(-(sc+tie)); m, cert = n, True
        if c.sel == "random": pick = r.choice(n, c.K, False)
        elif c.sel == "greedy": m = c.K; pick = order[:c.K]
        elif c.sel == "powd": m = n; D = r.choice(n, min(2*c.K, n), False); pick = D[np.argsort(-(rl[F][D] if c.score == "loss" else sc[D]))[:c.K]]
        elif c.sel == "refine": m = max(c.K, math.ceil(.8*n)); pick = r.choice(order[:m], c.K, False)
        elif c.sel == "fixed": m = min(n, max(c.K, math.ceil(len(P)/c.kappa))); pick = r.choice(order[:m], c.K, False)
        elif c.sel == "dac": m, cert = safe_pool(len(P), n, c.K, c.f, c.rho_bar, c.delta); pick = r.choice(order[:m], c.K, False)
        elif c.sel == "oort":
            pick = oort_select(oort, P[F], fin[F], c.K, rd+1, r)
            for q in pick: a = oort["arm"][P[F][q]]; a[0], a[2], a[3] = float(rl[F][q])*c.n_loc, rd+1, a[3]+1
        else: raise ValueError(c.sel)
        I = P[F[pick]]; bz = byz[I]
        fin_true = np.where(bz, rc[F[pick]], cmp_[F[pick]]*np.exp(r.normal(0, .05, c.K)))+up_true[F[pick]]   # an attacker need not compute, so it meets the time it claimed
        got = (fin_true <= c.Tmax) & (fin_true <= dwell[F[pick]])      # attackers, too, must still be in coverage
        # the server waits for each selected vehicle until it delivers, leaves coverage, or the deadline passes
        dur = float(np.where(got, fin_true, np.minimum(dwell[F[pick]], c.Tmax)).max()); t += dur + 1.; rd += 1
        L["N"].append(len(P)); L["n"].append(n); L["m"].append(m); L["B"].append(int(bz.sum())); L["R"].append(int(got.sum())); L["RB"].append(int((bz & got).sum())); L["dur"].append(dur+1); L["cert"].append(cert); L["bpool"].append(int(b.sum()))
        ok = got.sum() >= c.Rmin; L["ok"].append(bool(ok))
        if ok:
            J = I[got]; bj = bz[got]; k = len(J); W = w.expand(k, -1).clone(); shj = sh[own[J]]; yy = y[shj]
            if c.attack == "labelflip": yy = torch.where(torch.from_numpy(bj)[:, None], nc-1-yy, yy)
            XX = X[shj]
            for _ in range(c.E):
                q = torch.randint(0, c.n_loc, (k, c.B), generator=g); xb = torch.gather(XX, 1, q[..., None].expand(-1, -1, X.shape[1])); W -= c.lr*net.grad(W, xb, torch.gather(yy, 1, q))
            U = W-w; H = U[torch.from_numpy(~bj)]; nb = int(bj.sum())
            if nb and c.attack not in ("labelflip", "none"):
                if len(H) < 2: H = U
                mu, sd = H.mean(0), H.std(0)
                if c.attack == "ipm": Z = (-2.*mu).expand(nb, -1)
                elif c.attack == "alie":
                    s_ = max(k//2+1-nb, 1); zz = min(max(float(torch.distributions.Normal(0., 1.).icdf(torch.tensor((k-nb-s_)/max(k-nb, 1)).clamp(.01, .99))), .3), 1.5); Z = (mu-zz*sd).expand(nb, -1)
                elif c.attack == "minmax":
                    dm = _d2(H).max(); lo, hi = 0., 20.
                    for _ in range(12):
                        gm = (lo+hi)/2; x_ = mu-gm*sd; lo, hi = (gm, hi) if ((H-x_)**2).sum(1).max() <= dm else (lo, gm)
                    Z = (mu-lo*sd).expand(nb, -1)
                U = U.clone(); U[torch.from_numpy(bj)] = Z
            kw = {}
            if c.agg == "fltrust":
                Wr = w[None].clone()
                for _ in range(c.E): q = torch.randint(0, 100, (1, c.B), generator=g); Wr -= c.lr*net.grad(Wr, X[root_i[q]], y[root_i[q]])
                kw["root"] = (Wr-w)[0]
            w = w + AGG[c.agg](U, c.f, state=state, **kw)
            if not torch.isfinite(w).all() or w.abs().max() > 1e4:      # diverged: the run is lost, record the model as it stands
                w = torch.nan_to_num(w, 0., 0., 0.); collapsed = True
        if rd % c.eval_every == 0 or rd == c.rounds or t-t_start >= c.budget or collapsed:
            a, bl = net.evaluate(w, Xt, yt); C["rnd"].append(rd); C["t"].append(t-t_start); C["acc"].append(a); C["bal"].append(bl)
        if collapsed: break
    q = lambda k: np.array(L[k], float); act = q("ok") > 0
    return dict(acc=C["acc"][-1], bal=C["bal"][-1], curve=C, collapsed=collapsed, rounds=rd, time=t-t_start, share=float((q("RB")/q("R")).mean()), sel_share=float(q("B").mean()/c.K),
                cov_share=float((q("bpool")/q("N")).mean()), N=float(q("N").mean()), lev_hat=float((q("B")/c.K).mean()/max((q("bpool")/q("N")).mean(), 1e-9)), pred_breach=float(np.mean([breach(int(a), int(b_), c.K, c.f, c.rho) for a, b_ in zip(L["N"], L["m"])])) if c.rho > 0 and c.sel in ("random", "refine", "fixed", "dac", "greedy") else None, breach=float((q("B") > c.f).mean()), major=float((q("RB") > q("R")/2).mean()), n=float(q("n").mean()), nmin=float(q("n").min()), nmax=float(q("n").max()),
                kappa=float((q("N")/q("m")).mean()), cert=float(q("cert").mean()), dur=float(q("dur").mean()), drop=float(1-(q("R")-q("RB")).sum()/max((c.K-q("B")).sum(), 1)), skipped=float(1-act.mean()), useful=float(((q('R')-q('RB'))*act).sum()/((t-t_start)/60)), B=[int(v) for v in L["B"]], Ns=[int(v) for v in L["N"]], ns=[int(v) for v in L["n"]], ms=[int(v) for v in L["m"]], bs=[int(v) for v in L["bpool"]])
