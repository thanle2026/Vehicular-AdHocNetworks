"""Turn runs/*.json into every table, figure and number of the paper."""
import os, json, glob, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from capsim import breach, safe_pool, trace, drive
ROOT = os.path.dirname(os.path.abspath(__file__)); P = f"{ROOT}/../paper"
R = {}
for f in glob.glob(f"{ROOT}/../runs/*.json"):
    fam, task, name, s = os.path.basename(f)[:-5].split("__"); d = json.load(open(f)); R.setdefault((fam, task, name), {})[int(s[1:])] = d
def G(fam, task, name): d = R[(fam, task, name)]; return [d[s] for s in sorted(d)]
def arr(v, k): return np.array([d[k] for d in v], float)
M = {}
def put(k, v): M[k] = v
def pct(x): return f"{100*x:.1f}"
def pm(v, k="acc"): a = 100*arr(v, k); return f"{a.mean():.1f}$\\pm${a.std(ddof=1):.1f}"
def mp(v, k): return pct(arr(v, k).mean())
SELS = [("random", "Random"), ("powd", "Power-of-choice"), ("refine", "Refine-80"), ("oort", "Oort"), ("greedy", "Fastest"), ("lbs", "CLBS (ours)")]
TASKS = [("drive", "Driving maneuver"), ("fmnist", "Fashion-MNIST")]
def table(name, caption, label, head, rows, spec, star=True, note=""):
    env = "table*" if star else "table"
    s = f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{adjustbox}}{{max width=\\linewidth}}\n\\setlength{{\\tabcolsep}}{{3.5pt}}\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\\\\\n\\midrule\n"
    for r in rows: s += (r if r.startswith("\\") else r+"\\\\")+"\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n" + (f"\\par\\smallskip\\footnotesize {note}\n" if note else "") + f"\\end{{{env}}}\n"
    open(f"{P}/{name}.tex", "w").write(s)

# ---------- traffic
rows = []
for z, lab in (("bologna", "Bologna"), ("lustA", "LuST-A"), ("lustB", "LuST-B")):
    t = trace(z); dw = t["end"]-t["start"]; X = drive(z, 100); sh = X[5]
    ok = (sh[:, 0] >= 0).numpy(); T = int(t["end"].max()); occ = np.zeros(T+2); np.add.at(occ, t["start"][ok], 1); np.add.at(occ, t["end"][ok]+1, -1); occ = occ.cumsum()[300:2100]
    rows.append(f"{lab} & {len(dw)} & {len(set(t['vid']))} & {T} & {np.median(dw):.0f} & {occ.min():.0f}--{occ.max():.0f} & {len(t['DY'])/1e5:.2f}")
    cls = np.bincount(X[3].numpy(), minlength=6)/len(X[3]); put(f"majority.{z}", pct(cls.max()))
table("tab_traffic", "Traffic traces (zones of 500\\,m radius). ``Active'' counts vehicles able to train (not held out, at least five samples) over the simulated window.", "tab:traffic",
      "Zone & Stays & Vehicles & Trace (s) & Median dwell (s) & Active at once & Samples ($\\times10^5$)", rows, "lrrrrrr")
ref = json.load(open(f"{ROOT}/../results_ref.json"))
put("ref.drive", pct(ref["drive_bologna"][0])+"\\%"); put("ref.fmnist", pct(ref["fmnist"][0])+"\\%"); put("ref.lustA", pct(ref["drive_lustA"][0])+"\\%"); put("ref.lustB", pct(ref["drive_lustB"][0])+"\\%")
put("rho", "0.1")

# ---------- main comparison
rows = []
for task, tl in TASKS:
    rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{tl}}}}}\\\\")
    for n, nl in SELS:
        g = lambda c: G("main", task, f"{n}-tmean-{c}")
        lie = [d for a in ("ipm", "minmax", "alie", "labelflip") for d in g(a+"-lie")]; hon = [d for a in ("ipm", "minmax", "alie", "labelflip") for d in g(a+"-honest")]
        rows.append(f"{nl} & {pm(g('none'))} & {pm(g('ipm-honest'))} & {pm(g('ipm-lie'))} & {pm(g('minmax-lie'))} & {pm(g('alie-lie'))} & {pm(g('labelflip-lie'))} & {mp(lie, 'share')} & {mp(lie, 'breach')}")
        for k, v in (("lie.share", mp(lie, "share")+"\\%"), ("lie.breach", mp(lie, "breach")+"\\%"), ("honest.share", mp(hon, "share")+"\\%")): put(f"{task}.{n}.{k}", v)
        for c in ("none", "ipm-honest", "ipm-lie", "minmax-lie", "alie-lie", "labelflip-lie"): put(f"{task}.{n}.{c}", mp(g(c), "acc")+"\\%")
        put(f"{task}.{n}.ipm-lie.collapsed", str(int(sum(d["collapsed"] for d in g("ipm-lie")))))
    if task == "drive": rows.append("\\midrule")
table("tab_main", "Test accuracy (\\%) at the end of the time budget with the trimmed mean, Bologna traffic, ten seeds. ``Truthful'' and ``falsified'' refer to the attackers' reports. The last two columns average over the four falsified-report attacks.", "tab:main",
      " & \\multicolumn{1}{c}{No} & \\multicolumn{1}{c}{Truthful} & \\multicolumn{4}{c}{Falsified reports} & Mal. & Breached\\\\\nSelector & attack & IPM & IPM & Min-Max & ALIE & Label flip & share & rounds", rows, "lcccccccc")

# paired tests
def paired(task, a, b, c):
    x, y = arr(G("main", task, f"{a}-tmean-{c}"), "acc"), arr(G("main", task, f"{b}-tmean-{c}"), "acc"); d = x-y
    p = 1.0 if np.allclose(d, 0) else wilcoxon(x, y).pvalue
    put(f"{task}.diff.{a}.{b}.{c}", f"{100*d.mean():+.1f}"); put(f"{task}.p.{a}.{b}.{c}", f"{p:.3f}"); put(f"{task}.gain.{a}.{b}.{c}", f"{100*d.mean():.1f}")
for task, _ in TASKS:
    for c in ("none", "ipm-lie", "minmax-lie", "alie-lie"):
        for a, b in (("lbs", "random"), ("lbs", "greedy"), ("lbs", "oort"), ("lbs", "refine"), ("greedy", "random")): paired(task, a, b, c)

# ---------- speed
def curve(task, n, at): 
    v = G("curve", task, f"{n}-{at}"); grid = np.linspace(0, 1500, 301); Y = []
    for d in v:
        t, a = np.array(d["curve"]["t"]), np.array(d["curve"]["acc"]); y = np.interp(grid, t, a); y[grid < t[0]] = np.nan; Y.append(y)
    return grid, np.array(Y)
def tta(v, x):
    out = []
    for d in v:
        hit = [t for t, a in zip(d["curve"]["t"], d["curve"]["acc"]) if a >= x]; out.append(hit[0] if hit else None)
    return out
TARGET = dict(drive=.60, fmnist=.75)
rows = []
for task, tl in TASKS:
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{tl}}} (target accuracy {100*TARGET[task]:.0f}\\%)}}\\\\")
    for n, nl in SELS:
        v = G("curve", task, f"{n}-none"); vi = G("curve", task, f"{n}-ipm")
        cells = []
        for vv in (v, vi):
            T = tta(vv, TARGET[task]); ok = [t for t in T if t is not None]
            cells.append(f"{np.median(ok):.0f} ({len(ok)}/{len(T)})" if len(ok) > len(T)/2 else f"-- ({len(ok)}/{len(T)})")
            put(f"{task}.{n}.tta.{'none' if vv is v else 'ipm'}", f"{np.median(ok):.0f}" if len(ok) > len(T)/2 else "--"); put(f"{task}.{n}.ttan.{'none' if vv is v else 'ipm'}", f"{len(ok)}")
        rows.append(f"{nl} & {arr(v,'rounds').mean():.0f} & {arr(v,'dur').mean():.1f} & {arr(v,'useful').mean():.0f} & {cells[0]} & {arr(vi,'useful').mean():.0f} & {cells[1]}")
        put(f"{task}.{n}.rounds", f"{arr(v,'rounds').mean():.0f}"); put(f"{task}.{n}.dur", f"{arr(v,'dur').mean():.1f}"); put(f"{task}.{n}.useful", f"{arr(v,'useful').mean():.0f}")
    if task == "drive": rows.append("\\midrule")
table("tab_speed", "Speed. Rounds, mean round duration and delivered honest updates per minute, and the median simulated time to the target accuracy (in brackets: seeds that reach it; ``--'' if half or fewer do).", "tab:speed",
      " & \\multicolumn{4}{c}{No attack} & \\multicolumn{2}{c}{IPM, falsified}\\\\\nSelector & Rounds & Round (s) & Useful/min & To target (s) & Useful/min & To target (s)", rows, "lcccccc")

# ---------- aggregators
AGGS = [("mean", "Mean"), ("median", "Median"), ("tmean", "Trimmed mean"), ("mkrum", "Multi-Krum"), ("cclip", "Centered clipping"), ("nnm", "NNM + trimmed mean"), ("fltrust", "FLTrust")]
rows = []
for ag, al in AGGS:
    row = al
    for n in ("greedy", "lbs"):
        v = G("main", "drive", f"{n}-tmean-ipm-lie") if ag == "tmean" else G("agg", "drive", f"{n}-{ag}")
        row += f" & {pm(v)} & {int(sum(d['collapsed'] for d in v))}/{len(v)}"; put(f"agg.{n}.{ag}", mp(v, "acc")+"\\%")
    rows.append(row)
table("tab_agg", "IPM with falsified reports under other aggregation rules (driving task, ten seeds): accuracy (\\%) and number of diverged runs.", "tab:agg",
      " & \\multicolumn{2}{c}{Fastest} & \\multicolumn{2}{c}{CLBS}\\\\\nRule & acc. & diverged & acc. & diverged", rows, "lcccc", star=False)

# ---------- traffic scenarios
rows = []
for n, nl in SELS:
    row = nl
    for z in ("lustA", "lustB"):
        for at in ("none", "ipm", "minmax"):
            v = G("zone", "drive", f"{z}-{n}-{at}"); row += f" & {100*arr(v,'acc').mean():.1f}"; put(f"zone.{z}.{n}.{at}", mp(v, "acc")+"\\%")
    rows.append(row)
table("tab_zone", "Luxembourg zones, driving task: accuracy (\\%), mean of five seeds, falsified reports.", "tab:zone",
      " & \\multicolumn{3}{c}{LuST-A} & \\multicolumn{3}{c}{LuST-B}\\\\\nSelector & None & IPM & Min-Max & None & IPM & Min-Max", rows, "lcccccc", star=False)
rows = []
for z, lab in (("lustA", "LuST-A"), ("lustB", "LuST-B")):
    for at, al in (("none", "no attack"), ("ipm", "IPM")):
        rows.append(f"{lab}, {al} & " + " & ".join(f"{100*arr(G('zone','fmnist',f'{z}-{n}-{at}'),'acc').mean():.1f}" for n, _ in SELS))
table("tab_zonef", "Luxembourg zones, Fashion-MNIST: accuracy (\\%), mean of five seeds, falsified reports.", "tab:zonef", "Setting & " + " & ".join(l for _, l in SELS), rows, "lcccccc")

# ---------- robustness of the guarantee
rows = []
def rob(label, key, fam, names, task="drive"):
    row = label
    for nm in names:
        v = G(fam, task, nm); row += f" & {100*arr(v,'acc').mean():.1f} & {100*arr(v,'breach').mean():.1f}"; put(f"rob.{key}.{nm}", mp(v, "acc")+"\\%"); put(f"rob.{key}.{nm}.breach", mp(v, "breach")+"\\%")
    rows.append(row)
rob("Base case", "base", "main", ["random-tmean-ipm-lie", "greedy-tmean-ipm-lie", "lbs-tmean-ipm-lie"])
rob("Clustered attackers", "clust", "clust", ["random", "greedy", "lbs"])
for k, l in (("noise3", "Report noise 0.3"), ("sig3", "Compute spread $\\sigma=0.3$"), ("sig9", "Compute spread $\\sigma=0.9$"), ("K20", "$K=20$, $f=8$"), ("K60", "$K=60$, $f=26$"), ("d2", "$\\delta=10^{-2}$"), ("d4", "$\\delta=10^{-4}$")):
    rob(l, k, "sens", [f"{k}-{n}-ipm" for n in ("random", "greedy", "lbs")])
table("tab_robust", "Sensitivity under IPM with falsified reports (driving task): accuracy and breached rounds (\\%).", "tab:robust",
      " & \\multicolumn{2}{c}{Random} & \\multicolumn{2}{c}{Fastest} & \\multicolumn{2}{c}{CLBS}\\\\\nSetting & acc. & breach & acc. & breach & acc. & breach", rows, "lcccccc", star=False)
for rb in ("0.15", "0.2"):
    v = G("clust", "drive", f"lbs-rb{rb}"); put(f"clust.rb{rb}", mp(v, "acc")+"\\%"); put(f"clust.rb{rb}.breach", mp(v, "breach")+"\\%")
rows = []
for q in ("0.05", "0.1", "0.25", "0.5"):
    row = f"{int(round(100*float(q)))}\\%"
    for n in ("powd", "oort", "greedy", "lbs"):
        v = G("claim", "drive", f"{n}-{q}"); row += f" & {100*arr(v,'acc').mean():.1f} & {100*arr(v,'share').mean():.1f}"; put(f"claim.{n}.{q}", mp(v, "acc")+"\\%"); put(f"claim.{n}.{q}.share", mp(v, "share")+"\\%")
    rows.append(row)
table("tab_claim", "How bold the false claim is: attackers claim the training time (and loss) at the given top quantile of the honest fleet. Accuracy and malicious share of delivered updates (\\%), IPM, driving task.", "tab:claim",
      "Claimed & \\multicolumn{2}{c}{Power-of-choice} & \\multicolumn{2}{c}{Oort} & \\multicolumn{2}{c}{Fastest} & \\multicolumn{2}{c}{CLBS}\\\\\nquantile & acc. & share & acc. & share & acc. & share & acc. & share", rows, "lcccccccc")
rows = []
LINK = [("bw25", "25\\,MHz"), ("bw50", "50\\,MHz"), (None, "100\\,MHz, 8\\,Mbit, 8.2\\,dB"), ("bw200", "200\\,MHz"), ("pay4", "4\\,Mbit"), ("pay16", "16\\,Mbit"), ("pay32", "32\\,Mbit"), ("sh4", "Shadowing 4\\,dB"), ("sh12", "Shadowing 12\\,dB")]
for k, l in LINK:
    row = l
    for n in ("random", "greedy", "lbs"):
        a = G("net", "drive", f"{k}-{n}-none") if k else G("main", "drive", f"{n}-tmean-none")[:5]
        b = G("net", "drive", f"{k}-{n}-ipm") if k else G("main", "drive", f"{n}-tmean-ipm-lie")[:5]
        row += f" & {arr(a,'useful').mean():.0f} & {100*arr(b,'acc').mean():.1f}"
        put(f"net.{k or 'base'}.{n}.useful", f"{arr(a,'useful').mean():.0f}"); put(f"net.{k or 'base'}.{n}.acc", mp(b, "acc")+"\\%"); put(f"net.{k or 'base'}.{n}.rounds", f"{arr(a,'rounds').mean():.0f}")
        put(f"net.{k or 'base'}.{n}.clean", mp(a, "acc")+"\\%")
    rows.append(row)
table("tab_radio", "Radio link (driving task, five seeds; one parameter changed at a time): delivered honest updates per minute without attack, and accuracy (\\%) under IPM with falsified reports.", "tab:radio",
      " & \\multicolumn{2}{c}{Random} & \\multicolumn{2}{c}{Fastest} & \\multicolumn{2}{c}{CLBS}\\\\\nSetting & upd./min & acc. & upd./min & acc. & upd./min & acc.", rows, "lcccccc")

# ---------- figures
C = dict(random="#f2a600", greedy="#f47230", oort="#00b894", lbs="#257de0")
STY = dict(random=(":", "s", "Random"), greedy=("--", "^", "Fastest"), oort=("-.", "o", "Oort"), lbs=("-", "D", "CLBS (ours)"))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5, "lines.linewidth": 1.6, "legend.frameon": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.6), sharex=True)
for i, (task, tl) in enumerate(TASKS):
    for j, (at, al) in enumerate((("none", "no attack"), ("ipm", "IPM, falsified reports"))):
        for n in ("random", "oort", "greedy", "lbs"):
            x, Y = curve(task, n, at); keep = ~np.isnan(Y).any(0); ax[i, j].plot(x[keep], 100*Y[:, keep].mean(0), color=C[n], ls=STY[n][0], label=STY[n][2])
        ax[i, j].set_title(f"{tl}: {al}", fontsize=8)
    ax[i, 0].set_ylabel("test accuracy (%)"); lo = dict(drive=45, fmnist=30)[task]; hi = dict(drive=70, fmnist=85)[task]
    ax[i, 0].set_ylim(lo, hi); ax[i, 1].set_ylim(0, hi)
for a in ax[1]: a.set_xlabel("simulated time (s)")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4); fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(f"{P}/fig_curves.pdf"); plt.close(fig)

KS = (1.75, 2., 2.5, 3., 4., 6., 8.)
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5))
for task, tl, c, mk, ls in (("drive", "driving", "#257de0", "o", "-"), ("fmnist", "Fashion-MNIST", "#f47230", "s", "--")):
    for at, al, fill in (("ipm", "IPM", True), ("none", "no attack", False)):
        ax[0].plot(KS, [100*arr(G("lev", task, f"k{k}-{at}"), "acc").mean() for k in KS], color=c, marker=mk, ls=ls if fill else ":", mfc=c if fill else "white", label=f"{tl}, {al}")
ax[0].set_xlabel(r"pool ratio $N/m$"); ax[0].set_ylabel("test accuracy (%)"); ax[0].legend(fontsize=6.5)
obs = [arr(G("lev", "drive", f"k{k}-ipm"), "breach").mean() for k in KS]
bound = []
for k in KS:
    v = G("lev", "drive", f"k{k}-ipm"); bound.append(np.mean([np.mean([breach(a, m, 40, 17, .1) for a, m in zip(d["Ns"], d["ms"])]) for d in v]))
ax[1].semilogy(KS, np.maximum(bound, 1e-6), color="#191919", ls="--", marker="x", label=r"certificate $\Phi(N,m)$")
o = np.array(obs); K_ = np.array(KS); ax[1].semilogy(K_[o > 0], o[o > 0], color="#257de0", marker="o", label="observed breach rate"); ax[1].semilogy(K_[o == 0], np.full((o == 0).sum(), 1e-6), color="#257de0", marker="v", mfc="white", ls="", label="no breach observed")
ax[1].axhline(1e-3, color="#666666", lw=.8); ax[1].text(KS[-1], 1.4e-3, r"$\delta=10^{-3}$", ha="right", fontsize=7)
ax[1].set_xlabel(r"pool ratio $N/m$"); ax[1].set_ylabel("probability of a breached round"); ax[1].set_ylim(5e-7, 2); ax[1].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(f"{P}/fig_leverage.pdf"); plt.close(fig)
for k, o, b in zip(KS, obs, bound):
    put(f"lev.{k}.obs", pct(o)+"\\%"); put(f"lev.{k}.bound", f"{b:.1e}")
    for task, _ in TASKS:
        for at in ("none", "ipm", "minmax"): put(f"lev.{task}.{k}.{at}", mp(G("lev", task, f"k{k}-{at}"), "acc")+"\\%")

RHO = (.02, .05, .1, .15, .2, .3)
def rv(n, rho): return G("main", "drive", f"{n}-tmean-ipm-lie") if rho == .1 else G("rho", "drive", f"{n}-{rho}")
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5))
for n in ("random", "oort", "greedy", "lbs"):
    for i, k in enumerate(("acc", "share")):
        ax[i].plot(RHO, [100*arr(rv(n, r), k).mean() for r in RHO], color=C[n], ls=STY[n][0], marker=STY[n][1], ms=4, label=STY[n][2])
lm = lambda r: G("main", "drive", "lbs-tmean-ipm-lie") if r == .1 else G("rho", "drive", f"lbsm-{r}")
for i, k in enumerate(("acc", "share")):
    ax[i].plot(RHO, [100*arr(lm(r), k).mean() for r in RHO], color="#6a4ce2", ls="-", marker="*", ms=6, label=r"CLBS, $\bar\rho=\rho$")
    ax[i].axvline(.1, color="#666666", lw=.8); ax[i].set_xlabel(r"malicious fraction $\rho$")
ax[0].set_ylabel("test accuracy (%)"); ax[1].set_ylabel("malicious share of updates (%)"); ax[1].plot(RHO, [100*r for r in RHO], color="#999999", lw=.8); ax[1].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{P}/fig_rho.pdf"); plt.close(fig)
for r in RHO:
    for n in ("random", "refine", "powd", "oort", "greedy", "lbs"):
        v = rv(n, r); put(f"rho.{r}.{n}", mp(v, "acc")+"\\%"); put(f"rho.{r}.{n}.breach", mp(v, "breach")+"\\%"); put(f"rho.{r}.{n}.coll", str(int(sum(d["collapsed"] for d in v))))
    v = lm(r); put(f"rho.{r}.lbsm", mp(v, "acc")+"\\%"); put(f"rho.{r}.lbsm.useful", f"{arr(v,'useful').mean():.0f}")
    if r != .1: put(f"rho.{r}.lbsm.clean", mp(G("rho", "drive", f"lbsm-{r}-none"), "acc")+"\\%")

# certified pool in the base runs
v = G("main", "drive", "lbs-tmean-ipm-lie"); put("lbs.ratio", f"{arr(v,'kappa').mean():.2f}"); put("lbs.pool", f"{np.mean([np.mean(d['ms']) for d in v]):.0f}"); put("lbs.N", f"{arr(v,'N').mean():.0f}"); put("lbs.cert", pct(arr(v,'cert').mean())+"\\%")
sc = json.load(open(f"{ROOT}/../results_scale.json")); put("scale.ms400", f"{sc['N400']['ms']:.0f}"); put("scale.ms5000", f"{sc['N5000']['ms']/1000:.1f}")
for K in (20, 40, 60, 100, 200): put(f"scale.K{K}", f"{sc[f'K{K}']['ratio']:.1f}")
for N in (200, 5000): put(f"scale.N{N}", f"{sc[f'N{N}']['ratio']:.2f}")
v = G("net", "drive", "pay32-lbs-none"); put("net.pay32.cert", f"{100*arr(v,'cert').mean():.0f}\\%"); put("net.pay32.n", f"{arr(v,'n').mean():.0f}")
for n in ("random", "lbs", "lbs-rb0.2"): put(f"clust.{n}.useful", f"{arr(G('clust','drive',n),'useful').mean():.0f}")
v = [d for t, _ in TASKS for c in ("ipm", "minmax", "alie", "labelflip") for h in ("lie",) for d in G("main", t, f"lbs-tmean-{c}-{h}")]
put("lbs.breaches", str(sum(sum(b > 17 for b in d["B"]) for d in v))); put("lbs.rounds", f"{sum(len(d['B']) for d in v):,}".replace(",", "{,}"))
v = G("main", "drive", "refine-tmean-none"); put("refine.ratio", f"{arr(v,'kappa').mean():.2f}")
v = G("main", "drive", "random-tmean-none"); put("feas.n", f"{arr(v,'n').mean():.0f}")
put("greedy.lev", f"{arr(G('main','drive','greedy-tmean-none'),'kappa').mean():.1f}")
put("refgain", M["drive.diff.lbs.refine.ipm-lie"].lstrip("-")); put("nruns", str(sum(len(x) for x in R.values())))
with open(f"{P}/results_macros.tex", "w") as f:
    for k, v in M.items(): f.write(f"\\expandafter\\def\\csname v:{k}\\endcsname{{{v}}}\n")
json.dump(M, open(f"{ROOT}/../macros.json", "w"), indent=0)
print("ok", len(M), "macros")
