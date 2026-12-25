"""Find the busiest circular service zone and its occupancy over time."""
import gzip, sys, re, numpy as np, collections
f, rad = sys.argv[1], float(sys.argv[2])
T, cur, t = [], [], None
rt = re.compile(r'<timestep time="([\d.]+)"'); rv = re.compile(r'<vehicle id="([^"]+)" x="([-\d.]+)" y="([-\d.]+)"')
try:
    for l in gzip.open(f, 'rt'):
        m = rv.search(l)
        if m: cur.append((float(m[2]), float(m[3])))
        else:
            m = rt.search(l)
            if m:
                if t is not None: T.append((t, np.array(cur).reshape(-1, 2)))
                t, cur = float(m[1]), []
except EOFError: pass
A = np.concatenate([p for _, p in T]); H = collections.Counter(map(tuple, (A // 100).astype(int)))
best = []
for (i, j), _ in H.most_common(400):
    c = np.array([i, j]) * 100 + 50.; best.append(((np.hypot(*(A - c).T) < rad).sum(), tuple(c)))
best.sort(reverse=True); done = []
for n, c in best:
    if all(np.hypot(c[0]-d[0], c[1]-d[1]) > 2*rad for d in done):
        done.append(c); occ = [int((np.hypot(*(p - np.array(c)).T) < rad).sum()) if len(p) else 0 for _, p in T]
        print(c, 'mean %.0f' % np.mean(occ), 'occ', occ[::max(1, len(occ)//14)])
        if len(done) == 5: break
