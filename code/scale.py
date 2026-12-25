"""Server-side cost of CLBS and how the certified pool scales with fleet and cohort size."""
import time, json, numpy as np
from capsim import breach, safe_pool
out = {}
for N in (200, 400, 1000, 2000, 5000):
    T = []
    for _ in range(5):
        breach.cache_clear(); safe_pool.cache_clear(); t = time.perf_counter(); m, c = safe_pool(N, N, 40, 17, .1, 1e-3); T.append(time.perf_counter()-t)
    out[f"N{N}"] = dict(ms=1e3*float(np.median(T)), m=m, ratio=N/m)
for K, f in ((20, 8), (40, 17), (60, 26), (100, 45), (200, 92)):
    m, c = safe_pool(1000, 1000, K, f, .1, 1e-3); out[f"K{K}"] = dict(m=m, ratio=1000/m, ok=c)
r = np.random.default_rng(0); T = []
for _ in range(200):
    s = r.random(400); t = time.perf_counter(); o = np.argsort(s)[:188]; r.choice(o, 40, False); T.append(time.perf_counter()-t)
out["rank_draw_ms"] = 1e3*float(np.median(T))
print(json.dumps(out, indent=0)); json.dump(out, open("../results_scale.json", "w"))
