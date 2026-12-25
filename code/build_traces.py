"""FCD (1 s) of one circular service zone -> compact stint arrays + driving-manoeuvre dataset.
A 'stint' is one contiguous stay of a vehicle inside the zone; it is the FL client."""
import gzip, re, sys, os, numpy as np, collections
os.environ.setdefault("SUMO_HOME", __import__("sumo").SUMO_HOME)
import sumolib
src, net, cx, cy, R, out = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6]), sys.argv[6]
NET = sumolib.net.readNet(net, withInternal=True)
lane_len, lane_vmax = {}, {}
for e in NET.getEdges(withInternal=True):
    for l in e.getLanes(): lane_len[l.getID()] = l.getLength(); lane_vmax[l.getID()] = l.getSpeed()
rt = re.compile(r'<timestep time="([\d.]+)"')
rv = re.compile(r'<vehicle id="([^"]+)" x="([-\d.]+)" y="([-\d.]+)" angle="([-\d.]+)" speed="([\d.]+)" pos="([\d.]+)" lane="([^"]+)" acceleration="([-\d.]+)"')
tr = collections.defaultdict(list); frame = []; t = None; t0 = None
def flush():
    if t is None: return
    lanes = collections.defaultdict(list)
    for v in frame: lanes[v[6]].append(v)
    for L, vs in lanes.items():
        vs.sort(key=lambda v: v[5])
        for k, v in enumerate(vs):
            gap, ls = (min(vs[k+1][5]-v[5], 100.), vs[k+1][4]) if k+1 < len(vs) else (100., 30.)
            if (v[1]-cx)**2 + (v[2]-cy)**2 <= R*R:
                ll, vm = lane_len.get(L, 100.), lane_vmax.get(L, 13.9)
                tr[v[0]].append((t, v[1], v[2], v[3], v[4], v[7], gap, ls, min(ll-v[5], 200.), vm))
for l in gzip.open(src, 'rt'):
    m = rv.search(l)
    if m: frame.append((m[1], float(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6]), m[7], float(m[8]))); continue
    m = rt.search(l)
    if m: flush(); t = int(float(m[1])); frame = []; t0 = t if t0 is None else t0
flush()
S, E_, off, X, vid = [], [], [0], [], []
DX, DY, DC = [], [], []
for k, (v, rows) in enumerate(tr.items()):
    a = np.array(rows, np.float32); cut = np.where(np.diff(a[:, 0]) > 1.5)[0] + 1
    for p in np.split(a, cut):
        if len(p) < 5: continue
        c = len(S); S.append(int(p[0, 0]) - t0); E_.append(int(p[-1, 0]) - t0); vid.append(k)
        X.append(p[:, 1:3]); off.append(off[-1] + len(p))
        ang, sp = p[:, 3], p[:, 4]
        for i in range(4, len(p) - 3, 2):
            d = lambda x: (x + 180) % 360 - 180
            turn, dv, vf = d(ang[i+3]-ang[i]), sp[i+3]-sp[i], sp[i+3]
            y = 4 if turn < -25 else 5 if turn > 25 else 0 if vf < .5 else 1 if dv < -1.5 else 3 if dv > 1.5 else 2
            DX.append(np.r_[sp[i-4:i+1]/15, p[i, 5]/3, d(ang[i]-ang[i-4])/45, p[i, 6]/50, p[i, 7]/15, (p[i, 7]-sp[i])/10, p[i, 8]/100, p[i, 9]/15])
            DY.append(y); DC.append(c)
DX, DY, DC = np.array(DX, np.float32), np.array(DY, np.int64), np.array(DC, np.int32)
np.savez_compressed(out, start=np.array(S), end=np.array(E_), off=np.array(off), xy=np.concatenate(X), vid=np.array(vid), cx=cx, cy=cy, R=R, DX=DX, DY=DY, DC=DC)
T = max(E_); occ = np.zeros(T+2); np.add.at(occ, np.array(S), 1); np.add.at(occ, np.array(E_)+1, -1); occ = occ.cumsum()
dw = np.array(E_) - np.array(S)
print(out, 'stints', len(S), 'vehicles', len(set(vid)), 'T', T, 'occ', occ[::300].astype(int).tolist())
print('dwell quantiles', np.quantile(dw, [.1, .25, .5, .75, .9]), 'samples', len(DY), 'classes', np.bincount(DY)/len(DY))
