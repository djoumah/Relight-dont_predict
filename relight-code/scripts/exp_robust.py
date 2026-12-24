"""Grand Arcade, 2 min travel, 4 s relight, nine real levels: settings fixed at their nominal (validation)
values, then (a) demand thinned or replicated from the first test day, (b) drivers who ignore the sign."""
import sys, json, math
sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import poisson
from sim import TEST
from sim_ct import SessionsCT, run_ct
fin = json.load(open(sys.argv[3]))
ga = next(m for m in fin["main"] if m["carpark"] == "Grand Arcade")
K, TP = ga["constant"]["k"], ga["last3"]["tau_p"]
N = [101, 98, 95, 45, 89, 162, 144, 106, 109]; F = len(N)
marg = [max(4, math.ceil(0.2 * n)) for n in N]
base = SessionsCT(sys.argv[2], mode="entrylog", seed=1)
st, en = TEST[0] * 60, TEST[1] * 60
n_int = TEST[1] // 5 + 1
kw = dict(T=120.0, d=4.0, alloc="sticky", safe=True, margin=marg, N=N, F=F)

class Stream:  # minimal stream object for run_ct (seconds)
    def __init__(self, arr, dep): self.arr, self.dep = arr, dep

def last3_of(arr_s):
    A = np.bincount((arr_s // 300).astype(int), minlength=n_int)[:n_int].astype(float)
    return np.r_[np.full(3, A[:3].mean()), np.convolve(A, np.ones(3) / 3, mode="valid")[:-1]]

out = {"k": K, "tau_p": TP, "demand": [], "compliance": []}
rng = np.random.default_rng(11)
for f in [0.6, 0.8, 1.0, 1.2, 1.4]:
    a, dp = base.arr.copy(), base.dep.copy()
    inside = a >= st
    if f < 1:
        keep = ~inside | (rng.random(len(a)) < f)
        a, dp = a[keep], dp[keep]
    elif f > 1:
        dup = inside & (rng.random(len(a)) < f - 1)
        off = rng.uniform(-150, 150, dup.sum())
        a = np.r_[a, a[dup] + off]; dp = np.r_[dp, dp[dup] + off]
    o = np.argsort(a, kind="stable"); S = Stream(a[o], dp[o])
    m3 = last3_of(S.arr)
    k0, k1 = TEST[0] // 5, TEST[1] // 5
    rc = run_ct(S, st, en, "STOCK", np.full(k1 - k0, K), **kw)
    rl = run_ct(S, st, en, "STOCK", (poisson.ppf(TP, m3 * 4 / 300) + 1).astype(int)[k0:k1], **kw)
    out["demand"].append(dict(factor=f, constant=rc, last3=rl))
    print(f"demand x{f:.1f}: constant k={K} {rc['kwh_year']:.1f} kWh G={100*rc['G']:.2f}% | last3 {rl['kwh_year']:.1f} kWh G={100*rl['G']:.2f}%  (vehicles {rc['n']})", flush=True)
m3 = last3_of(base.arr); k0, k1 = TEST[0] // 5, TEST[1] // 5
for p in [1.0, 0.9, 0.7, 0.5]:
    rc = run_ct(base, st, en, "STOCK", np.full(k1 - k0, K), comply=p, seed=3, **kw)
    rl = run_ct(base, st, en, "STOCK", (poisson.ppf(TP, m3 * 4 / 300) + 1).astype(int)[k0:k1], comply=p, seed=3, **kw)
    out["compliance"].append(dict(p=p, constant=rc, last3=rl))
    print(f"compliance {p:.1f}: constant {rc['kwh_year']:.1f} kWh G={100*rc['G']:.2f}% S={rc['S']:.3f} | last3 {rl['kwh_year']:.1f} kWh G={100*rl['G']:.2f}% S={rl['S']:.3f}", flush=True)
json.dump(out, open(sys.argv[4], "w"), indent=1)
