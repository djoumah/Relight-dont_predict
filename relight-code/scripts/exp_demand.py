"""Demand robustness at the four car parks (real layouts, 2 min travel, 4 s relight, sticky sign, no saturation
fallback, settings fixed at their nominal validation values from final.json). Arrivals of the test period are
thinned (factor < 1) or replicated with a +-150 s jitter (factor > 1), as in exp_sat29.py. Also reports the peak
demand (vehicles that would be parked if space allowed) against the capacity.
Usage: python3 -I exp_demand.py <scripts dir> <final.json> <out.json>"""
import sys, json, math
sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import poisson
from multiprocessing import Pool
from sim import TEST
from sim_ct import SessionsCT, run_ct

CP = {
    "Grand Arcade": ("data/ga_sessions.npz", [101, 98, 95, 45, 89, 162, 144, 106, 109]),
    "Park Street": ("data/ps_sessions.npz", [78] * 5),
    "Queen Anne's Terrace": ("data/qat_sessions.npz", [112, 27, 50, 36, 111, 38, 25, 38, 29, 38, 31, 38]),
    "Grafton East": ("data/ge_sessions.npz", [10, 8, 18, 72, 19, 121, 19, 122, 176, 20, 111, 192]),
}
FACTORS = [0.6, 0.8, 1.0, 1.2, 1.4]
fin = {m["carpark"]: m for m in json.load(open(sys.argv[2]))["main"]}
st, en = TEST[0] * 60, TEST[1] * 60
n_int = TEST[1] // 5 + 1
k0, k1 = TEST[0] // 5, TEST[1] // 5


class Stream:
    def __init__(self, a, d):
        self.arr, self.dep = a, d


def last3_of(a):
    A = np.bincount((a // 300).astype(int), minlength=n_int)[:n_int].astype(float)
    return np.r_[np.full(3, A[:3].mean()), np.convolve(A, np.ones(3) / 3, mode="valid")[:-1]]


def job(name):
    npz, N = CP[name]
    C = sum(N)
    K, TP = fin[name]["constant"]["k"], fin[name]["last3"]["tau_p"]
    marg = [max(4, math.ceil(0.2 * n)) for n in N]
    base = SessionsCT(npz, mode="entrylog", seed=1)
    rng = np.random.default_rng(11)
    rows = []
    for f in FACTORS:
        a, dp = base.arr.copy(), base.dep.copy()
        if f < 1:
            keep = (a < st) | (rng.random(len(a)) < f); a, dp = a[keep], dp[keep]
        elif f > 1:
            dup = (a >= st) & (rng.random(len(a)) < f - 1); off = rng.uniform(-150, 150, dup.sum())
            a = np.r_[a, a[dup] + off]; dp = np.r_[dp, dp[dup] + off]
        o = np.argsort(a, kind="stable"); S = Stream(a[o], dp[o])
        grid = np.arange(st, en, 60.0)
        park = S.arr + 120.0  # vehicles parked (2 min after the barrier) and not yet gone, as in the replay
        occ = np.searchsorted(np.sort(park), grid) - np.searchsorted(np.sort(np.maximum(S.dep, park + 60.0)), grid)
        kw = dict(T=120.0, d=4.0, alloc="sticky", safe=True, margin=marg, N=N, F=len(N))
        rc = run_ct(S, st, en, "STOCK", np.full(k1 - k0, K), **kw)
        rl = run_ct(S, st, en, "STOCK", (poisson.ppf(TP, last3_of(S.arr) * 4 / 300) + 1).astype(int)[k0:k1], **kw)
        rows.append(dict(factor=f, peak=int(occ.max()), minutes_full=int((occ >= C).sum()), constant=rc, last3=rl))
        print(f"{name:22s} x{f:.1f}: peak {occ.max():5d}/{C} (full {int((occ >= C).sum())} min) | constant K={K} {rc['kwh_year']*0.14:6.2f} kWh G={100*rc['G']:.2f}% redir={rc['redirected']}"
              f" | last3 {rl['kwh_year']*0.14:6.2f} kWh G={100*rl['G']:.2f}% redir={rl['redirected']}", flush=True)
    return dict(carpark=name, capacity=C, k=K, tau_p=TP, rows=rows)


if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(job, list(CP), chunksize=1)
    json.dump(res, open(sys.argv[3], "w"), indent=1)
