"""Last checks for the paper: (a) the sign that spreads the reserve over the levels, real layouts,
2 min travel, 4 s relight; (b) layout 5 x N against the real levels; (c) occupancy peaks in the
validation weeks (saturation fallback); (d) night guidance of the reserves."""
import sys, json, math
sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import poisson
from sim import Sessions, TEST, VALID
from sim_ct import SessionsCT, run_ct
fin = json.load(open(sys.argv[2]))
CP = {"Grand Arcade": ("data/ga_sessions.npz", [101, 98, 95, 45, 89, 162, 144, 106, 109], [190] * 5),
      "Park Street": ("data/ps_sessions.npz", [78] * 5, None),
      "Queen Anne's Terrace": ("data/qat_sessions.npz", [112, 27, 50, 36, 111, 38, 25, 38, 29, 38, 31, 38], [114] * 5),
      "Grafton East": ("data/ge_sessions.npz", [10, 8, 18, 72, 19, 121, 19, 122, 176, 20, 111, 192], None)}
V = (VALID[0] * 60, VALID[1] * 60, VALID[0] // 5, VALID[1] // 5)
X = (TEST[0] * 60, TEST[1] * 60, TEST[0] // 5, TEST[1] // 5)
out = {}
for name, (npz, N, N5) in CP.items():
    m = next(q for q in fin["main"] if q["carpark"] == name)
    SC = SessionsCT(npz, mode="entrylog", seed=1)
    S = Sessions(npz)
    Y = 365 * 1440
    occ = np.zeros(Y + 1, np.int64); np.add.at(occ, S.arr, 1); np.add.at(occ, np.minimum(S.dep, Y), -1); O = np.cumsum(occ)[:Y]
    cap = sum(N)
    res = dict(capacity=cap, valid_peak=int(O[VALID[0]:VALID[1]].max()), test_peak=int(O[TEST[0]:TEST[1]].max()), sat=math.ceil(0.03 * cap))
    A = np.bincount(S.arr[S.arr < TEST[1]] // 5, minlength=TEST[1] // 5).astype(float)
    m3 = np.r_[np.full(3, A[:3].mean()), np.convolve(A, np.ones(3) / 3, mode="valid")[:-1]]
    def go(win, pol, tgt, NN, **kw):
        s, e, k0, k1 = win
        return run_ct(SC, s, e, pol, tgt[k0:k1], N=NN, F=len(NN), **kw)
    # (a) spread sign (safe switching), real levels
    k = next(k for k in range(1, 80) if go(V, "STOCK", np.full(len(A), k), N, T=120.0, d=4.0, alloc="spread", safe=True)["G"] >= 0.99)
    r = go(X, "STOCK", np.full(len(A), k), N, T=120.0, d=4.0, alloc="spread", safe=True)
    res["spread_sign_constant"] = dict(k=k, **{q: r[q] for q in ["kwh_year", "G", "S"]})
    # (b) 5 x N layout, sticky sign
    if N5:
        marg5 = [max(4, math.ceil(0.2 * n)) for n in N5]
        kk = next(k for k in range(1, 40) if go(V, "STOCK", np.full(len(A), k), N5, T=120.0, d=4.0, alloc="sticky", safe=True, margin=marg5)["G"] >= 0.99)
        rc = go(X, "STOCK", np.full(len(A), kk), N5, T=120.0, d=4.0, alloc="sticky", safe=True, margin=marg5)
        tp = m["last3"]["tau_p"]
        rl = go(X, "STOCK", (poisson.ppf(tp, m3 * 4 / 300) + 1).astype(int), N5, T=120.0, d=4.0, alloc="sticky", safe=True, margin=marg5)
        res["layout_5xN"] = dict(constant=dict(k=kk, kwh_year=rc["kwh_year"], G=rc["G"]), last3=dict(kwh_year=rl["kwh_year"], G=rl["G"]))
    # (d) night guidance (00:00-06:00) of the reserves in the main configuration
    res["night_G"] = {lab: m[lab].get("night_G") for lab in ["PAT", "constant", "last3"] if m.get(lab)}
    out[name] = res
    print(name, json.dumps(res))
json.dump(out, open(sys.argv[3], "w"), indent=1)
