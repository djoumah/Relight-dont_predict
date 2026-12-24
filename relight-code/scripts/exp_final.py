"""Final experiments for the revised article: four car parks, real level layouts, 2 min of travel,
4 s relight, sign with one active level. Settings chosen on the validation weeks (G >= 99%), read on test."""
import sys, json, math, time
sys.path.insert(0, sys.argv[1])
import numpy as np
from multiprocessing import Pool
from scipy.stats import poisson
from sim import Sessions, run, TEST, VALID
from sim_ct import SessionsCT, run_ct
from forecast import build, fit_ridge, calibrate, thresholds, TAUS

LSTM_PATH = sys.argv[2]
OUT = sys.argv[3]
CP = {
    "Grand Arcade": dict(npz="data/ga_sessions.npz", N=[101, 98, 95, 45, 89, 162, 144, 106, 109], lstm=True),
    "Park Street": dict(npz="data/ps_sessions.npz", N=[78] * 5, lstm=False),
    "Queen Anne's Terrace": dict(npz="data/qat_sessions.npz", N=[112, 27, 50, 36, 111, 38, 25, 38, 29, 38, 31, 38], lstm=False),
    "Grafton East": dict(npz="data/ge_sessions.npz", N=[10, 8, 18, 72, 19, 121, 19, 122, 176, 20, 111, 192], lstm=False),
}
V = (VALID[0] * 60, VALID[1] * 60, VALID[0] // 5, VALID[1] // 5)
X = (TEST[0] * 60, TEST[1] * 60, TEST[0] // 5, TEST[1] // 5)
TPS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995, 0.9999, 0.99999]
_cache = {}

def load(name):
    if name not in _cache:
        c = CP[name]
        S = Sessions(c["npz"])
        A, Xf, H = build(S)
        pred = fit_ridge(Xf, A)
        m3 = np.r_[np.full(3, A[:3].mean()), np.convolve(A, np.ones(3) / 3, mode="valid")[:-1]]
        sig = {"last3": m3, "ridge": pred}
        if c["lstm"]:
            sig["lstm"] = np.load(LSTM_PATH)["f"].astype(float)
        SC = SessionsCT(c["npz"], mode="entrylog", seed=1)
        marg = [max(4, math.ceil(0.2 * n)) for n in c["N"]]
        _cache[name] = dict(S=S, A=A, sig=sig, SC=SC, N=c["N"], F=len(c["N"]), marg=marg)
    return _cache[name]

def ct(name, win, pol, tgt, **kw):
    L = load(name)
    s, e, k0, k1 = win
    return run_ct(L["SC"], s, e, pol, tgt[k0:k1], N=L["N"], F=L["F"], **kw)

def sticky(name, T, d):
    return dict(T=T, d=d, alloc="sticky", safe=True, margin=load(name)["marg"])

def stock_from(lam, tp, d):
    return (poisson.ppf(tp, np.maximum(lam, 0) * d / 300.0) + 1).astype(int)

def best_constant(name, T, d, daily=False):
    A = load(name)["A"]
    lo, hi = 1, 60
    while lo < hi:
        mid = (lo + hi) // 2
        if ct(name, V, "STOCK", np.full(len(A), mid), **sticky(name, T, d))["G"] >= 0.99: hi = mid
        else: lo = mid + 1
    return dict(k=lo, **ct(name, X, "STOCK", np.full(len(A), lo), daily=daily, **sticky(name, T, d)))

def best_signal(name, sig, T, d, daily=False):
    lam = load(name)["sig"][sig]
    for tp in TPS:
        if ct(name, V, "STOCK", stock_from(lam, tp, d), **sticky(name, T, d))["G"] >= 0.99:
            st = stock_from(lam, tp, d)
            return dict(tau_p=tp, mean_stock=float(st[X[2]:X[3]].mean()), **ct(name, X, "STOCK", st, daily=daily, **sticky(name, T, d)))
    return None

def pat_theta(name):
    L = load(name)
    sig = "lstm" if "lstm" in L["sig"] else "ridge"
    f = L["sig"][sig]
    for tau in TAUS:
        th = thresholds(f, calibrate(f, L["A"], tau)[0])
        if run(L["S"], VALID[0], VALID[1], "LIT", theta=th[V[2]:V[3]], N=L["N"], F=L["F"])["G"] >= 0.99:
            return sig, tau, th
    return sig, TAUS[-1], th

def job_main(name):
    t0 = time.time()
    L = load(name)
    out = dict(carpark=name, levels=L["N"], margins=L["marg"])
    for lab, kw in [("TR", dict(kind="TR")), ("MN", dict(kind="MN")), ("FT", dict(kind="FT")), ("FTS", dict(kind="FTS")),
                    ("T49", dict(kind="FTS", thr=0.49)), ("all_off", dict(kind="FT", thr=2.0))]:
        out[lab] = run(L["S"], TEST[0], TEST[1], N=L["N"], F=L["F"], **kw)
    sig, tau, th = pat_theta(name)
    out["PAT"] = dict(signal=sig, tau=tau, **ct(name, X, "LIT", th, T=120.0, daily=True))
    out["PAT_T0"] = dict(signal=sig, tau=tau, **ct(name, X, "LIT", th, T=0.0))
    out["constant"] = best_constant(name, 120.0, 4.0, daily=True)
    for s in L["sig"]:
        out[s] = best_signal(name, s, 120.0, 4.0, daily=True)
    n = out["constant"]["n"]
    out["ED"] = dict(kwh_year=n * 120 / 3600 * 5 / 1000 * 365 / 154, G=1.0, S=1.0)
    out["sec"] = round(time.time() - t0, 1)
    return out

def job_T(args):
    name, T = args
    sig, tau, th = pat_theta(name)
    return dict(carpark=name, T=T, PAT=ct(name, X, "LIT", th, T=T), constant=best_constant(name, T, 4.0), last3=best_signal(name, "last3", T, 4.0))

def job_d(args):
    name, d = args
    r = dict(carpark=name, d=d, constant=best_constant(name, 120.0, d))
    for s in load(name)["sig"]:
        r[s] = best_signal(name, s, 120.0, d)
    return r

if __name__ == "__main__":
    names = list(CP)
    with Pool(2) as p:
        main = p.map(job_main, names)
        print("main done", flush=True)
        tsw = p.map(job_T, [(n, T) for n in names for T in [0.0, 60.0, 120.0, 180.0]])
        print("travel sweep done", flush=True)
        dsw = p.map(job_d, [(n, d) for n in names for d in [1.0, 4.0, 10.0, 30.0, 60.0, 120.0, 300.0]])
        print("relight sweep done", flush=True)
    # paired 7-day circular block bootstrap over the 154 test days
    rng = np.random.default_rng(7)
    idx = np.array([np.concatenate([(b + np.arange(7)) % 154 for b in rng.integers(0, 154, 22)]) for _ in range(2000)])
    for m in main:
        for lab in ["PAT", "constant", "last3", "ridge", "lstm"]:
            r = m.get(lab)
            if not r or "kwh_day" not in r:
                continue
            e = np.array(r["kwh_day"]); g = np.array(r["g_day"]); nn = np.array(r["n_day"])
            E = e[idx].sum(1) * 365 / 154; G = g[idx].sum(1) / nn[idx].sum(1)
            r["kwh_ci"] = [float(np.percentile(E, 2.5)), float(np.percentile(E, 97.5))]
            r["G_ci"] = [float(np.percentile(G, 2.5)), float(np.percentile(G, 97.5))]
            for k in ["kwh_day", "g_day", "n_day"]:
                r.pop(k)
    json.dump(dict(main=main, travel=tsw, relight=dsw), open(OUT, "w"), indent=1)
    for m in main:
        print(f"\n== {m['carpark']} (levels {m['levels']}, {m['sec']} s)")
        for lab in ["TR", "MN", "FT", "FTS", "T49", "all_off"]:
            r = m[lab]; print(f"   {lab:8s} {r['kwh_year']:9.1f} kWh/yr  G={100*r['G']:6.2f}%  S={r['S']:.3f}")
        for lab in ["PAT_T0", "PAT", "constant", "last3", "ridge", "lstm", "ED"]:
            r = m.get(lab)
            if r is None:
                continue
            ci = f" [{r['kwh_ci'][0]:.1f}, {r['kwh_ci'][1]:.1f}]" if "kwh_ci" in r else ""
            gci = f" [{100*r['G_ci'][0]:.2f}, {100*r['G_ci'][1]:.2f}]" if "G_ci" in r else ""
            extra = f" k={r['k']}" if "k" in r else (f" tau={r['tau']}" if "tau" in r else (f" tau_p={r['tau_p']} stock={r['mean_stock']:.2f}" if "tau_p" in r else ""))
            print(f"   {lab:8s} {r['kwh_year']:9.1f} kWh/yr{ci}  G={100*r['G']:6.2f}%{gci}  S={r.get('S', float('nan')):.3f}{extra}")
    print("\n== travel time (d = 4 s)")
    for r in tsw:
        print(f"   {r['carpark']:22s} T={r['T']:4.0f}s | PAT {r['PAT']['kwh_year']:6.1f} kWh G={100*r['PAT']['G']:.2f}% | constant k={r['constant']['k']} {r['constant']['kwh_year']:6.1f} kWh G={100*r['constant']['G']:.2f}% | last3 " +
              ("n/a" if r['last3'] is None else f"{r['last3']['kwh_year']:6.1f} kWh G={100*r['last3']['G']:.2f}%"))
    print("\n== relight delay (T = 2 min)")
    for r in dsw:
        line = f"   {r['carpark']:22s} d={r['d']:5.0f}s | constant k={r['constant']['k']} {r['constant']['kwh_year']:7.1f} kWh G={100*r['constant']['G']:.2f}%"
        for s in ["last3", "ridge", "lstm"]:
            if s in r:
                q = r[s]; line += f" | {s} " + ("n/a" if q is None else f"{q['kwh_year']:7.1f} kWh G={100*q['G']:.2f}%")
        print(line)
