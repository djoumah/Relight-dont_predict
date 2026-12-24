"""Revision experiments on the real level layouts (T = 2 min, relight 4 s unless stated).
(A) sensitivity of the sign constants: switching margin (share of the active level left free) and hold time;
(B) service day by day: test days below 99 %, worst day, busiest day, for the reserves and the batched threshold;
(C) paired block bootstrap of the energy of a forecast-sized reserve against the last three counts (4 s, 5 min),
    and of the last three counts against the constant reserve;
(D) every run reports `redirected`: drivers whose level was full on arrival (scored unguided).
Usage: python3 -I exp_revision.py <scripts dir> <lstm_forecasts.npz> <out.json>"""
import sys, json, math, time
sys.path.insert(0, sys.argv[1])
import numpy as np
from multiprocessing import Pool
import exp_final as EF

OUT = sys.argv[3]
SENS = [(0.2, 300.0), (0.1, 300.0), (0.3, 300.0), (0.2, 60.0), (0.2, 120.0), (0.2, 600.0)]


def kw_sign(name, T=120.0, d=4.0, frac=0.2, hold=300.0):
    N = EF.CP[name]["N"]
    return dict(T=T, d=d, alloc="sticky", safe=True, hold=hold, margin=[max(4, math.ceil(frac * n)) for n in N])


def best_constant_kw(name, kw, daily=False):
    A = EF.load(name)["A"]
    lo, hi = 1, 60
    while lo < hi:
        mid = (lo + hi) // 2
        if EF.ct(name, EF.V, "STOCK", np.full(len(A), mid), **kw)["G"] >= 0.99:
            hi = mid
        else:
            lo = mid + 1
    return dict(k=lo, **EF.ct(name, EF.X, "STOCK", np.full(len(A), lo), daily=daily, **kw))


def best_signal_kw(name, sig, kw, daily=False):
    lam = EF.load(name)["sig"][sig]
    for tp in EF.TPS:
        st = EF.stock_from(lam, tp, kw["d"])
        if EF.ct(name, EF.V, "STOCK", st, **kw)["G"] >= 0.99:
            return dict(tau_p=tp, mean_stock=float(st[EF.X[2]:EF.X[3]].mean()),
                        **EF.ct(name, EF.X, "STOCK", st, daily=daily, **kw))
    return None


def strip(r):
    return {k: v for k, v in r.items() if k not in ("kwh_day", "g_day", "n_day")} if r else r


def day_stats(r):
    g = np.array(r["g_day"]); n = np.array(r["n_day"])
    ok = n > 0
    share = g[ok] / n[ok]
    busiest = int(np.argmax(n))
    return dict(days=int(ok.sum()), days_below_99=int((share < 0.99).sum()), worst_day_G=float(share.min()),
                busiest_day=busiest, busiest_day_n=int(n[busiest]), busiest_day_G=float(g[busiest] / n[busiest]))


def job(args):
    name, task = args
    t0 = time.time()
    out = dict(carpark=name, task=task)
    if task == "sens":
        rows = []
        for frac, hold in SENS:
            kw = kw_sign(name, frac=frac, hold=hold)
            rows.append(dict(frac=frac, hold=hold, constant=best_constant_kw(name, kw), last3=best_signal_kw(name, "last3", kw)))
        out["rows"] = rows
    elif task == "daily":
        kw = kw_sign(name)
        sig, tau, th = EF.pat_theta(name)
        runs = dict(constant=best_constant_kw(name, kw, daily=True), last3=best_signal_kw(name, "last3", kw, daily=True),
                    PAT_T0=EF.ct(name, EF.X, "LIT", th, T=0.0, daily=True), PAT=EF.ct(name, EF.X, "LIT", th, T=120.0, daily=True))
        out["runs"] = {k: dict(**strip(v), **day_stats(v)) for k, v in runs.items()}
    else:  # bootstrap at a given relight delay
        d = float(task.split("_")[1])
        kw = kw_sign(name, d=d)
        runs = dict(constant=best_constant_kw(name, kw, daily=True))
        for s in EF.load(name)["sig"]:
            runs[s] = best_signal_kw(name, s, kw, daily=True)
        out["d"] = d
        out["kwh_day"] = {k: v["kwh_day"] for k, v in runs.items()}
        out["runs"] = {k: strip(v) for k, v in runs.items()}
    out["sec"] = round(time.time() - t0, 1)
    print(f"{name} {task} done in {out['sec']} s", flush=True)
    return out


if __name__ == "__main__":
    names = list(EF.CP)
    jobs = [(n, t) for n in names for t in ["sens", "daily", "boot_4", "boot_300"]]
    jobs.sort(key=lambda j: j[0] != "Grand Arcade")  # longest first
    with Pool(2) as p:
        res = p.map(job, jobs, chunksize=1)
    rng = np.random.default_rng(7)  # same resamples as exp_final.py
    idx = np.array([np.concatenate([(b + np.arange(7)) % 154 for b in rng.integers(0, 154, 22)]) for _ in range(2000)])
    for r in res:
        if "kwh_day" not in r:
            continue
        E = {k: np.array(v) for k, v in r.pop("kwh_day").items()}
        cmp = {}
        pairs = [("last3", "constant")] + [(s, "last3") for s in ("ridge", "lstm") if s in E]
        for a, b in pairs:
            ratio = E[a][idx].sum(1) / E[b][idx].sum(1) - 1
            cmp[f"{a}_vs_{b}"] = dict(point=float(E[a].sum() / E[b].sum() - 1),
                                      ci=[float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))])
        r["paired"] = cmp
    json.dump(res, open(OUT, "w"), indent=1)
    W = 0.14
    for r in res:
        if r["task"] == "sens":
            print(f"\n== {r['carpark']} sensitivity (0.7 W)")
            for row in r["rows"]:
                c, l = row["constant"], row["last3"]
                ls = "last3 n/a (no tau_p reaches 99% on validation)" if l is None else f"last3 tau={l['tau_p']} {l['kwh_year']*W:6.2f} kWh G={100*l['G']:.2f}% redir={l['redirected']}"
                print(f"   margin {row['frac']:.1f} hold {row['hold']:4.0f}s | constant K={c['k']} {c['kwh_year']*W:6.2f} kWh G={100*c['G']:.2f}% redir={c['redirected']} sw/day={c['switches_per_day']:.1f} | " + ls)
        elif r["task"] == "daily":
            print(f"\n== {r['carpark']} day by day")
            for k, v in r["runs"].items():
                print(f"   {k:9s} {v['kwh_year']*W:6.2f} kWh G={100*v['G']:.2f}% | days<99%: {v['days_below_99']}/{v['days']}  worst {100*v['worst_day_G']:.2f}%"
                      f"  busiest day #{v['busiest_day']} ({v['busiest_day_n']} drivers) G={100*v['busiest_day_G']:.2f}%  redir={v['redirected']}")
        else:
            print(f"\n== {r['carpark']} relight {r['d']:.0f} s: " + "  ".join(f"{k} {100*v['point']:+.2f}% [{100*v['ci'][0]:+.2f}, {100*v['ci'][1]:+.2f}]" for k, v in r["paired"].items()))
            print("   " + "  ".join(f"{k}: {v['kwh_year']*W:.2f} kWh G={100*v['G']:.2f}% redir={v['redirected']}" for k, v in r["runs"].items() if v))
