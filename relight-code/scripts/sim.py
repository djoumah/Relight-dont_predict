"""Minute-resolution replay of the paper's model (Section III), rebuilt from the text.

Conventions taken from the paper:
- time in minutes; the twin decides every DELTA minutes at t_k = k*DELTA;
- interval k holds the arrivals stamped t_k .. t_k+DELTA-1;
- an LED taken during minute m is counted lit for the minutes before m
  (energy of minute t = LEDs lit at the end of minute t);
- 5 floors of 190 spaces; departures of minute t happen before its arrivals;
- the sign sends a driver to the floor with the most lit spaces (PAT family),
  the floor with the most free spaces (balanced rules), or the lowest floor
  with a free space (floor after floor);
- an unguided driver inspects (N+1)/(free+1) spaces, a guided one 1.
"""
import numpy as np

MIN_PER_DAY = 1440


def day_index(date_str):
    import pandas as pd
    return int((pd.Timestamp(date_str) - pd.Timestamp("2018-10-01")).total_seconds() // 60)


TRAIN = (day_index("2018-10-01"), day_index("2019-03-04"))
VALID = (day_index("2019-03-04"), day_index("2019-04-29"))
TEST = (day_index("2019-04-29"), day_index("2019-09-30"))


class Sessions:
    def __init__(self, npz):
        d = np.load(npz)
        self.arr = d["arr"].astype(np.int64)
        self.dep = d["dep"].astype(np.int64)

    def arrivals_per_interval(self, start, end, delta=5):
        m = (self.arr >= start) & (self.arr < end)
        return np.bincount((self.arr[m] - start) // delta, minlength=(end - start) // delta)


def run(S, start, end, kind, F=5, N=190, delta=5, warm=2 * MIN_PER_DAY,
        theta=None, thr=0.5, L=2, power=5.0, night_floor=False):
    """kind: 'TR', 'MN', 'FT' (balanced threshold), 'FTS' (threshold, floor after floor),
    'LIT' (epoch target theta[k], used by PAT, fixed reserve and oracle), 'ED' (event-driven)."""
    s0 = start - warm
    arr, dep = S.arr, S.dep
    Ns = [N] * F if isinstance(N, int) else list(N)
    F = len(Ns)
    C = sum(Ns)
    # vehicles present at s0: placed evenly
    present = np.where((arr < s0) & (dep > s0))[0]
    occ = [0] * F
    floor_of = {}
    for j, i in enumerate(present):
        f = j % F
        floor_of[int(i)] = f
        occ[f] += 1
    sel = np.where((arr >= s0) & (arr < end))[0]
    sel = sel[np.argsort(arr[sel], kind="stable")]
    a_min = arr[sel]
    # departures of vehicles present or arriving in the window, inside the window
    cand = np.concatenate([present, sel])
    dmask = (dep[cand] >= s0) & (dep[cand] < end)
    dsel = cand[dmask]
    dsel = dsel[np.argsort(dep[dsel], kind="stable")]
    d_min = dep[dsel]

    lit = [0] * F
    deficit = 0
    n_g = n_u = 0
    s_sum = 0.0
    e_ledmin = 0.0
    imb_sum = 0.0
    imb_n = 0
    band_g = np.zeros(4)
    band_n = np.zeros(4)
    ia = idp = 0
    na, nd = len(sel), len(dsel)
    for t in range(s0, end):
        # 1. departures
        while idp < nd and d_min[idp] == t:
            i = int(dsel[idp]); idp += 1
            f = floor_of.pop(i, None)
            if f is None:
                continue
            occ[f] -= 1
            if kind == "LIT" and deficit > 0:
                lit[f] += 1
                deficit -= 1
        # 2. epoch
        if kind == "LIT" and (t - s0) % delta == 0:
            k = (t - start) // delta
            th = int(theta[k]) if 0 <= k < len(theta) else int(theta[0]) if k < 0 else 0
            free = [Ns[f] - occ[f] for f in range(F)]
            Phi = sum(free)
            K = min(th, Phi)
            deficit = th - K
            if K > 0:
                quota = [K * fr / Phi for fr in free]
                base = [int(q) for q in quota]
                rem = K - sum(base)
                order = sorted(range(F), key=lambda f: -(quota[f] - base[f]))
                for f in order[:rem]:
                    base[f] += 1
                lit = base
            else:
                lit = [0] * F
            if night_floor and ((t % MIN_PER_DAY) < 360):
                for f in range(F):
                    if lit[f] < 1 and occ[f] < Ns[f]:
                        lit[f] = 1
        # 3. arrivals
        in_eval = t >= start
        Ot = sum(occ)
        while ia < na and a_min[ia] == t:
            i = int(sel[ia]); ia += 1
            free = [Ns[g] - occ[g] for g in range(F)]
            if kind == "LIT":
                f = max(range(F), key=lambda g: (lit[g], free[g], -g))
            elif kind == "FTS":
                f = next((g for g in range(F) if free[g] > 0), None)
            else:  # TR, MN, FT, ED: balanced
                f = max(range(F), key=lambda g: (free[g], -g))
            if f is None or free[f] == 0:
                f = max(range(F), key=lambda g: (free[g], -g))
                if free[f] == 0:
                    continue  # car park full (never happens on the Grand Arcade)
            if kind in ("TR", "MN", "ED"):
                guided = True
            elif kind in ("FT", "FTS"):
                guided = occ[f] >= thr * Ns[f]
            else:
                guided = lit[f] > 0
                if guided:
                    lit[f] -= 1
            if in_eval:
                b = 0 if Ot < 0.5 * C else 1 if Ot < 0.75 * C else 2 if Ot < 0.9 * C else 3
                band_n[b] += 1
                if guided:
                    n_g += 1; s_sum += 1.0; band_g[b] += 1
                else:
                    n_u += 1; s_sum += (Ns[f] + 1) / (free[f] + 1)
            occ[f] += 1
            floor_of[i] = f
        # 4. energy of minute t (end of minute)
        if in_eval:
            if kind == "TR":
                e_ledmin += C
            elif kind == "MN":
                e_ledmin += C - sum(occ)
            elif kind in ("FT", "FTS"):
                e_ledmin += sum(Ns[f] - occ[f] for f in range(F) if occ[f] >= thr * Ns[f])
            elif kind == "LIT":
                e_ledmin += sum(lit)
            Ot = sum(occ)
            if Ot >= 0.25 * C:
                rel = [occ[f] / Ns[f] for f in range(F)]
                imb_sum += (max(rel) - min(rel)) * 100
                imb_n += 1
    days = (end - start) / MIN_PER_DAY
    n = n_g + n_u
    if kind == "ED":
        e_ledmin = n * L
    e_kwh = e_ledmin * power / 60 / 1000
    return dict(kind=kind, kwh_year=e_kwh * 365 / days, G=n_g / n if n else float("nan"),
                S=s_sum / n if n else float("nan"), I=imb_sum / imb_n if imb_n else float("nan"),
                n=n, unguided=n_u, band_G=(band_g / np.maximum(band_n, 1)).tolist(), band_n=band_n.tolist())
