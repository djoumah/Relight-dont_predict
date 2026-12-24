"""Continuous-time replay (seconds) of the same car park, for rules that act between epochs.

Same model as sim.py (5 x 190, sign, G, S), with:
- arrival instants inside the minute: offsets of the logged entries of that minute when the
  barrier log has seconds (April-September 2019), uniform otherwise;
- optional travel time T between the sign (barrier) and the space; the sign is driven by the
  space sensors only: it shows the floor with the most green LEDs and cannot see the ramp;
- exact energy: an LED counts until the instant it is taken (no minute rounding);
- policies:
  LIT   batched target theta[k] every DELTA s (PAT, fixed reserve, oracle), deferred activation;
  STOCK target stock s[k] set every DELTA s, and each taken LED relit on its floor d seconds
        later by the floor gateway (the reviewer's local reserve when s is constant, predictive
        replenishment when s follows the forecast).
  alloc 'spread' spreads LEDs over floors in proportion to free spaces (paper), 'one' puts the
  whole target on the floor with the most free spaces.
"""
import heapq
import numpy as np

DAY = 86400


class SessionsCT:
    def __init__(self, npz, mode="entrylog", seed=0):
        d = np.load(npz)
        arr_min = d["arr"].astype(np.int64)
        dur = d["dur"].astype(np.int64)
        ent = np.sort(d["ent_sec"].astype(np.int64))
        rng = np.random.default_rng(seed)
        off = rng.uniform(0, 60, len(arr_min))
        if mode == "entrylog":
            # entries logged with seconds: use their offsets inside each minute
            APR1 = 182 * DAY  # the April-September file logs seconds
            ent_s = ent[ent >= APR1]
            # minutes where the log has seconds (April-September file)
            emin = ent_s // 60
            order = np.argsort(arr_min, kind="stable")
            am = arr_min[order]
            # group both by minute
            u_e, start_e, cnt_e = np.unique(emin, return_index=True, return_counts=True)
            pos = np.searchsorted(u_e, am)
            ok = (pos < len(u_e)) & (u_e[np.minimum(pos, len(u_e) - 1)] == am)
            # rank of each arrival inside its minute
            first = np.r_[True, am[1:] != am[:-1]]
            grp = np.cumsum(first) - 1
            gstart = np.flatnonzero(first)
            rank = np.arange(len(am)) - gstart[grp]
            cnt_g = np.diff(np.r_[gstart, len(am)])
            o2 = off[order].copy()
            for j in np.flatnonzero(ok):
                p = pos[j]
                n_here = cnt_g[grp[j]]
                if cnt_e[p] >= n_here:
                    pick = int(rank[j] * cnt_e[p] / n_here)
                    o2[j] = ent_s[start_e[p] + pick] % 60 + rng.uniform(0, 1)
                elif rank[j] < cnt_e[p]:
                    o2[j] = ent_s[start_e[p] + rank[j]] % 60 + rng.uniform(0, 1)
            off[order] = o2
            self.share_logged = float(ok.mean())
        self.arr = arr_min * 60 + off
        self.dep = self.arr + 60 * dur
        self.arr_min = arr_min


def _alloc(K, free, mode):
    F = len(free)
    Phi = sum(free)
    if K <= 0 or Phi <= 0:
        return [0] * F
    K = min(K, Phi)
    if mode == "one":
        out = [0] * F
        order = sorted(range(F), key=lambda f: (-free[f], f))
        rest = K
        for f in order:
            take = min(rest, free[f]); out[f] = take; rest -= take
            if rest == 0:
                break
        return out
    quota = [K * fr / Phi for fr in free]
    base = [int(q) for q in quota]
    rem = K - sum(base)
    for f in sorted(range(F), key=lambda f: -(quota[f] - base[f]))[:rem]:
        base[f] += 1
    return base


def run_ct(S, start_s, end_s, policy, target, T=0.0, d=4.0, alloc="spread", F=5, N=190,
           delta=300, warm=2 * DAY, power=5.0, night=None, safe=False, hold=300.0, margin=40,
           daily=False, comply=1.0, seed=0, sat=0):
    """target: array of per-epoch values (theta for LIT, stock for STOCK), indexed from start_s."""
    s0 = start_s - warm
    arr, dep = S.arr, S.dep
    Ns = [N] * F if isinstance(N, int) else list(N)
    F = len(Ns)
    sel = np.where((arr >= s0) & (arr < end_s))[0]
    present = np.where((arr < s0) & (dep > s0))[0]
    occ = [0] * F
    floor_of = {}
    for j, i in enumerate(present):
        floor_of[int(i)] = j % F; occ[j % F] += 1
    # pre-sorted event list: (time, prio, type, idx)
    ev_t = []
    ENTER, PARK, DEPART, EPOCH = 3, 4, 0, 1
    a = arr[sel]
    p = a + T
    dd = np.maximum(dep[sel], p + 60.0)
    keep_dep = dd < end_s
    pres_dep = dep[present]
    epochs = np.arange(s0, end_s, delta, dtype=float)
    times = np.concatenate([a, p, dd[keep_dep], pres_dep[pres_dep < end_s], epochs])
    prio = np.concatenate([np.full(len(a), ENTER), np.full(len(p), PARK), np.full(keep_dep.sum(), DEPART),
                           np.full((pres_dep < end_s).sum(), DEPART), np.full(len(epochs), EPOCH)])
    idx = np.concatenate([sel, sel, sel[keep_dep], present[pres_dep < end_s], np.arange(len(epochs))])
    order = np.lexsort((prio, times))
    times, prio, idx = times[order].tolist(), prio[order].tolist(), idx[order].tolist()

    lit = [0] * F
    deficit = 0
    relights = []  # heap of (time, floor)
    dest = {}
    tgt = [0] * F
    last_sent = [-1e18] * F
    active = None
    n_switch = 0
    cur_val = 0
    MARG = list(margin) if isinstance(margin, (list, tuple)) else [margin] * F
    n_days = int(round((end_s - start_s) / DAY))
    led_d = np.zeros(n_days); g_d = np.zeros(n_days); n_d = np.zeros(n_days)
    rng = np.random.default_rng(seed)
    ignore = {}

    def saturate():
        # few spaces left in the whole car park: light every free space (cheap, and nobody is left unguided)
        for g in range(F):
            lit[g] = Ns[g] - occ[g]
            tgt[g] = lit[g]
    n_g = n_u = 0
    n_redir = 0  # drivers whose level was full on arrival (sent on to the emptiest level, counted unguided)
    s_sum = 0.0
    led_s = 0.0
    last = float(s0)
    night_g = night_n = 0
    ne = len(times)
    i = 0
    while i < ne or relights:
        # next event: relight heap vs pre-sorted list (relight priority 2)
        if relights and (i >= ne or relights[0][0] < times[i] or (relights[0][0] == times[i] and prio[i] > 2)):
            t, f = heapq.heappop(relights)
            typ = 2
        else:
            t, typ, v = times[i], prio[i], idx[i]
            i += 1
        if t >= end_s:
            break
        if t > last:
            if t > start_s:
                seg = sum(lit) * (t - max(last, start_s))
                led_s += seg
                dd_i = int((max(last, start_s) - start_s) // DAY)
                if 0 <= dd_i < n_days:
                    led_d[dd_i] += seg
            last = t
        if typ == DEPART:
            f = floor_of.pop(v, None)
            if f is None:
                continue
            occ[f] -= 1
            if sat and alloc == "sticky" and sum(Ns[g] - occ[g] for g in range(F)) < sat:
                saturate()
            if policy == "LIT" and deficit > 0:
                lit[f] += 1; deficit -= 1
        elif typ == EPOCH:
            k = int((t - start_s) // delta)
            val = int(target[k]) if 0 <= k < len(target) else int(target[0])
            free = [Ns[g] - occ[g] for g in range(F)]
            if night is not None and (t % DAY) < 6 * 3600:
                val = max(val, night)
            K = min(val, sum(free))
            if policy == "LIT":
                deficit = val - K
            if not safe:
                lit = _alloc(K, free, alloc)
                tgt = list(lit)
                if policy == "STOCK":
                    relights = []
            elif alloc == "sticky" and sat and sum(free) < sat:
                cur_val = K
                saturate()
            elif alloc == "sticky":
                cur_val = K
                if active is None or free[active] < MARG[active]:
                    new_active = max(range(F), key=lambda g: (free[g], -g))
                    if new_active != active:
                        n_switch += 1
                    active = new_active
                new = [0] * F
                new[active] = min(K, free[active])
                for f in range(F):
                    if f != active and t - last_sent[f] <= hold:
                        new[f] = max(new[f], tgt[f])
                tgt = new
                for f in range(F):
                    if lit[f] < tgt[f]:
                        lit[f] = min(tgt[f], free[f])
                    elif lit[f] > tgt[f] and t - last_sent[f] > hold:
                        lit[f] = tgt[f]
            else:
                # never switch off an LED on a floor the sign used within `hold` seconds:
                # raise to target at once, lower only where no driver can be on the ramp
                tgt = _alloc(K, free, alloc)
                for f in range(F):
                    if lit[f] < tgt[f]:
                        lit[f] = min(tgt[f], free[f])
                    elif lit[f] > tgt[f] and t - last_sent[f] > hold:
                        lit[f] = tgt[f]
        elif typ == 2:  # relight on floor f
            free_f = Ns[f] - occ[f]
            if safe and lit[f] >= tgt[f]:
                continue
            if free_f - lit[f] > 0:
                lit[f] += 1
            else:
                free = [Ns[g] - occ[g] for g in range(F)]
                g = max(range(F), key=lambda h: (free[h] - lit[h], -h))
                if free[g] - lit[g] > 0:
                    lit[g] += 1
        elif typ == ENTER:
            free = [Ns[g] - occ[g] for g in range(F)]
            if comply < 1.0 and rng.random() > comply:
                f = max(range(F), key=lambda g: (free[g], -g))
                ignore[v] = True
            elif alloc == "sticky" and active is not None and lit[active] > 0:
                f = active
            else:
                f = max(range(F), key=lambda g: (lit[g], free[g], -g))
            dest[v] = f
            last_sent[f] = t
            if T == 0:
                pass
        elif typ == PARK:
            f = dest.pop(v)
            free_f = Ns[f] - occ[f]
            redirected = False
            if free_f == 0:
                redirected = True
                if t - T >= start_s:
                    n_redir += 1
                free = [Ns[g] - occ[g] for g in range(F)]
                f = max(range(F), key=lambda g: (free[g], -g))
                free_f = free[f]
                if free_f == 0:
                    continue
            ev_time = t - T
            in_eval = ev_time >= start_s
            day_i = int((ev_time - start_s) // DAY)
            if ignore.pop(v, False) or redirected:
                # a driver who ignores the sign, or whose level was full on arrival, takes any free space unaided
                if lit[f] > 0 and rng.random() < lit[f] / max(free_f, 1):
                    lit[f] -= 1
                    if policy == "STOCK":
                        heapq.heappush(relights, (t + d, f))
                if in_eval:
                    n_u += 1; s_sum += (Ns[f] + 1) / (free_f + 1)
                    if 0 <= day_i < n_days:
                        n_d[day_i] += 1
                occ[f] += 1
                floor_of[v] = f
                continue
            if lit[f] > 0:
                lit[f] -= 1
                if policy == "STOCK":
                    heapq.heappush(relights, (t + d, f))
                if in_eval:
                    n_g += 1; s_sum += 1.0
                    if 0 <= day_i < n_days:
                        g_d[day_i] += 1; n_d[day_i] += 1
                    if (ev_time % DAY) < 6 * 3600:
                        night_g += 1; night_n += 1
            else:
                if in_eval:
                    n_u += 1; s_sum += (Ns[f] + 1) / (free_f + 1)
                    if 0 <= day_i < n_days:
                        n_d[day_i] += 1
                    if (ev_time % DAY) < 6 * 3600:
                        night_n += 1
            occ[f] += 1
            floor_of[v] = f
            if sat and alloc == "sticky" and sum(Ns[g] - occ[g] for g in range(F)) < sat:
                saturate()
            elif alloc == "sticky" and f == active and Ns[f] - occ[f] < MARG[f]:
                free = [Ns[g] - occ[g] for g in range(F)]
                new_active = max(range(F), key=lambda g: (free[g], -g))
                if new_active != active:
                    n_switch += 1
                    tgt[new_active] = max(tgt[new_active], min(cur_val, free[new_active]))
                    lit[new_active] = max(lit[new_active], min(cur_val, free[new_active]))
                    active = new_active
    if last < end_s:
        led_s += sum(lit) * (end_s - max(last, start_s))
    days = (end_s - start_s) / DAY
    n = n_g + n_u
    kwh = led_s * power / 3600 / 1000
    extra = dict(kwh_day=(led_d * power / 3600 / 1000).tolist(), g_day=g_d.tolist(), n_day=n_d.tolist()) if daily else {}
    return dict(**extra, kwh_year=kwh * 365 / days, G=n_g / n, S=s_sum / n, n=n, unguided=n_u, switches_per_day=n_switch / ((end_s - s0) / DAY),
                night_G=night_g / night_n if night_n else float("nan"), redirected=n_redir)
