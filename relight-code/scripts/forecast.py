"""Ridge forecaster of 5-minute arrivals, Mondrian split-conformal calibration and
what-if choice of tau, rebuilt from Sections IV-B, IV-C, V-D of the paper."""
import numpy as np
import pandas as pd
from sim import Sessions, TRAIN, VALID, TEST, run

DELTA = 5
T0 = pd.Timestamp("2018-10-01")
BANK = {"2018-12-25", "2018-12-26", "2019-01-01", "2019-04-19", "2019-04-22",
        "2019-05-06", "2019-05-27", "2019-08-26"}
# Cambridgeshire school holidays 2018-19 (approximate published calendar)
SCHOOL = [("2018-10-22", "2018-10-26"), ("2018-12-20", "2019-01-03"), ("2019-02-18", "2019-02-22"),
          ("2019-04-08", "2019-04-22"), ("2019-05-27", "2019-05-31"), ("2019-07-24", "2019-09-04")]


def calendar(n_int):
    idx = T0 + pd.to_timedelta(np.arange(n_int) * DELTA, unit="min")
    day = idx.normalize()
    dstr = day.strftime("%Y-%m-%d")
    bank = np.isin(dstr, list(BANK))
    dow = np.where(bank, 6, idx.dayofweek)  # bank holidays behave as Sundays
    school = np.zeros(n_int, bool)
    for a, b in SCHOOL:
        school |= (day >= pd.Timestamp(a)) & (day <= pd.Timestamp(b))
    xmas_start, xmas_end = pd.Timestamp("2018-11-15"), pd.Timestamp("2018-12-24")
    xm = ((day - xmas_start) / (xmas_end - xmas_start)).to_numpy(dtype=float)
    xm = np.where((day >= xmas_start) & (day <= xmas_end), xm, 0.0)
    slot = ((idx.hour * 60 + idx.minute) // DELTA).to_numpy()
    return dow.astype(int), slot, school, bank, xm


def build(S, horizon_end=TEST[1]):
    n_int = horizon_end // DELTA
    A = np.bincount(S.arr[S.arr < horizon_end] // DELTA, minlength=n_int).astype(float)
    dow, slot, school, bank, xm = calendar(n_int)
    tr = slice(TRAIN[0] // DELTA, TRAIN[1] // DELTA)
    prof = np.zeros((7, 288))
    for d in range(7):
        for s in range(288):
            pass
    key = dow * 288 + slot
    sums = np.bincount(key[tr], weights=A[tr], minlength=7 * 288)
    cnts = np.bincount(key[tr], minlength=7 * 288)
    prof = sums / np.maximum(cnts, 1)
    H = prof[key]
    def lag(x, l):
        y = np.empty_like(x); y[:l] = x[0]; y[l:] = x[:-l]; return y
    feats = [lag(A, l) for l in range(1, 7)]
    feats += [H, lag(H, 1), lag(A, 288), lag(A, 2016)]
    dev = sum(lag(A, l) - lag(H, l) for l in range(1, 13)) / 12
    feats += [dev, np.sin(2 * np.pi * slot / 288), np.cos(2 * np.pi * slot / 288), xm, school.astype(float), bank.astype(float)]
    feats += [(dow == d).astype(float) for d in range(7)]
    X = np.column_stack(feats)
    return A, X, H


def fit_ridge(X, A, lam=10.0):
    tr = slice(TRAIN[0] // DELTA + 2016, TRAIN[1] // DELTA)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - mu) / sd
    Zt = np.column_stack([Z[tr], np.ones(Z[tr].shape[0])])
    w = np.linalg.solve(Zt.T @ Zt + lam * np.diag(np.r_[np.ones(Z.shape[1]), 0.0]), Zt.T @ A[tr])
    pred = np.column_stack([Z, np.ones(len(Z))]) @ w
    return np.maximum(pred, 0.0)


EDGES = np.array([0.5, 1, 2, 3, 5, 7, 10, 14, 19, 25])  # 11 bins of forecast level


def calibrate(pred, A, tau):
    va = slice(VALID[0] // DELTA, VALID[1] // DELTA)
    e = A[va] - pred[va]
    b = np.digitize(pred[va], EDGES)
    q = np.zeros(len(EDGES) + 1)
    sizes = []
    for j in range(len(EDGES) + 1):
        r = np.sort(e[b == j])
        n = len(r)
        sizes.append(n)
        if n == 0:
            q[j] = q[j - 1] if j else 0.0
        elif n < tau / (1 - tau):
            q[j] = r[-1]
        else:
            q[j] = r[int(np.ceil((n + 1) * tau)) - 1]
    return q, sizes


def thresholds(pred, q):
    return np.ceil(np.maximum(pred + q[np.digitize(pred, EDGES)], 0.0) - 1e-9).astype(int)


TAUS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99, 0.995, 0.999]


def choose_tau(S, pred, A, target=0.99, delta=DELTA):
    rows = []
    for tau in TAUS:
        q, _ = calibrate(pred, A, tau)
        th = thresholds(pred, q)
        k0, k1 = VALID[0] // DELTA, VALID[1] // DELTA
        r = run(S, VALID[0], VALID[1], "LIT", theta=th[k0:k1])
        rows.append((tau, r["kwh_year"], r["G"]))
        if r["G"] >= target:
            return tau, rows
    return TAUS[-1], rows
