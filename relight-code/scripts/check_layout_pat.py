"""Batched predictive threshold (LSTM, tau 0.95) at Grand Arcade, 2 min travel: 5 x 190 against the 9 real
levels, and timing of single strategy runs (constant reserve, last three counts) for the Implementation paragraph."""
import sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
from sim import TEST
from sim_ct import SessionsCT, run_ct
from forecast import calibrate, thresholds
R = np.load(sys.argv[3]); A = R["A"]
f = np.load(sys.argv[4])["f"].astype(float)
t0 = time.time(); S = SessionsCT(sys.argv[2], mode="entrylog", seed=1); print(f"load {time.time()-t0:.1f} s")
q, _ = calibrate(f, A, 0.95); th = thresholds(f, q)
k0, k1 = TEST[0] // 5, TEST[1] // 5
for name, N, F in [("5x190", 190, 5), ("9 real levels", [101, 98, 95, 45, 89, 162, 144, 106, 109], 9)]:
    t0 = time.time()
    r = run_ct(S, TEST[0] * 60, TEST[1] * 60, "LIT", th[k0:k1], T=120.0, N=N, F=F)
    print(f"PAT+LSTM T=120 {name:14s} {r['kwh_year']*0.14:.3f} kWh/yr at 0.7 W  G={100*r['G']:.4f}%   ({time.time()-t0:.1f} s)")
