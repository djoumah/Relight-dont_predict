"""Time one replay of the constant reserve (sticky sign) over the Grand Arcade test period."""
import sys, time, math
sys.path.insert(0, sys.argv[1])
import numpy as np
from sim import TEST
from sim_ct import SessionsCT, run_ct
N = [101, 98, 95, 45, 89, 162, 144, 106, 109]
S = SessionsCT(sys.argv[2], mode="entrylog", seed=1)
marg = [max(4, math.ceil(0.2 * n)) for n in N]
k0, k1 = TEST[0] // 5, TEST[1] // 5
for K in [3, 23]:
    t0 = time.time()
    r = run_ct(S, TEST[0] * 60, TEST[1] * 60, "STOCK", np.full(k1 - k0, K), T=120.0, d=4.0, N=N, F=9, alloc="sticky", safe=True, margin=marg)
    print(f"K={K}: {r['kwh_year']*0.14:.3f} kWh/yr  G={100*r['G']:.3f}%  ({time.time()-t0:.1f} s)")
