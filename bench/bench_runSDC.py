#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Benchmark: :meth:`DahlquistIMEX.runSDC` vs :meth:`DahlquistIMEX.runSDC_2`.

Both run the same IMEX SDC sweeps on lower-triangular preconditioners
(MIN-SR-S implicit / PIC explicit, with Stiller's diagonal theta term), but
`runSDC` builds and inverts (or solves) the full sweep matrix per mode while
`runSDC_2` does a forward substitution over the nodes (no inverse).  This
script measures the wall-clock time of one time-step for increasing sizes of
the `lamI` / `lamE` vectors (number of trajectories solved in parallel),
checks that both give the same result, prints a table and writes a CSV next
to this script.

Run from the qmint root:  python bench/bench_runSDC.py
"""
import os
import time

import numpy as np

from qmat import Q_GENERATORS, QDELTA_GENERATORS
from qmint.steppers.dahlquist import DahlquistIMEX

CONFIGS = [(4, 4), (8, 8)]   # (nNodes, nSweeps) configurations to benchmark
NSTEPS = 1                    # number of time-steps per run
SIZES = [100, 1_000, 10_000, 50_000]   # sizes of the lamI/lamE vectors
REPEATS = 5                   # timed repetitions (average is kept)


def runOnce(method, stepper, coll, qDeltaI, qDeltaE, nSweeps, theta, weights):
    return getattr(stepper, method)(
        coll.Q, weights, qDeltaI, qDeltaE, nSweeps,
        theta=theta, init="copy", sPredictor=1, sCorrector=1)


rng = np.random.default_rng(0)
rows = []

for nNodes, nSweeps in CONFIGS:
    coll = Q_GENERATORS["Collocation"](nNodes=nNodes, nodeType="LEGENDRE",
                                        quadType="RADAU-RIGHT")
    sweeps = [k+1 for k in range(nSweeps)]
    qDeltaI = QDELTA_GENERATORS["MIN-SR-S"](qGen=coll).genCoeffs(k=sweeps)
    qDeltaE = QDELTA_GENERATORS["PIC"](qGen=coll).genCoeffs(k=sweeps)
    theta = np.diagonal(qDeltaI[0])   # Stiller: theta_m = Delta t_m
    weights = coll.weights

    print(f"runSDC vs runSDC_2 | nNodes={nNodes}, nSweeps={nSweeps}, "
          f"nSteps={NSTEPS}, implSweep=MIN-SR-S, explSweep=PIC, theta=diag")
    print(f"{'size':>8} | {'runSDC [s]':>12} | {'runSDC_2 [s]':>12} | "
          f"{'speedup':>8} | {'max|diff|':>10}")
    print("-" * 66)

    for n in SIZES:
        lamI = -rng.random(n)*2              # diffusion-like (negative real)
        lamE = 1j*rng.standard_normal(n)*2   # advection-like (imaginary)
        stepper = DahlquistIMEX(lamI, lamE, 1, tEnd=1, nSteps=NSTEPS)

        times = {}
        sols = {}
        for method in ["runSDC", "runSDC_2"]:
            # warmup
            runOnce(method, stepper, coll, qDeltaI, qDeltaE, nSweeps,
                    theta, weights)
            tSum = 0.0
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                sols[method] = runOnce(method, stepper, coll, qDeltaI,
                                       qDeltaE, nSweeps, theta, weights)
                tSum += time.perf_counter() - t0
            times[method] = tSum/REPEATS   # average over the repeated runs

        diff = np.max(np.abs(sols["runSDC"] - sols["runSDC_2"]))
        speedup = times["runSDC"]/times["runSDC_2"]
        print(f"{n:>8} | {times['runSDC']:>12.4f} | {times['runSDC_2']:>12.4f} | "
              f"{speedup:>7.2f}x | {diff:>10.2e}")
        rows.append((nNodes, nSweeps, n, times["runSDC"], times["runSDC_2"],
                     speedup, diff))
    print()

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "bench_runSDC.csv")
with open(out, "w") as f:
    f.write("nNodes,nSweeps,size,runSDC_s,runSDC_2_s,speedup,max_abs_diff\n")
    for nNodes, nSweeps, n, t1, t2, sp, diff in rows:
        f.write(f"{nNodes},{nSweeps},{n},{t1:.6f},{t2:.6f},{sp:.4f},{diff:.3e}\n")
print(f"CSV written to {out}")
