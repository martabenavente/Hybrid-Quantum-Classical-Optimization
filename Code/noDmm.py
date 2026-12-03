import json
import os
import time
import numpy as np
from checkFixing import ground_x
from noisyEmulator import cases
from solveQUBO import linear_correction, register_for, run_on_register
from weightPrecision import served

OUT = os.path.join("results", "no_dmm.json")
VARIANTS = ["dmm_2pass", "dmm_1pass", "no_dmm"]
LABEL = {"dmm_2pass": "DMM, two passes (pipeline)", "dmm_1pass": "DMM, one pass", "no_dmm": "No DMM"}
TOL = 1e-6


def configs():
    import qoolqit
    from qubosolver import QuantumSolvingConfig
    return QuantumSolvingConfig(device=qoolqit.AnalogDeviceWithDMM()), QuantumSolvingConfig(device=qoolqit.AnalogDevice())


def run_variant(v, Qr, reg, U, var, cfg_dmm, cfg_real):
    E = lambda X: np.einsum("si,ij,sj->s", X, Qr, X)
    n_runs = 2 if Qr.shape[0] >= 6 else 1
    runs = []
    if v == "dmm_2pass":
        X1, c1, _ = run_on_register(np.diag(Qr), Qr, reg, var, cfg_dmm, dmm=True)
        runs.append((X1, c1))
        if n_runs == 2:
            D = linear_correction(Qr, U, X1[int(np.argmin(E(X1)))])
            runs.append(run_on_register(D, Qr, reg, var, cfg_dmm, dmm=True)[:2])
    else:
        cfg, dmm = (cfg_dmm, True) if v == "dmm_1pass" else (cfg_real, False)
        for _ in range(n_runs):
            runs.append(run_on_register(np.diag(Qr), Qr, reg, var, cfg, dmm=dmm)[:2])
    pooled = {}
    for X, c in runs:
        for x, k in zip(X, c):
            pooled[tuple(x.astype(int))] = pooled.get(tuple(x.astype(int)), 0) + int(k)
    return np.array(list(pooled), dtype=float), np.array(list(pooled.values()))


def solve_case(c, cfg_dmm, cfg_real):
    Qr = c["Qr"]
    xs = ground_x(Qr)
    e_star = float(xs @ Qr @ xs)
    reg, U, var = register_for(Qr, cfg_real)
    row = {"index": c["index"], "atoms": c["atoms"], "v_exact": float(c["v_exact"]), "variants": {}}
    loss = lambda v: max(0.0, (c["v_exact"] - v) / c["v_exact"]) if c["v_exact"] > 0 else 0.0
    for v in VARIANTS:
        t0 = time.perf_counter()
        X, counts = run_variant(v, Qr, reg, U, var, cfg_dmm, cfg_real)
        En = np.einsum("si,ij,sj->s", X, Qr, X)
        on = En <= e_star + TOL
        v_best = max(served(c["G"], c["w"], c["C"], c["dp"], x)[1] for x in X)
        v_low = served(c["G"], c["w"], c["C"], c["dp"], X[int(np.argmin(En))])[1]
        row["variants"][v] = {"found": bool(on.any()), "p_opt": float(counts[on].sum() / counts.sum()),
                              "gap": float(En.min() - e_star), "loss_best_pruned": float(loss(v_best)),
                              "loss_lowest_energy": float(loss(v_low)), "shots": int(counts.sum()),
                              "distinct": int(len(X)), "time_s": time.perf_counter() - t0}
    return row


def summarise(rows):
    print(f"\n{len(rows)} problems, same register per problem")
    print("  variant                       found best   shots on it (median)   value lost: best pruned shot   "
          "lowest-energy shot only")
    out = {}
    for v in VARIANTS:
        R = [r["variants"][v] for r in rows]
        out[v] = {"found": float(np.mean([r["found"] for r in R])),
                  "p_opt_median": float(np.median([r["p_opt"] for r in R])),
                  "loss_best_pruned": float(np.mean([r["loss_best_pruned"] for r in R])),
                  "loss_lowest_energy": float(np.mean([r["loss_lowest_energy"] for r in R]))}
        o = out[v]
        print(f"  {LABEL[v]:28s}   {o['found']:6.0%}        {o['p_opt_median']:6.0%}                "
              f"{100 * o['loss_best_pruned']:6.2f}%                       {100 * o['loss_lowest_energy']:6.2f}%")
    print("  by size (found best / shots on it / value lost with the lowest-energy shot only):")
    for lo, hi in [(2, 4), (5, 8), (9, 12)]:
        R0 = [r for r in rows if lo <= r["atoms"] <= hi]
        line = f"    {lo:2d}-{hi:<2d} atoms ({len(R0):3d}):"
        for v in VARIANTS:
            R = [r["variants"][v] for r in R0]
            line += (f"   {v} {np.mean([r['found'] for r in R]):4.0%}/{np.median([r['p_opt'] for r in R]):3.0%}"
                     f"/{100 * np.mean([r['loss_lowest_energy'] for r in R]):.1f}%")
        print(line)
    return out


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from finalStats import INK2, SURFACE
    colors = {"dmm_2pass": "#2a78d6", "dmm_1pass": "#eb6834", "no_dmm": "#1baf7a"}
    bands = [(2, 4), (5, 8), (9, 12)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    w = 0.25
    for j, v in enumerate(VARIANTS):
        y = [np.median([r["variants"][v]["p_opt"] for r in rows if lo <= r["atoms"] <= hi]) for lo, hi in bands]
        ax.bar(np.arange(len(bands)) + (j - 1) * (w + 0.02), y, w, color=colors[v], label=LABEL[v], zorder=3)
    ax.set_xticks(range(len(bands)), [f"{lo}-{hi} atoms\n(n={sum(lo <= r['atoms'] <= hi for r in rows)})"
                                      for lo, hi in bands])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Shots on the best answer (median)")
    ax.set_title("With and without DMM (same register per problem)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join("results", "no_dmm.png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    C = cases()
    cfg_dmm, cfg_real = configs()
    done = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {r["index"]: r for r in json.load(f)["rows"]}
    t0 = time.perf_counter()
    for i, c in enumerate(C):
        if c["index"] in done:
            continue
        done[c["index"]] = solve_case(c, cfg_dmm, cfg_real)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump({"rows": list(done.values())}, f)
        print(f"  problem {i + 1}/{len(C)} ({c['atoms']} atoms) done, {time.perf_counter() - t0:.0f} s so far", flush=True)
    rows = list(done.values())
    summary = summarise(rows)
    figure(rows)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "summary": summary}, f)
    print("saved results/no_dmm.json and results/no_dmm.png")
