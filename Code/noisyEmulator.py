import json
import os
import sys
import time
import numpy as np
from buildQUBO import load_qubos, problem_graph
from checkFixing import ground_x
from solveQUBO import linear_correction, register_for, run_on_register
from weightPrecision import QUBO_FILE, best_served, served

OUT = os.path.join("results", "noisy_emulator.json")
RNG = np.random.default_rng(25112026)
MAX_ATOMS = 12
TOL = 1e-6
## Pulser legacy defaults, runs = Monte Carlo runs
SETTINGS = {
    "none": None,
    "readout": dict(state_prep_error=0.005, p_false_pos=0.01, p_false_neg=0.05, runs=15, samples_per_run=5),
    "laser": dict(amp_sigma=0.05, laser_waist=175.0, runs=15, samples_per_run=5),
    "temperature": dict(temperature=50.0, runs=15, samples_per_run=5),
    "dephasing": dict(dephasing_rate=0.05),
    "all": dict(state_prep_error=0.005, p_false_pos=0.01, p_false_neg=0.05, amp_sigma=0.05, laser_waist=175.0,
                temperature=50.0, dephasing_rate=0.05, runs=15, samples_per_run=5),
}


## Dephasing needs a density-matrix simulation (cost ~4x per atom). :(
SETTING_MAX_ATOMS = {"dephasing": 8, "all": 8}


def config_for(setting):
    from qubosolver import QuantumSolvingConfig
    from qubosolver.types.backends import LocalEmulator
    if SETTINGS[setting] is None:
        return QuantumSolvingConfig()
    from pulser import NoiseModel
    from pulser.backend.config import EmulationConfig
    nm = NoiseModel(**SETTINGS[setting])
    return QuantumSolvingConfig(backend=LocalEmulator(emulation_config=EmulationConfig(noise_model=nm)))


def two_pass_on(Qr, reg, U, var, config, min_atoms=6):
    """solve_two_pass on a given register: pooled distinct shots (X), counts."""
    E = lambda X: np.einsum("si,ij,sj->s", X, Qr, X)
    X1, c1, _ = run_on_register(np.diag(Qr), Qr, reg, var, config)
    runs = [(X1, c1)]
    if Qr.shape[0] >= min_atoms:
        X2, c2, _ = run_on_register(linear_correction(Qr, U, X1[int(np.argmin(E(X1)))]), Qr, reg, var, config)
        runs.append((X2, c2))
    pooled = {}
    for X, c in runs:
        for x, k in zip(X, c):
            pooled[tuple(x.astype(int))] = pooled.get(tuple(x.astype(int)), 0) + int(k)
    return np.array(list(pooled), dtype=float), np.array(list(pooled.values()))


def cases():
    out = []
    for i, rec in enumerate(load_qubos(QUBO_FILE)["problems"]):
        G, w, C = problem_graph(rec)
        S0, v0, dp = best_served(G, w, C)
        if dp is None or not (2 <= len(dp["live"]) <= MAX_ATOMS):
            continue
        live = dp["live"]
        Qr = dp["qubo"]["Q"][np.ix_(live, live)] + np.diag(dp["shift"][live])
        out.append({"index": i, "G": G, "w": w, "C": C, "dp": dp, "Qr": Qr, "v_exact": v0, "atoms": len(live)})
    return out


def solve_case(c, settings):
    from qubosolver import QuantumSolvingConfig
    Qr = c["Qr"]
    e_star = float(ground_x(Qr) @ Qr @ ground_x(Qr))
    reg, U, var = register_for(Qr, QuantumSolvingConfig())
    row = {"index": c["index"], "atoms": c["atoms"], "v_exact": float(c["v_exact"]), "settings": {}}
    for s in settings:
        if c["atoms"] > SETTING_MAX_ATOMS.get(s, MAX_ATOMS):
            continue
        t0 = time.perf_counter()
        X, counts = two_pass_on(Qr, reg, U, var, config_for(s))
        ## Monte Carlo noise returns runs x 1000 shots: redraw as many shots as the noiseless run (1000 per pass)
        ## from the noisy distribution, so 'found' and the value are compared at the same shot budget
        budget = 1000 * (2 if Qr.shape[0] >= 6 else 1)
        if counts.sum() > budget:
            counts = RNG.multinomial(budget, counts / counts.sum())
            keep = counts > 0
            X, counts = X[keep], counts[keep]
        E = np.einsum("si,ij,sj->s", X, Qr, X)
        on = E <= e_star + TOL
        v_best = max(served(c["G"], c["w"], c["C"], c["dp"], x)[1] for x in X)   ## best pruned shot
        row["settings"][s] = {"found": bool(on.any()), "p_opt": float(counts[on].sum() / counts.sum()),
                              "gap": float(E.min() - e_star), "value": float(v_best),
                              "loss": float(max(0.0, (c["v_exact"] - v_best) / c["v_exact"])) if c["v_exact"] > 0 else 0.0,
                              "shots": int(counts.sum()), "distinct": int(len(X)),
                              "time_s": time.perf_counter() - t0}
    return row


def table(rows, settings, title):
    print(f"\n=== {title}: {len(rows)} problems ===")
    print("  setting       found best   shots on it (median)   value lost vs exact (mean)   time per problem (median)")
    out = {}
    for s in settings:
        R = [r["settings"][s] for r in rows if s in r["settings"]]
        if len(R) < len(rows):   ## compare settings only on the same problems
            continue
        out[s] = {"found": float(np.mean([r["found"] for r in R])), "p_opt_median": float(np.median([r["p_opt"] for r in R])),
                  "loss_mean": float(np.mean([r["loss"] for r in R])), "time_median": float(np.median([r["time_s"] for r in R]))}
        print(f"  {s:12s}   {out[s]['found']:6.0%}        {out[s]['p_opt_median']:6.0%}"
              f"                {100 * out[s]['loss_mean']:6.2f}%                  {out[s]['time_median']:6.0f} s")
    return out


def figure(rows):
    """Median share of shots on the best answer by size band, one bar per setting (same problems per band)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from finalStats import INK2, SURFACE
    colors = {"none": "#2a78d6", "readout": "#eb6834", "laser": "#1baf7a", "temperature": "#eda100",
              "dephasing": "#e87ba4", "all": "#008300"}
    bands = [(2, 4), (5, 8), (9, 12)]
    S = list(SETTINGS)
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    width = 0.13
    for j, s in enumerate(S):
        for b, (lo, hi) in enumerate(bands):
            R = [r["settings"][s]["p_opt"] for r in rows if lo <= r["atoms"] <= hi and s in r["settings"]]
            if not R:
                continue
            x = b + (j - (len(S) - 1) / 2) * (width + 0.02)
            ax.bar(x, np.median(R), width, color=colors[s], label=s if b == 0 else None, zorder=3)
    ax.set_xticks(range(len(bands)), [f"{lo}-{hi} atoms\n(n={sum(lo <= r['atoms'] <= hi for r in rows)})"
                                      for lo, hi in bands])
    ax.text(2 + 1.5 * (width + 0.02), 0.02, "dephasing / all\nnot emulated", ha="center", fontsize=7, color=INK2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Shots on the best answer (median)")
    ax.set_title("Noisy emulator: share of shots on the best answer")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper right")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join("results", "noisy_emulator_shots.png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def summarise(rows):
    figure(rows)
    S = list(SETTINGS)
    table(rows, [s for s in S if s not in SETTING_MAX_ATOMS], "All sizes (2-12 atoms)")
    cap = min(SETTING_MAX_ATOMS.values())
    table([r for r in rows if r["atoms"] <= cap], S, f"Up to {cap} atoms, every setting")
    print("  by size (found best / shots on it):")
    for lo, hi in [(2, 4), (5, 8), (9, 12)]:
        line = f"    {lo:2d}-{hi:<2d} atoms ({sum(lo <= r['atoms'] <= hi for r in rows):3d}):"
        for s in S:
            R = [r["settings"][s] for r in rows if lo <= r["atoms"] <= hi and s in r["settings"]]
            if R:
                line += f"  {s} {np.mean([r['found'] for r in R]):4.0%}/{np.median([r['p_opt'] for r in R]):3.0%}"
        print(line)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    C = cases()
    print(f"{len(C)} atom problems (2-{MAX_ATOMS} atoms); sizes "
          f"{dict(sorted({k: sum(c['atoms'] == k for c in C) for k in set(c['atoms'] for c in C)}.items()))}")
    if mode == "time":
        for k in (4, 8, 12):
            c = min(C, key=lambda c: (abs(c["atoms"] - k), c["index"]))
            row = solve_case(c, list(SETTINGS))
            print(f"  {c['atoms']} atoms: " + ", ".join(
                f"{s} {v['time_s']:.0f} s ({v['shots']} shots, best {'found' if v['found'] else 'missed'})"
                for s, v in row["settings"].items()), flush=True)
        sys.exit()
    done = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {r["index"]: r for r in json.load(f)["rows"]}
    settings = [s for s in SETTINGS if s not in (sys.argv[2].split(",") if len(sys.argv) > 2 else [])]
    t0 = time.perf_counter()
    for i, c in enumerate(C):
        if c["index"] in done:
            continue
        done[c["index"]] = solve_case(c, settings)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump({"settings": {k: v for k, v in SETTINGS.items()}, "rows": list(done.values())}, f)
        print(f"  problem {i + 1}/{len(C)} ({c['atoms']} atoms) done, {time.perf_counter() - t0:.0f} s so far", flush=True)
    summarise(list(done.values()))
