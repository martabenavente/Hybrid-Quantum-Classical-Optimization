import json
import os
import time
import numpy as np
import functionsSetup as fs
from runPipeline import run_seed

ALPHAS = [0.0, 0.5, 1.0, 2.0, 3.0]
SEEDS = list(range(2, 12))
ORACLES = ["greedy", "tabu_search"]
OUT_DIR = os.path.join("results", "handover_sweep")

P = {   ## run settings, without the emulator and the per call decomposition
    "side_m": 400.0, "ue_density": 1250, "ap_density": 400, "capacity": 4, "carrier_hz": 100e6,
    "best_aps": 10, "range_m": 300.0, "T": 10,
    "oracles": ORACLES, "reference": "tabu_search", "hub_policy": "defer", "max_qubo_users": 25,
    "qubo_options": {"capacity_penalty": "weight", "penalty_fraction": 0.7, "cost_aware_defer": True},
    "decompose": False, "quantum": {},
    "alpha_quality": 1.0, "max_se": 5.55, "alpha_leak": 2.0,
}
METRICS = ["total_weight", "handovers", "min_ue_rate", "p10_ue_rate", "median_ue_rate", "jain_index",
           "coverage_rate", "valid", "kept", "lost"]


def path(a, s):
    return os.path.join(OUT_DIR, f"a{a:g}_seed{s}.json")


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    fs.squarelength = P["side_m"]
    t0 = time.perf_counter()
    for a in ALPHAS:
        for s in SEEDS:
            if os.path.exists(path(a, s)):
                continue
            out = run_seed(s, {**P, "alpha_continuity": a})
            small = {"alpha": a, "seed": s,
                     "runs": {n: {**{k: out["runs"][n]["report"][k] for k in METRICS},
                                  "runtime_s": out["runs"][n]["runtime_s"]} for n in ORACLES}}
            with open(path(a, s), "w", encoding="utf-8") as f:
                json.dump(small, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            print(f"  saved alpha {a:g} seed {s}   ({time.perf_counter() - t0:.0f} s so far)", flush=True)


def summarise():
    rows = {}
    for a in ALPHAS:
        R = [json.load(open(path(a, s), encoding="utf-8")) for s in SEEDS if os.path.exists(path(a, s))]
        rows[a] = R
    print(f"\n===== continuity sweep, {len(SEEDS)} seeds =====")
    print("  alpha   solver   SE/slot   handovers   kept   worst rate   p10 rate   median rate   Jain    valid")
    table = {}
    for a, R in rows.items():
        for n in ORACLES:
            if not R:
                continue
            g = lambda k: np.array([float(r["runs"][n][k]) for r in R])
            table[(a, n)] = {"se": float(g("total_weight").mean() / P["T"]), "handovers": float(g("handovers").mean()),
                             "kept": float(g("kept").mean()), "min": float(g("min_ue_rate").mean()),
                             "p10": float(g("p10_ue_rate").mean()), "median": float(g("median_ue_rate").mean()),
                             "jain": float(g("jain_index").mean()), "n": len(R),
                             "valid": int(sum(bool(r["runs"][n]["valid"]) for r in R))}
            t = table[(a, n)]
            print(f"  {a:4.1f}   {n:12s} {t['se']:8.1f}   {t['handovers']:7.1f}   {t['kept']:6.0f}   {t['min']:7.3f}"
                  f"     {t['p10']:7.3f}    {t['median']:7.3f}    {t['jain']:.3f}   {t['valid']}/{t['n']}")
    with open(os.path.join("results", "handover_sweep.json"), "w", encoding="utf-8") as f:
        json.dump({f"{a:g}_{n}": v for (a, n), v in table.items()}, f)
    return table


def figure(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from finalStats import COLOR, INK2, SURFACE
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for n, label in [("greedy", "Greedy"), ("tabu_search", "Tabu")]:
        pts = [(table[(a, n)]["handovers"], table[(a, n)]["se"], a) for a in ALPHAS if (a, n) in table]
        if not pts:
            continue
        x, y, al = zip(*pts)
        ax.plot(x, y, "-o", color=COLOR[n], lw=2, ms=7, markeredgecolor=SURFACE, markeredgewidth=2, label=label)
        ## points that land nearly on the same spot share one label
        groups = []
        for xi, yi, ai in pts:
            if groups and abs(xi - groups[-1][0]) < 15 and abs(yi - groups[-1][1]) < 1.5:
                groups[-1][2].append(ai)
            else:
                groups.append([xi, yi, [ai]])
        for xi, yi, al in groups:
            ax.annotate(", ".join(f"{a:g}" for a in al), (xi, yi), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("Handovers per seed (10 slots)")
    ax.set_ylabel("Spectral efficiency per slot")
    ax.set_title("Continuity weight: SE against handovers (labels: alpha)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join("results", "handover_sweep.png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    run()
    figure(summarise())
    print("saved results/handover_sweep.json and results/handover_sweep.png")
