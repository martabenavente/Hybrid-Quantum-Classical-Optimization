import glob
import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = "S400_UE1250_AP400_C4_B10_final"
SOLVERS = ["greedy", "exact", "tabu_search", "quantum_2pass"]
LABEL = {"greedy": "Greedy", "exact": "Exact", "tabu_search": "Tabu", "quantum_2pass": "Emulator"}
COLOR = {"greedy": "#2a78d6", "exact": "#eb6834", "tabu_search": "#1baf7a", "quantum_2pass": "#eda100"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
TOL = 1e-6

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def t95(n):
    """Two-sided 95% t quantile for n-1 degrees of freedom."""
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, n - 1))
    except ImportError:
        return 1.96


def load():
    files = glob.glob(os.path.join("results", f"pipeline_{TAG}_seed*.json"))
    seeds = sorted(int(re.search(r"seed(\d+)\.json$", f).group(1)) for f in files)
    runs = {}
    for s in seeds:
        with open(os.path.join("results", f"pipeline_{TAG}_seed{s}.json"), encoding="utf-8") as f:
            runs[s] = json.load(f)["runs"]
    return seeds, runs


def network(seeds, runs):
    metrics = [("SE per slot", lambda r: r["report"]["total_weight"] / 10),
               ("worst user rate", lambda r: r["report"]["min_ue_rate"]),
               ("10th pct rate", lambda r: r["report"]["p10_ue_rate"]),
               ("median rate", lambda r: r["report"]["median_ue_rate"]),
               ("Jain index", lambda r: r["report"]["jain_index"]),
               ("handovers", lambda r: r["report"]["handovers"]),
               ("coverage", lambda r: r["report"]["coverage_rate"])]
    n, tq = len(seeds), t95(len(seeds))
    out = {}
    print(f"\n1. Network, {n} seeds (paired against greedy, 95% CI)")
    for name, f in metrics:
        g = np.array([f(runs[s]["greedy"]) for s in seeds])
        print(f"  {name}")
        out[name] = {}
        for sv in SOLVERS:
            x = np.array([f(runs[s][sv]) for s in seeds])
            d = x - g
            ci = tq * d.std(ddof=1) / np.sqrt(n) if sv != "greedy" else 0.0
            out[name][sv] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "diff": float(d.mean()),
                             "ci95": float(ci), "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum()),
                             "per_seed": x.tolist()}
            print(f"    {LABEL[sv]:9s} {x.mean():9.3f} ± {x.std(ddof=1):6.3f}"
                  + ("" if sv == "greedy" else
                     f"   vs greedy {d.mean():+8.3f} [{d.mean() - ci:+.3f}, {d.mean() + ci:+.3f}]"
                     f"   higher on {(d > 1e-9).sum()}/{n}"))
    print(f"  all schedules valid: {all(runs[s][sv]['report']['valid'] for s in seeds for sv in SOLVERS)}")
    return out


def atom_calls(seeds, runs):
    return [c for s in seeds for c in runs[s]["quantum_2pass"]["calls"] if c.get("atoms", 0)]


def shots_for(p, conf=0.99):
    """Shots needed to see a state of per shot probability p at least once with probability conf."""
    if p <= 0:
        return np.inf
    if p >= 1:
        return 1.0
    return float(np.ceil(np.log(1 - conf) / np.log(1 - p)))


def by_atoms(calls):
    print("\n2. Emulator calls by atom count")
    print("  'best known' = lowest energy of tabu and all sampled shots; time without timed-out calls")
    print("  atoms  calls  found   shots on it (median, IQR)   shots for 99% (median)   distinct   time s (median)")
    rows = []
    for k in range(1, max(c["atoms"] for c in calls) + 1):
        C = [c for c in calls if c["atoms"] == k]
        if not C:
            continue
        found = np.array([c["gap"] <= TOL for c in C])
        p = np.array([c["p_ref"] for c in C])
        need = np.array([shots_for(c["p_ref"]) for c in C])
        t = np.array([c["time_s"] for c in C if not c.get("timed_out")])
        row = {"atoms": k, "calls": len(C), "found": float(found.mean()),
               "p_median": float(np.median(p)), "p_q25": float(np.percentile(p, 25)), "p_q75": float(np.percentile(p, 75)),
               "shots99_median": float(np.median(need[np.isfinite(need)])) if np.isfinite(need).any() else None,
               "shots99_q75": float(np.percentile(need[np.isfinite(need)], 75)) if np.isfinite(need).any() else None,
               "distinct_median": float(np.median([c["distinct"] for c in C])),
               "time_median": float(np.median(t)), "time_q25": float(np.percentile(t, 25)),
               "time_q75": float(np.percentile(t, 75)), "p_all": p.tolist()}
        rows.append(row)
        print(f"  {k:5d}  {len(C):5d}  {found.mean():5.0%}   {np.median(p):5.0%} ({row['p_q25']:4.0%}-{row['p_q75']:4.0%})"
              f"            {row['shots99_median'] or float('nan'):8.0f}            {row['distinct_median']:6.0f}"
              f"     {row['time_median']:6.1f}")
    return rows


def two_pass(calls):
    print("\n3. Two-pass correction (calls with a second pass, >= 6 atoms)")
    C = [c for c in calls if c.get("passes") == 2]
    out = []
    print("  atoms  calls  pass 1 alone found   both passes found   pass 2 lower energy than pass 1")
    for lo, hi in [(6, 7), (8, 9), (10, 12)]:
        D = [c for c in C if lo <= c["atoms"] <= hi]
        if not D:
            continue
        p1 = np.mean([c["pass1_best"] <= c["e_ref"] + TOL for c in D])
        both = np.mean([c["gap"] <= TOL for c in D])
        lower = np.mean([c["pass2_best"] < c["pass1_best"] - TOL for c in D])
        out.append({"atoms": f"{lo}-{hi}", "calls": len(D), "pass1_found": float(p1), "both_found": float(both),
                    "pass2_lower": float(lower)})
        print(f"  {lo:2d}-{hi:<2d}  {len(D):5d}       {p1:5.0%}               {both:5.0%}                {lower:5.0%}")
    p1 = np.mean([c["pass1_best"] <= c["e_ref"] + TOL for c in C])
    both = np.mean([c["gap"] <= TOL for c in C])
    print(f"  all    {len(C):5d}       {p1:5.0%}               {both:5.0%}")
    return out


def extras(calls, seeds, runs):
    print("\n4. Keeping the best pruned shot, detuning rescale")
    g = np.array([c.get("prune_gain", 0.0) for c in calls])
    resc = np.array([min(c.get("rescale", [1.0])) < 1 - 1e-9 for c in calls])
    print(f"  best pruned shot better than the lowest-energy shot in {np.mean(g > 1e-9):.1%} of atom calls "
          f"({(g > 1e-9).sum()}), mean gain there {g[g > 1e-9].mean() if (g > 1e-9).any() else 0:.3f}")
    print(f"  detunings scaled down to fit the device in {resc.mean():.1%} of atom calls ({resc.sum()})")
    print("\n5. Per antenna loss against the exact best group (calls with <= 20 live variables)")
    out = {"prune_better_share": float(np.mean(g > 1e-9)), "rescaled_share": float(resc.mean())}
    for sv in SOLVERS:
        C = [c for s in seeds for c in runs[s][sv]["calls"]
             if "exact_value" in c and c.get("qubo_value") is not None]
        tot = sum(c["exact_value"] for c in C)
        loss = 100 * sum(c["exact_value"] - c["value"] for c in C) / tot
        reached = np.mean([c["value"] >= c["exact_value"] - 1e-9 for c in C])
        out[f"loss_{sv}"] = float(loss)
        print(f"  {LABEL[sv]:9s} loss {loss:5.2f}%   exact group reached in {reached:.0%} of {len(C)} calls")
    return out


BINS = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25)]


def runtimes(seeds, runs):
    """Median time per antenna call against the users in the antenna problem, every solver (timed-out calls out).
    The emulator's time includes the in oracle tabu reference and trying every shot."""
    print("\n6. Time per antenna call (median, s) against users in the antenna problem")
    ## The atom calls are shown separately
    series = SOLVERS + ["quantum_atoms"]
    pick = {s: (lambda c: True) for s in SOLVERS}
    pick["quantum_atoms"] = lambda c: c.get("atoms", 0) > 0
    src = {**{s: s for s in SOLVERS}, "quantum_atoms": "quantum_2pass"}
    print("  users    " + "".join(f"{LABEL[s]:>12s}" for s in SOLVERS) + "  Emu. atoms   calls (atom calls)")
    out = {s: [] for s in series}
    for lo, hi in BINS:
        line, n, na = f"  {lo:2d}-{hi:<2d}   ", 0, 0
        for s in series:
            t = [c["time_s"] for sd in seeds for c in runs[sd][src[s]]["calls"]
                 if lo <= c["users"] <= hi and not c.get("timed_out") and pick[s](c)]
            out[s].append(float(np.median(t)) if t else None)
            if s == "quantum_atoms":
                na = len(t)
            else:
                n = max(n, len(t))
            line += f"{np.median(t):12.4f}" if t else f"{'-':>12s}"
        print(line + f"   {n} ({na})")
    return out


def runtime_figure(rt):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = [f"{lo}-{hi}" for lo, hi in BINS]
    names = {**LABEL, "quantum_2pass": "Emulator", "quantum_atoms": "Emulator (atom calls)"}
    for s in ["greedy", "exact", "tabu_search", "quantum_atoms"]:
        y = rt[s]
        c = COLOR["quantum_2pass" if s == "quantum_atoms" else s]
        ax.plot(x, y, "-o", color=c, lw=2, ms=7, markeredgecolor=SURFACE, markeredgewidth=2, label=names[s])
        ax.annotate(names[s].replace(" (atom calls)", ""), (len(x) - 1, y[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK2)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} s"))
    ax.set_xlabel("Users in the antenna problem")
    ax.set_ylabel("Time per call (median)")
    ax.set_title("Time per antenna call (emulator: calls that reach the atoms)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=8, ncol=2)
    fig.subplots_adjust(right=0.82)
    fig.tight_layout()
    fig.savefig("results/final_stats_runtime_all.png", dpi=200)
    plt.close(fig)


def figures(net, rows, seeds):
    os.makedirs("results", exist_ok=True)
    ## SE difference to greedy per seed, with the mean and its 95% CI
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rng = np.random.default_rng(0)
    for i, sv in enumerate(["exact", "tabu_search", "quantum_2pass"]):
        d = np.array(net["SE per slot"][sv]["per_seed"]) - np.array(net["SE per slot"]["greedy"]["per_seed"])
        y = i + rng.uniform(-0.12, 0.12, len(d))
        ax.scatter(d, y, s=22, color=COLOR[sv], alpha=0.75, edgecolors=SURFACE, linewidths=1, zorder=3)
        m, ci = net["SE per slot"][sv]["diff"], net["SE per slot"][sv]["ci95"]
        ax.plot([m - ci, m + ci], [i + 0.3, i + 0.3], color=INK, lw=2, solid_capstyle="round", zorder=4)
        ax.plot([m], [i + 0.3], "o", ms=6, color=INK, zorder=5)
        ax.text(m + ci + 0.6, i + 0.3, f"{m:+.1f} ± {ci:.1f}", va="center", fontsize=9, color=INK2)
    ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
    ax.set_yticks(range(3), [LABEL[s] for s in ["exact", "tabu_search", "quantum_2pass"]])
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Spectral efficiency per slot minus greedy (bits/s/Hz)")
    ax.set_title(f"SE minus greedy, {len(seeds)} seeds (bar: mean, 95% CI)")
    fig.tight_layout()
    fig.savefig("results/final_stats_se_vs_greedy.png", dpi=200)
    plt.close(fig)

    ## Share of shots on the best known answer
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    k = [r["atoms"] for r in rows]
    bp = ax.boxplot([r["p_all"] for r in rows], positions=k, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": MUTED},
                    capprops={"color": MUTED}, boxprops={"edgecolor": COLOR["quantum_2pass"]})
    for b in bp["boxes"]:
        b.set_facecolor(COLOR["quantum_2pass"])
        b.set_alpha(0.55)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Atoms (live variables after fixing)")
    ax.set_ylabel("Shots on the best known answer")
    ax.set_title("Emulator: share of shots that hit the best known answer", pad=18)
    for r in rows:
        ax.text(r["atoms"], 1.02, f"n={r['calls']}", ha="center", fontsize=7, color=MUTED,
                transform=ax.get_xaxis_transform())
    fig.tight_layout()
    fig.savefig("results/final_stats_shots_on_optimum.png", dpi=200)
    plt.close(fig)

    ## Shots needed for 99% (median)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    R = [r for r in rows if r["shots99_median"]]
    ax.plot([r["atoms"] for r in R], [r["shots99_median"] for r in R], "-o", color=COLOR["quantum_2pass"],
            lw=2, ms=7, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set_ylim(0, None)
    ax.set_xlabel("Atoms (live variables after fixing)")
    ax.set_ylabel("Shots (median)")
    ax.set_title("Shots to see the best known answer with 99% probability")
    last = R[-1]
    ax.annotate(f"{last['shots99_median']:.0f}", (last["atoms"], last["shots99_median"]), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig("results/final_stats_shots_needed.png", dpi=200)
    plt.close(fig)

    ## Time per call vs atom count
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.fill_between(k, [r["time_q25"] for r in rows], [r["time_q75"] for r in rows],
                    color=COLOR["quantum_2pass"], alpha=0.25, lw=0)
    ax.plot(k, [r["time_median"] for r in rows], "-o", color=COLOR["quantum_2pass"], lw=2, ms=7,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set_xlabel("Atoms (live variables after fixing)")
    ax.set_ylabel("Seconds per call")
    ax.set_title("Emulator time per call (median, band = middle 50%)")
    fig.tight_layout()
    fig.savefig("results/final_stats_time.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    seeds, runs = load()
    print(f"{len(seeds)} seeds: {seeds}")
    net = network(seeds, runs)
    calls = atom_calls(seeds, runs)
    rows = by_atoms(calls)
    allc = [c for s in seeds for c in runs[s]["quantum_2pass"]["calls"]]
    print(f"  timed out (fell back to tabu, so not in the table): {sum(c.get('timed_out', False) for c in allc)} "
          f"of {len(allc)} emulator calls")
    tp = two_pass(calls)
    ex = extras(calls, seeds, runs)
    rt = runtimes(seeds, runs)
    figures(net, rows, seeds)
    runtime_figure(rt)
    with open(os.path.join("results", "final_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "network": net, "by_atoms": rows, "two_pass": tp, "extras": ex,
                   "runtime_by_users": {"bins": BINS, **rt}}, f)
    print("\nsaved results/final_stats.json and results/final_stats_*.png")
