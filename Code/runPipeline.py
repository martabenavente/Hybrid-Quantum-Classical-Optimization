import json
import os
import time

import numpy as np

import functionsSetup as fs
from buildConflictGraph import adjacent_probability, best_antennas, leakage, LEAKAGE_DB_REALISTIC, FAR_DB_REALISTIC
from buildQUBO import antenna_objective
from dynamic_scenario import DynamicScenario, CARRIER_HZ, CHANGE_RANGE, VEHICLE_SHARE
from evaluate import evaluate_assignment
from greedySolver import assign_users_to_antennas, greedy_oracle, set_value
from solveQUBO import make_qubo_oracle


def pruned_value(G, w, S, capacity):
    """Objective of S after the 'objective' prune of assign_users_to_antennas."""
    S = list(S)
    while len(S) > capacity:
        S.remove(max(S, key=lambda k: (set_value(G, w, [x for x in S if x != k]), k)))
    return antenna_objective(G, w, S)


def recording(oracle, name, current, reference=None):
    """
    Wraps an oracle: per call, slot, size, value after the prune and the greedy value of the same subproblem.
    reference: oracle also run on the calls that reached the atoms (reference_value), to compare on the same input.
    """
    calls = []

    def wrapped(G, w, capacity):
        t0, n_slow = time.perf_counter(), len(getattr(oracle, "slow", []))
        S = list(oracle(G, w, capacity))
        dt = time.perf_counter() - t0
        for r in getattr(oracle, "slow", [])[n_slow:]:
            r["slot"] = current["t"]
        greedy = antenna_objective(G, w, greedy_oracle(G, w, capacity))
        call = {"slot": current["t"], "users": G.number_of_nodes(), "couplings": G.number_of_edges(),
                "value": float(pruned_value(G, w, S, capacity)), "greedy_value": float(greedy),
                "time_s": dt, **(getattr(oracle, "calls", None) or [{}])[-1]}
        if reference is not None and call.get("atoms", 0):
            call["reference_value"] = float(pruned_value(G, w, reference(G, w, capacity), capacity))
        calls.append(call)
        return S
    wrapped.calls = calls
    wrapped.__name__ = name
    return wrapped


def run_seed(seed, P):
    """All oracles of P["oracles"] on the same T timeslots of one seed. Returns the dict saved per seed."""
    area = (P["side_m"] / 1000) ** 2
    K, L = int(round(P["ue_density"] * area)), int(round(P["ap_density"] * area))
    p_adj = adjacent_probability(P["capacity"])
    constraints = [leakage(P["alpha_leak"], LEAKAGE_DB_REALISTIC, P["max_se"], p_adjacent=p_adj,
                           far_db=FAR_DB_REALISTIC)]
    compatible = best_antennas(P["best_aps"])

    snapshots = DynamicScenario(
        L=L, K=K, semilla=seed, change_range=CHANGE_RANGE, vehicle_share=VEHICLE_SHARE,
        channel_Hz=P["carrier_hz"] / P["capacity"], fast_shadow=True,
    ).run(P["T"])
    print(f"\n##### seed {seed}: {P['side_m']:g} m patch, K={K} users, L={L} antennas, C={P['capacity']} "
          f"({P['carrier_hz'] / P['capacity'] / 1e6:g} MHz per user), {P['best_aps']} candidates, "
          f"load {K / (P['capacity'] * L):.2f}, T={P['T']}", flush=True)

    out = {"params": {**P, "K": K, "L": L, "seed": seed}, "runs": {}}
    for name in P["oracles"]:
        current = {"t": 0}
        base = (greedy_oracle if name == "greedy" else
                make_qubo_oracle(name, hub_policy=P["hub_policy"],
                                 **(P["quantum"] if name.startswith("quantum") else {})))
        reference = (make_qubo_oracle(P["reference"], hub_policy=P["hub_policy"])
                     if name.startswith("quantum") else None)
        oracle = recording(base, name, current, reference)

        ## schedule_assignment, one slot at a time so the recorder knows the slot
        mapping, unserved, info, M_prev, t0 = {}, {}, {}, None, time.perf_counter()
        for t, s in enumerate(snapshots):
            current["t"] = t
            mapping[t], unserved[t], info[t] = assign_users_to_antennas(
                s, P["capacity"], P["range_m"], M_prev=M_prev, alpha_quality=P["alpha_quality"],
                alpha_continuity=P["alpha_continuity"], max_se=P["max_se"], constraints=constraints,
                compatible=compatible, oracle=oracle, max_candidates=P["max_qubo_users"])
            M_prev = mapping[t]
        result = {"mapping": mapping, "unserved": unserved, "info": info,
                  "status": {t: i["status"] for t, i in info.items()}, "snapshots": snapshots, "T": P["T"],
                  "capacity": P["capacity"], "range_m": P["range_m"], "constraints": constraints,
                  "compatible": compatible, "max_candidates": P["max_qubo_users"],
                  "runtime_s": time.perf_counter() - t0}
        report = evaluate_assignment(result, max_se=P["max_se"], p_adjacent=p_adj)

        calls = oracle.calls
        on_atoms = [c for c in calls if c.get("atoms", 0)]
        better = sum(c["value"] > c["greedy_value"] + 1e-9 for c in calls)
        worse = sum(c["value"] < c["greedy_value"] - 1e-9 for c in calls)
        print(f"  {name:12s} SE {report['total_weight'] / P['T']:7.2f}/slot  coverage {report['coverage_rate']:.0%}  "
              f"handovers {report['handovers']:3d}  vs greedy per antenna +{better}/-{worse} of {len(calls)}  "
              f"{result['runtime_s']:5.0f} s"
              + (f"  atoms in {len(on_atoms)} calls (mean {np.mean([c['atoms'] for c in on_atoms]):.1f}, "
                 f"max {max(c['atoms'] for c in on_atoms)}), optimum sampled in "
                 f"{sum(c.get('gap', 1) <= 1e-6 for c in on_atoms)}" if on_atoms else "")
              + (f", timed out {sum(c.get('timed_out', False) for c in calls)}, "
                 f"too big {sum(c.get('too_big', False) for c in calls)}" if name.startswith("quantum") else ""),
              flush=True)

        out["runs"][name] = {
            "mapping": {t: {str(u): int(a) for u, a in m.items()} for t, m in result["mapping"].items()},
            "status": result["status"],
            "report": {k: v for k, v in report.items() if k not in ("uid_mean_rate", "unserved")},
            "calls": calls,
            "slow": getattr(base, "slow", []),
            "runtime_s": result["runtime_s"],
        }
    return out


def summarise(outs, oracles):
    """Across seeds: end to end per oracle, and the emulator against the reference on the same subproblems."""
    print(f"\n===== {len(outs)} seeds =====")
    for name in oracles:
        R = [o["runs"][name] for o in outs]
        se = [r["report"]["total_weight"] / o["params"]["T"] for r, o in zip(R, outs)]
        print(f"  {name:12s} SE/slot {np.mean(se):7.2f} ± {np.std(se):.2f}   "
              f"coverage {np.mean([r['report']['coverage_rate'] for r in R]):.1%}   "
              f"p10 rate {np.mean([r['report']['p10_ue_rate'] for r in R]):.3f}   "
              f"handovers {np.mean([r['report']['handovers'] for r in R]):.1f}   "
              f"runtime {np.mean([r['runtime_s'] for r in R]):.0f} s/seed")
    for name in oracles:
        allc = [c for o in outs for c in o["runs"][name]["calls"]]
        on = [c for c in allc if c.get("atoms", 0)]
        if not on:
            continue
        diff = np.array([c["value"] - c["reference_value"] for c in on])
        a = np.array([c["atoms"] for c in on])
        print(f"  {name}: {len(on)}/{len(allc)} calls on the atoms (atoms mean {a.mean():.1f}, max {a.max()}), "
              f"time per atom call median {np.median([c['time_s'] for c in on]):.1f} s, "
              f"timed out {sum(c.get('timed_out', False) for c in allc)}, "
              f"too big for the emulator {sum(c.get('too_big', False) for c in allc)}")
        print(f"    vs reference after the prune, same subproblem: equal {np.sum(np.abs(diff) <= 1e-9)}, "
              f"better {np.sum(diff > 1e-9)}, worse {np.sum(diff < -1e-9)} (worst {diff.min():.3f})")
        ref = [c for c in on if "gap" in c]
        if ref:
            gap = np.array([c["gap"] for c in ref])
            p = np.array([c["p_ref"] for c in ref if c.get("p_ref") is not None])
            print(f"    QUBO optimum (reference energy) among the samples in {np.mean(gap <= 1e-6):.0%} of calls, "
                  f"mean gap otherwise {gap[gap > 1e-6].mean() if (gap > 1e-6).any() else 0:.3f}   "
                  f"share of shots on it median {np.median(p):.0%}, below 10% in {np.sum(p < 0.1)}/{len(p)}")
            for lo, hi in [(1, 4), (5, 8), (9, 12), (13, 16), (17, 25)]:
                g = np.array([c["gap"] for c in ref if lo <= c["atoms"] <= hi])
                pp = np.array([c["p_ref"] for c in ref if lo <= c["atoms"] <= hi and c.get("p_ref") is not None])
                if len(g):
                    print(f"      {lo:2d}-{hi:2d} atoms: {len(g):4d} calls, optimum sampled {np.mean(g <= 1e-6):5.0%}, "
                          f"shots on it median {np.median(pp):4.0%}, time median "
                          f"{np.median([c['time_s'] for c in ref if lo <= c['atoms'] <= hi]):.0f} s")


if __name__ == "__main__":

    P = {
        ## Scenario: TS 22.261 dense urban (25 000 UEs/km2 x 10% active, UL 50 Mbit/s), 04.11 QPU recommendation.
        ## 17.11 run: 1500 UEs/km2, CARRIER_HZ (20 MHz), quantum with postprocessing (results/pipeline_S400_UE1500_*)
        "side_m": 400.0,             ## patch side (wrap-around); 10 candidates out of 64 antennas
        "ue_density": 2500,          ## active UEs per km2
        "ap_density": 400,           ## APs per km2
        "capacity": 8,               ## channels per antenna
        "carrier_hz": 100e6,         ## NR n78 carrier, 12.5 MHz per user
        "best_aps": 10,              ## candidate antennas per user
        "range_m": 300.0,
        "T": 10,
        ## Solver
        "oracles": ["greedy", "tabu_search", "quantum_pre"],
        "reference": "tabu_search",  ## also run on the calls that reach the atoms
        "hub_policy": "defer",       ## as in the embedding check
        "max_qubo_users": 25,
        "quantum": {                 ## quantum_pre: preprocessing only, no local search after the atoms
            "timeout_s": 300.0,      ## per call; falls back to the reference
            "max_atoms": 25,         ## live variables after the fixing; above it, the reference without the emulator
            "reference": "tabu_search",
            "slow_s": 120.0,         ## problems slower than this are saved under "slow"
            "verbose": True,
        },
        "alpha_quality": 1.0, "alpha_continuity": 0.5, "max_se": 5.55, "alpha_leak": 2.0,
    }
    SEEDS = list(range(2, 12))
    REUSE = True                     ## skip seeds whose file already exists (resume after a stop)

    fs.squarelength = P["side_m"]    ## every module reads it at runtime (positions, torus distances, moves)
    os.makedirs("results", exist_ok=True)
    tag = f"S{P['side_m']:g}_UE{P['ue_density']}_AP{P['ap_density']}_C{P['capacity']}_B{P['best_aps']}"
    outs, t0 = [], time.perf_counter()
    for seed in SEEDS:
        path = os.path.join("results", f"pipeline_{tag}_seed{seed}.json")
        if REUSE and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                outs.append(json.load(f))
            print(f"seed {seed}: reused {path}")
            continue
        out = run_seed(seed, P)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        outs.append(out)
        print(f"  saved {path}   ({time.perf_counter() - t0:.0f} s so far)", flush=True)
    summarise(outs, P["oracles"])
