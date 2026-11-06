import json
import os
import time

import numpy as np

import functionsSetup as fs
from buildConflictGraph import adjacent_probability, best_antennas, leakage, LEAKAGE_DB_REALISTIC, FAR_DB_REALISTIC
from buildQUBO import build_antenna_qubo
from checkFixing import hansen_recursive
from dynamic_scenario import DynamicScenario, CARRIER_HZ
from greedySolver import assign_users_to_antennas, greedy_oracle


def atoms_needed(G, w, max_degree=6):
    """
    Size of one antenna QUBO on the hardware.
      dmm:    shifts reach the atoms by local detuning
      no_dmm: without local detuning
    """
    q = build_antenna_qubo(G, w, None)
    Q = q["Q"]
    fixed, _, _, live = hansen_recursive(Q)
    A = (Q != 0) & ~np.eye(len(Q), dtype=bool)
    unlocking = [u for u, v in fixed.items() if v == 1 and A[u, live].any()]
    deg = A[np.ix_(live, live)].sum(1) if live else np.zeros(0)
    return {"variables": len(Q), "couplings": int(A.sum() // 2), "dmm": len(live),
            "no_dmm": len(live) + len(unlocking), "hubs": int((deg > max_degree).sum()),
            "max_degree": int(deg.max()) if live else 0}


def run_config(ue_density, ap_density, best_aps=3, capacity=4, seed=2, T=3, side_m=500.0, range_m=300.0,
               alpha_leak=2.0, max_candidates=None, carrier_hz=CARRIER_HZ):
    """
    Per antenna QUBO sizes of T timeslots of the greedy pipeline on a side_m x side_m area
    (wrap-around) at the given densities (per km2). Returns (rows, slots).
    """
    side0 = fs.squarelength
    fs.squarelength = side_m
    try:
        area = (side_m / 1000) ** 2
        K, L = int(round(ue_density * area)), int(round(ap_density * area))
        constraints = [leakage(alpha_leak, LEAKAGE_DB_REALISTIC, p_adjacent=adjacent_probability(capacity),
                               far_db=FAR_DB_REALISTIC)]
        snapshots = DynamicScenario(L=L, K=K, semilla=seed, channel_Hz=carrier_hz / capacity,
                                    fast_shadow=True).run(T)
        rows, slots, current = [], [], {}

        def collect(G, w, cap):
            rows.append({"slot": current["t"], **atoms_needed(G, w)})
            return greedy_oracle(G, w, cap)

        M_prev = None
        for t, s in enumerate(snapshots):
            current["t"] = t
            n0 = len(rows)
            M_prev, unserved, info = assign_users_to_antennas(
                s, capacity, range_m, M_prev=M_prev, constraints=constraints, compatible=best_antennas(best_aps),
                oracle=collect, max_candidates=max_candidates)
            slot_rows = rows[n0:]
            slots.append({"slot": t, "status": info["status"], "unserved": len(unserved), "K": K,
                          "atoms_dmm": sum(r["dmm"] for r in slot_rows),
                          "atoms_no_dmm": sum(r["no_dmm"] for r in slot_rows)})
        return rows, slots, K, L
    finally:
        fs.squarelength = side0


def summarise(rows, slots, K, L, emulator=25, qpu=200):
    v = np.array([r["variables"] for r in rows])
    a = np.array([r["dmm"] for r in rows])
    b = np.array([r["no_dmm"] for r in rows])
    on = a > 0
    return {
        "K": K, "L": L, "qubos": len(rows),
        "vars_mean": float(v.mean()), "vars_p90": float(np.percentile(v, 90)), "vars_max": int(v.max()),
        "with_atoms": float(on.mean()),
        "dmm_mean": float(a[on].mean()) if on.any() else 0.0, "dmm_max": int(a.max()),
        "no_dmm_mean": float(b[b > 0].mean()) if (b > 0).any() else 0.0, "no_dmm_max": int(b.max()),
        "dmm_over_emulator": int((a > emulator).sum()), "no_dmm_over_qpu": int((b > qpu).sum()),
        "hub_qubos": float(np.mean([r["hubs"] > 0 for r in rows])),
        "served": float(1 - np.mean([s["unserved"] / s["K"] for s in slots])),
        "slot_atoms_dmm": float(np.mean([s["atoms_dmm"] for s in slots])),
    }


def min_capacity(ue_density, ap_density, max_load=0.9, options=(4, 8, 16, 32, 64)):
    """Fewest channels per antenna that can still serve every user (load <= max_load)."""
    return next((c for c in options if ue_density <= max_load * c * ap_density), None)


def push_limit(ap_density, best_aps, ue_densities, seeds, T=2, side_m=400.0, emulator=25, qpu=200):
    """
    Raise the user density at fixed AP density, with the fewest channels that serve everyone
    Per step: atoms per QUBO with DMM (emulator) and without DMM (QPU), max, p99 and share that fits.
    """
    steps = []
    for ue in ue_densities:
        cap = min_capacity(ue, ap_density)
        if cap is None:
            break
        rows, slots = [], []
        for seed in seeds:
            r, sl, K, L = run_config(ue, ap_density, best_aps, cap, seed, T, side_m)
            rows += r
            slots += sl
        a = np.array([r["dmm"] for r in rows])
        b = np.array([r["no_dmm"] for r in rows])
        steps.append({"ue_density": ue, "ap_density": ap_density, "best_aps": best_aps, "capacity": cap,
                      "K_over_L": K / L, "load": ue / (cap * ap_density), "qubos": len(rows),
                      "served": float(1 - np.mean([s["unserved"] / s["K"] for s in slots])),
                      "vars_max": int(max(r["variables"] for r in rows)),
                      "dmm_max": int(a.max()), "dmm_p99": float(np.percentile(a, 99)),
                      "dmm_fit": float(np.mean(a <= emulator)),
                      "no_dmm_max": int(b.max()), "no_dmm_p99": float(np.percentile(b, 99)),
                      "no_dmm_fit": float(np.mean(b <= qpu)),
                      "hub_qubos": float(np.mean([r["hubs"] > 0 for r in rows])),
                      "slot_atoms_no_dmm_per_km2": float(np.mean([s["atoms_no_dmm"] for s in slots])
                                                         / (side_m / 1000) ** 2)})
    return steps


if __name__ == "__main__":

    import itertools
    import logging
    logging.disable(logging.WARNING)

    MODE = "realistic"   ## "grid": density x capacity x BEST_APS table / "push": the limits / "realistic": 3GPP presets
    if MODE == "realistic":
        SCENARIOS = [
            ## name, active UEs/km2, APs/km2, C, note
            ("M.2412 Dense Urban-eMBB", 866, 200, 8, "10 UEs/TRxP, 200 m ISD, full buffer"),
            ("TS 22.261 urban macro", 2000, 200, 16, "10 000/km2 x 20%, UL 25 Mbit/s"),
            ("TS 22.261 urban macro", 2000, 400, 16, "same, denser APs"),
            ("TS 22.261 dense urban", 2500, 400, 8, "25 000/km2 x 10%, UL 50 Mbit/s"),
            ("Dense urban busy hour", 5000, 800, 8, "2x the activity, ultra-dense APs"),
        ]
        CARRIER = 100e6
        SEEDS = list(range(2, 12))
        T, SIDE_M = 2, 400.0
        OUT = os.path.join("results", "scale_realistic.json")
        out, t0 = [], time.perf_counter()
        print(f"{'scenario':26s} {'UE':>5s} {'AP':>4s} {'C':>3s} {'MHz':>5s} {'best':>4s} {'load':>5s} {'served':>6s} "
              f"{'vars p99/max/<=200':>19s} {'DMM w/atoms p99/max/<=25':>25s} {'noDMM max':>9s} {'hubs':>5s}")
        for (name, ue, ap, cap, note), best in itertools.product(SCENARIOS, [5, 10]):
            rows, slots = [], []
            for seed in SEEDS:
                r, sl, K, L = run_config(ue, ap, best, cap, seed, T, SIDE_M, carrier_hz=CARRIER)
                rows += r
                slots += sl
            v = np.array([r["variables"] for r in rows])
            a = np.array([r["dmm"] for r in rows])
            b = np.array([r["no_dmm"] for r in rows])
            s = {"name": name, "note": note, "ue_density": ue, "ap_density": ap, "capacity": cap, "best_aps": best,
                 "channel_mhz": CARRIER / cap / 1e6, "load": ue / (cap * ap), "qubos": len(rows),
                 "served": float(1 - np.mean([x["unserved"] / x["K"] for x in slots])),
                 "vars_p99": float(np.percentile(v, 99)), "vars_max": int(v.max()), "vars_fit200": float(np.mean(v <= 200)),
                 "with_atoms": float(np.mean(a > 0)), "dmm_p99": float(np.percentile(a, 99)), "dmm_max": int(a.max()),
                 "dmm_fit25": float(np.mean(a <= 25)), "no_dmm_max": int(b.max()),
                 "hub_qubos": float(np.mean([r["hubs"] > 0 for r in rows]))}
            out.append(s)
            print(f"{name:26s} {ue:5d} {ap:4d} {cap:3d} {s['channel_mhz']:5.2f} {best:4d} {s['load']:5.2f} {s['served']:6.0%} "
                  f"{s['vars_p99']:6.0f}/{s['vars_max']:4d}/{s['vars_fit200']:6.1%} "
                  f"{s['with_atoms']:9.0%} {s['dmm_p99']:4.0f}/{s['dmm_max']:3d}/{s['dmm_fit25']:6.1%} "
                  f"{s['no_dmm_max']:9d} {s['hub_qubos']:5.0%}", flush=True)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump({"params": {"seeds": SEEDS, "T": T, "side_m": SIDE_M, "carrier_hz": CARRIER}, "results": out}, f)
        print(f"  {time.perf_counter() - t0:.0f} s, saved {OUT}")
        raise SystemExit
    if MODE == "push":
        UE_PUSH = [500, 866, 1500, 2500, 4000, 6000, 9000, 13000, 20000]
        SEEDS = [2, 3, 4]
        OUT = os.path.join("results", "scale_push.json")
        all_steps, t0 = [], time.perf_counter()
        print(f"{'AP':>4s} {'best':>4s} {'UE/km2':>6s} {'C':>3s} {'K/L':>5s} {'load':>5s} {'served':>6s} {'vars':>5s} "
              f"{'DMM max/p99/fit25':>18s} {'noDMM max/p99/fit200':>21s} {'hubs':>5s} {'noDMM atoms/slot/km2':>21s}")
        for ap, best in itertools.product([200, 400], [5, 10]):
            for s in push_limit(ap, best, UE_PUSH, SEEDS):
                all_steps.append(s)
                print(f"{ap:4d} {best:4d} {s['ue_density']:6d} {s['capacity']:3d} {s['K_over_L']:5.1f} {s['load']:5.2f} "
                      f"{s['served']:6.0%} {s['vars_max']:5d} {s['dmm_max']:7d}/{s['dmm_p99']:4.0f}/{s['dmm_fit']:5.1%} "
                      f"{s['no_dmm_max']:8d}/{s['no_dmm_p99']:4.0f}/{s['no_dmm_fit']:6.1%} {s['hub_qubos']:5.0%} "
                      f"{s['slot_atoms_no_dmm_per_km2']:21.0f}", flush=True)
        os.makedirs("results", exist_ok=True)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump({"params": {"seeds": SEEDS, "T": 2, "side_m": 400.0}, "steps": all_steps}, f)
        print(f"  {time.perf_counter() - t0:.0f} s, saved {OUT}")
        raise SystemExit

    UE_DENSITIES = [290, 866, 1500, 2500, 5000]                              
    AP_DENSITIES = [100, 200, 400]
    BEST_APS = [3, 5, 10]                  ## user-centric cluster
    CAPACITIES = [4, 8, 16]                ## channels per antenna on the 20 MHz carrier (5, 2.5, 1.25 MHz each)
    MAX_LOAD = 0.9
    SEEDS = [2, 3, 4]
    T, SIDE_M = 3, 500.0
    OUT = os.path.join("results", "scale_sweep.json")

    results, t0 = [], time.perf_counter()
    print(f"{'UE/km2':>6s} {'AP/km2':>6s} {'C':>2s} {'best':>4s} {'K':>4s} {'L':>4s} {'K/L':>5s} {'served':>6s} "
          f"{'vars mean/p90/max':>18s} {'w/ atoms':>8s} {'DMM mean/max':>12s} {'noDMM mean/max':>14s} "
          f"{'hubs':>5s} {'>25':>4s} {'atoms/slot':>10s}")
    for ue, ap, cap, best in itertools.product(UE_DENSITIES, AP_DENSITIES, CAPACITIES, BEST_APS):
        if ue > MAX_LOAD * cap * ap:
            continue
        rows, slots = [], []
        for seed in SEEDS:
            r, sl, K, L = run_config(ue, ap, best, cap, seed, T, SIDE_M)
            rows += r
            slots += sl
        s = summarise(rows, slots, K, L)
        results.append({"ue_density": ue, "ap_density": ap, "best_aps": best, "capacity": cap,
                        "seeds": SEEDS, **s, "rows": rows, "slots": slots})
        print(f"{ue:6d} {ap:6d} {cap:2d} {best:4d} {K:4d} {L:4d} {K / L:5.1f} {s['served']:6.0%} "
              f"{s['vars_mean']:6.1f}/{s['vars_p90']:4.0f}/{s['vars_max']:4d}   {s['with_atoms']:6.0%} "
              f"{s['dmm_mean']:7.1f}/{s['dmm_max']:3d} {s['no_dmm_mean']:9.1f}/{s['no_dmm_max']:3d} "
              f"{s['hub_qubos']:5.0%} {s['dmm_over_emulator']:4d} {s['slot_atoms_dmm']:10.0f}", flush=True)
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"params": {"T": T, "side_m": SIDE_M, "seeds": SEEDS, "max_load": MAX_LOAD},
                   "results": results}, f)
    print(f"  {time.perf_counter() - t0:.0f} s, saved {OUT}")
