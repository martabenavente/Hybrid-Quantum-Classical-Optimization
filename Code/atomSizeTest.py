import json
import os
import time

import numpy as np

import functionsSetup as fs
from buildConflictGraph import adjacent_probability, best_antennas, leakage, LEAKAGE_DB_REALISTIC, FAR_DB_REALISTIC
from buildQUBO import build_antenna_qubo, energy
from checkFixing import hansen_recursive, lift
from dynamic_scenario import DynamicScenario
from greedySolver import assign_users_to_antennas, greedy_oracle
from solveQUBO import solve_qubo, solve_qubo_timeout


def ground_x(Qr):
    """Brute force ground state of a small QUBO (no offset), in chunks of 2^16 states."""
    n = Qr.shape[0]
    best, best_x = np.inf, np.zeros(n)
    for start in range(0, 2 ** n, 2 ** 16):
        X = ((np.arange(start, min(start + 2 ** 16, 2 ** n))[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
        E = np.einsum("si,ij,sj->s", X, Qr, X)
        i = int(np.argmin(E))
        if E[i] < best:
            best, best_x = E[i], X[i]
    return best_x


def exact_energy(qubo, max_live=22):
    """
    Exact optimum energy of the full QUBO: brute force over the live variables after
    the fixing (the fixing keeps the optimum), lifted back. None if too many live.
    """
    Q = qubo["Q"]
    fixed, _, shift, live = hansen_recursive(Q)
    if len(live) > max_live:
        return None
    Qr = Q[np.ix_(live, live)] + np.diag(shift[live])
    return float(energy(qubo, lift(ground_x(Qr), live, fixed, Q.shape[0])))


def layout_check(qubo):
    """
    The problem the atoms encode, as in checkEmbedding.check_one: the reduced QUBO's diagonal plus
    the register couplings s U (s fitted to the QUBO couplings). Returns its ground state's energy in
    the original QUBO and the coupling metrics, or None if fewer than 2 coupled variables.
    """
    from checkEmbedding import coupling_metrics, embed_register, fit_scale
    Q, N = qubo["Q"], qubo["Q"].shape[0]
    fixed, _, shift, live = hansen_recursive(Q)
    Qr = Q[np.ix_(live, live)] + np.diag(shift[live])
    n = len(live)
    iu = np.triu_indices(n, 1)
    c = 2 * Qr[iu]                                   ## coefficient of x_i x_j
    off = Qr - np.diag(np.diag(Qr))
    core = [i for i in range(n) if off[i].any()]     ## BLaDE needs couplings; uncoupled atoms get U = 0
    if len(core) < 2:
        return None
    t0 = time.perf_counter()
    _, U_core, _ = embed_register(Qr[np.ix_(core, core)])
    U = np.zeros((n, n))
    U[np.ix_(core, core)] = U_core
    u = U[iu]
    in_core = np.zeros(n, dtype=bool)
    in_core[core] = True
    edge = c > 0
    su = fit_scale(u, c, np.ones_like(edge)) * u
    metrics = coupling_metrics(c, su, edge, ~edge & in_core[iu[0]] & in_core[iu[1]], float(-np.diag(Qr).min()))
    Q_emb = np.diag(np.diag(Qr)).astype(float)
    Q_emb[iu] = su / 2
    Q_emb[(iu[1], iu[0])] = su / 2
    e_emb = float(energy(qubo, lift(ground_x(Q_emb), live, fixed, N)))
    return {"e_emb": e_emb, "embed_s": time.perf_counter() - t0, **metrics}


def collect(P, seeds):
    """(seed, slot, live, qubo) of every antenna QUBO of the greedy pipeline that keeps atoms."""
    area = (P["side_m"] / 1000) ** 2
    K, L = int(round(P["ue_density"] * area)), int(round(P["ap_density"] * area))
    cons = [leakage(2.0, LEAKAGE_DB_REALISTIC, 5.55, p_adjacent=adjacent_probability(P["capacity"]),
                    far_db=FAR_DB_REALISTIC)]
    out = []
    for seed in seeds:
        snaps = DynamicScenario(L=L, K=K, semilla=seed, channel_Hz=P["carrier_hz"] / P["capacity"],
                                fast_shadow=True).run(P["T"])
        current = {}

        def hook(G, w, cap):
            q = build_antenna_qubo(G, w, None)
            live = len(hansen_recursive(q["Q"])[3])
            if live:
                out.append((seed, current["t"], live, q))
            return greedy_oracle(G, w, cap)

        M_prev = None
        for t, s in enumerate(snaps):
            current["t"] = t
            M_prev, _, _ = assign_users_to_antennas(s, P["capacity"], P["range_m"], M_prev=M_prev, constraints=cons,
                                                    compatible=best_antennas(P["best_aps"]), oracle=hook,
                                                    max_candidates=P["max_qubo_users"])
    return out


if __name__ == "__main__":

    ## TS 22.261 dense urban, as in runPipeline.py
    P = {"side_m": 400.0, "ue_density": 2500, "ap_density": 400, "capacity": 8, "carrier_hz": 100e6,
         "best_aps": 10, "range_m": 300.0, "max_qubo_users": 25, "T": 3}
    SEEDS = [2, 3, 4, 5]
    BANDS = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 20)]
    PER_BAND = 4
    METHOD = "quantum_pre"          ## preprocessing only: the state comes from the atoms
    TIMEOUT_S = 600.0
    OUT = os.path.join("results", "atom_size_test_UE2500_AP400_C8_B10.json")

    fs.squarelength = P["side_m"]
    t0 = time.perf_counter()
    problems = collect(P, SEEDS)
    sizes = np.array([p[2] for p in problems])
    print(f"{len(problems)} QUBOs with atoms from seeds {SEEDS}, T={P['T']} ({time.perf_counter() - t0:.0f} s); "
          f"per band: " + ", ".join(f"{lo}-{hi}: {np.sum((sizes >= lo) & (sizes <= hi))}" for lo, hi in BANDS),
          flush=True)

    rng = np.random.default_rng(0)
    chosen = []
    for lo, hi in BANDS:
        idx = [i for i, p in enumerate(problems) if lo <= p[2] <= hi]
        chosen += [problems[i] for i in sorted(rng.choice(idx, min(PER_BAND, len(idx)), replace=False))]

    MODE = "layout"   ## "sizes": quantum_pre per size band / "pulses": drive shaping options on the failing sizes
                      ## "layout": does the atom register encode a problem with the same optimum?
    if MODE == "layout":
        with open(OUT, encoding="utf-8") as f:
            sized = {r["index"]: r for r in json.load(f)["results"]}
        OUT_L = os.path.join("results", "layout_test_UE2500_AP400_C8_B10.json")
        rows = []
        for i, (seed, slot, live, q) in enumerate(chosen):
            s = sized.get(i, {})
            e_opt = s.get("e_opt") or exact_energy(q)
            chk = layout_check(q)
            if chk is None:
                continue
            r = {"index": i, "seed": int(seed), "slot": slot, "live": live, "e_opt": e_opt, **chk,
                 "layout_optimal": bool(chk["e_emb"] <= e_opt + 1e-6), "layout_ratio": chk["e_emb"] / e_opt}
            if "e_best" in s:          ## the quantum run of the size test, on its own register
                r.update({"quantum_found": s["found"], "quantum_ratio": s["ratio_best"],
                          "quantum_reached_layout_optimum": bool(s["e_best"] <= chk["e_emb"] + 1e-6)})
            rows.append(r)
            print(f"  live {live:2d} (#{i})  layout optimum {'= ours' if r['layout_optimal'] else 'DIFFERENT'} "
                  f"(its energy / ours {r['layout_ratio']:.3f})  residual {chk['residual']:.0%}  "
                  f"fake/weight {chk['fake_vs_weight']:.2f}"
                  + (f"   quantum: {'found ours' if r['quantum_found'] else 'missed'}, "
                     f"{'reached' if r['quantum_reached_layout_optimum'] else 'below'} the layout optimum"
                     if "quantum_found" in r else ""), flush=True)
        with open(OUT_L, "w", encoding="utf-8") as f:
            json.dump({"params": {**P, "seeds": SEEDS}, "results": rows}, f)

        print(f"\n{'atoms':>6s} {'n':>3s} {'layout = ours':>13s} {'layout energy/ours':>18s} {'residual':>8s} "
              f"{'quantum found ours':>18s} {'quantum reached layout opt':>26s}")
        for lo, hi in BANDS:
            R = [r for r in rows if lo <= r["live"] <= hi]
            Rq = [r for r in R if "quantum_found" in r]
            if R:
                print(f"{lo:2d}-{hi:<3d} {len(R):3d} {np.mean([r['layout_optimal'] for r in R]):13.0%} "
                      f"{np.mean([r['layout_ratio'] for r in R]):18.3f} {np.median([r['residual'] for r in R]):8.0%} "
                      f"{np.mean([r['quantum_found'] for r in Rq]) if Rq else 0:18.0%} "
                      f"{np.mean([r['quantum_reached_layout_optimum'] for r in Rq]) if Rq else 0:26.0%}")
        print(f"saved {OUT_L}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

    if MODE == "pulses":
        from qubosolver.solver import DriveShapingConfig
        PULSES = {   ## name: drive shaping config (local_energy_scale with kappa 0.1 is qubo-solver's default)
            "default": DriveShapingConfig(),
            "kappa_0.2": DriveShapingConfig(local_energy_scale_kappa=0.2),
            "kappa_0.4": DriveShapingConfig(local_energy_scale_kappa=0.4),
            "proportional": DriveShapingConfig(algorithm="proportional_diagonal"),
            "bayesian_12": DriveShapingConfig(algorithm="bayesian_search", bayesian_search_n_calls=12),
        }
        PULSE_BANDS, PER_PULSE_BAND = [b for b in BANDS if 8 <= b[0] <= 16], 2
        OUT_P = os.path.join("results", "pulse_test_UE2500_AP400_C8_B10.json")
        subset = [i for lo, hi in PULSE_BANDS
                  for i in [i for i, c in enumerate(chosen) if lo <= c[2] <= hi][:PER_PULSE_BAND]]
        rows = []
        if os.path.exists(OUT_P):
            with open(OUT_P, encoding="utf-8") as f:
                rows = json.load(f)["results"]
        done = {(r["pulse"], r["index"]) for r in rows}
        for name, drive in PULSES.items():
            for i in subset:
                if (name, i) in done:
                    continue
                seed, slot, live, q = chosen[i]
                e_opt = exact_energy(q)
                r = {"pulse": name, "index": i, "seed": int(seed), "slot": slot, "live": live, "e_opt": e_opt}
                t1 = time.perf_counter()
                try:
                    _, meta = solve_qubo_timeout(q, METHOD, 3600.0 if name.startswith("bayesian") else TIMEOUT_S,
                                                 drive_shaping=drive)
                    E, c = np.array(meta.pop("energies")), np.array(meta.pop("counts"))
                    r.update({"atoms": meta["atoms"], "time_s": time.perf_counter() - t1,
                              "found": bool(E.min() <= e_opt + 1e-6),
                              "p_opt": float(c[E <= e_opt + 1e-6].sum() / c.sum()) if len(c) else 0.0,
                              "ratio_best": float(E.min() / e_opt),
                              "ratio_mean": float((E * c).sum() / c.sum() / e_opt) if len(c) else None})
                except TimeoutError:
                    r.update({"timed_out": True, "time_s": time.perf_counter() - t1})
                except Exception as err:          ## e.g. a drive that does not compile on the device
                    r.update({"error": repr(err)[:300], "time_s": time.perf_counter() - t1})
                rows.append(r)
                print(f"  {name:12s} live {live:2d} (#{i})  "
                      + (f"TIMEOUT" if r.get("timed_out") else f"ERROR {r['error'][:80]}" if "error" in r else
                         f"{r['time_s']:6.0f} s  optimum {'FOUND' if r['found'] else 'missed'}  "
                         f"shots on it {r['p_opt']:5.1%}  best/opt {r['ratio_best']:.3f}  "
                         f"mean shot/opt {r['ratio_mean']:.3f}"), flush=True)
                with open(OUT_P + ".tmp", "w", encoding="utf-8") as f:
                    json.dump({"params": {**P, "seeds": SEEDS, "method": METHOD, "subset": subset}, "results": rows}, f)
                os.replace(OUT_P + ".tmp", OUT_P)

        print(f"\n{'pulse':12s} {'n':>3s} {'found':>6s} {'shots on opt':>12s} {'best/opt':>9s} {'mean shot/opt':>13s} "
              f"{'time':>6s} {'failed':>6s}")
        for name in PULSES:
            R = [r for r in rows if r["pulse"] == name]
            ok = [r for r in R if "found" in r]
            print(f"{name:12s} {len(R):3d} {np.mean([r['found'] for r in ok]) if ok else 0:6.0%} "
                  f"{np.mean([r['p_opt'] for r in ok]) if ok else 0:12.1%} "
                  f"{np.mean([r['ratio_best'] for r in ok]) if ok else 0:9.3f} "
                  f"{np.mean([r['ratio_mean'] for r in ok]) if ok else 0:13.3f} "
                  f"{np.median([r['time_s'] for r in R]) if R else 0:5.0f}s {len(R) - len(ok):6d}")
        print(f"saved {OUT_P}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

    def save(results):
        os.makedirs("results", exist_ok=True)
        with open(OUT + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"params": {**P, "seeds": SEEDS, "method": METHOD, "timeout_s": TIMEOUT_S}, "results": results}, f)
        for attempt in range(10):   ## the file can be locked for a moment (editor, sync, antivirus)
            try:
                os.replace(OUT + ".tmp", OUT)
                return
            except OSError:
                time.sleep(2)

    done = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {r["index"]: r for r in json.load(f)["results"] if "index" in r}
    results = []
    for index, (seed, slot, live, q) in enumerate(chosen):   ## index: position in the (seeded) selection
        if index in done:
            results.append(done[index])
            continue
        e_opt = exact_energy(q)
        e_tabu = float(energy(q, solve_qubo(q, "tabu_search")[0]))
        r = {"index": index, "seed": int(seed), "slot": slot, "live": live, "variables": q["Q"].shape[0],
             "e_opt": e_opt, "e_tabu": e_tabu}
        t1 = time.perf_counter()
        try:
            _, meta = solve_qubo_timeout(q, METHOD, TIMEOUT_S)
            E, c = np.array(meta.pop("energies")), np.array(meta.pop("counts"))
            ref = e_opt if e_opt is not None else min(e_tabu, E.min())
            r.update({"atoms": meta["atoms"], "time_s": time.perf_counter() - t1, "shots": int(c.sum()),
                      "distinct": meta["distinct"], "e_best": float(E.min()),
                      "found": bool(E.min() <= ref + 1e-6),
                      "p_opt": float(c[E <= ref + 1e-6].sum() / c.sum()),
                      "ratio_best": float(E.min() / ref),                 ## 1 = optimum (energies are negative)
                      "ratio_mean": float((E * c).sum() / c.sum() / ref)})  ## average shot
        except TimeoutError:
            r.update({"timed_out": True, "time_s": time.perf_counter() - t1})
        results.append(r)
        print(f"  live {live:2d} (seed {seed}, slot {slot})  "
              + (f"TIMEOUT after {TIMEOUT_S:g} s" if r.get("timed_out") else
                 f"{r['time_s']:6.0f} s  optimum {'FOUND' if r['found'] else 'missed'}  "
                 f"shots on it {r['p_opt']:5.1%}  best/opt {r['ratio_best']:.3f}  mean shot/opt {r['ratio_mean']:.3f}  "
                 f"tabu {'= opt' if e_opt is None or e_tabu <= e_opt + 1e-6 else 'above opt'}"), flush=True)
        save(results)
    save(results)                   ## reused results too, so the file always holds the whole selection

    print(f"\n{'atoms':>6s} {'n':>3s} {'found':>6s} {'shots on opt':>12s} {'best/opt':>9s} {'mean shot/opt':>13s} "
          f"{'time':>6s} {'timeouts':>8s}")
    for lo, hi in BANDS:
        R = [r for r in results if lo <= r["live"] <= hi]
        ok = [r for r in R if not r.get("timed_out")]
        if not R:
            continue
        print(f"{lo:2d}-{hi:<3d} {len(R):3d} {np.mean([r['found'] for r in ok]) if ok else 0:6.0%} "
              f"{np.median([r['p_opt'] for r in ok]) if ok else 0:12.1%} "
              f"{np.mean([r['ratio_best'] for r in ok]) if ok else 0:9.3f} "
              f"{np.mean([r['ratio_mean'] for r in ok]) if ok else 0:13.3f} "
              f"{np.median([r['time_s'] for r in R]):5.0f}s {sum(r.get('timed_out', False) for r in R):8d}")
    print(f"saved {OUT}   ({time.perf_counter() - t0:.0f} s)")
