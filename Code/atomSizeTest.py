import itertools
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


def sparsify(qubo, tau):
    """The QUBO without the couplings weaker than tau x the largest weight (2 Q_ij < tau w_max)."""
    Q = qubo["Q"].copy()
    w_max = float(-np.diag(Q).min())
    weak = (2 * np.abs(Q) < tau * w_max) & ~np.eye(len(Q), dtype=bool)
    Q[weak] = 0.0
    return {**qubo, "Q": Q}


def exact_x(qubo):
    """Exact ground state of the full QUBO (brute force over the live variables, lifted back)."""
    Q = qubo["Q"]
    fixed, _, shift, live = hansen_recursive(Q)
    return lift(ground_x(Q[np.ix_(live, live)] + np.diag(shift[live])), live, fixed, Q.shape[0])


def layout_check(qubo, judge=None, config=None):
    """
    The problem the atoms encode, as in checkEmbedding.check_one: the reduced QUBO's diagonal plus
    the register couplings s U (s fitted to the QUBO couplings; it comes out at 2, i.e. U_ij ~ Q_ij,
    so the fit is the scale the drive actually uses). Returns its ground state's energy in the QUBO
    'judge' (default: qubo itself) and the coupling metrics, or None if fewer than 2 coupled variables.
    config: QuantumSolvingConfig for the embedder (default: qubo-solver's, BLaDE). BLaDE is not
    deterministic: each call gives a different register.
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
    _, U_core, _ = embed_register(Qr[np.ix_(core, core)], config)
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
    e_emb = float(energy(judge or qubo, lift(ground_x(Q_emb), live, fixed, N)))
    return {"e_emb": e_emb, "embed_s": time.perf_counter() - t0, **metrics}


def all_states(n):
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1).astype(float)


def dmm_correction(Qr, U, margin):
    """
    New diagonal D for the atoms: as close as possible to Qr's diagonal (sum |D - diag Qr|) such that, with
    the register's couplings c_ij = 2 U_ij (the drive's scale), Qr's ground state x* beats every other state
    by at least 'margin'. Linear program over the 2^n states (n <= ~14). Returns (D, x*) or (None, x*).
    """
    from scipy.optimize import linprog
    n = Qr.shape[0]
    X = all_states(n)
    x_star = X[int(np.argmin(np.einsum("si,ij,sj->s", X, Qr, X)))]
    UU = np.triu(U, 1)
    coup = 2 * np.einsum("si,ij,sj->s", X, UU, X)          ## sum_{i<j} 2 U_ij x_i x_j
    c_star = 2 * x_star @ UU @ x_star
    other = np.any(X != x_star, axis=1)
    ## D.(x - x*) >= margin - (coup(x) - coup(x*))  ->  -(x - x*).D <= coup(x) - coup(x*) - margin
    A_D = -(X[other] - x_star)
    b = coup[other] - c_star - margin
    d0 = np.diag(Qr)
    ## variables [D (n), t (n)], minimise sum t with t >= |D - d0|
    A = np.vstack([np.hstack([A_D, np.zeros((len(b), n))]),
                   np.hstack([np.eye(n), -np.eye(n)]),
                   np.hstack([-np.eye(n), -np.eye(n)])])
    ub = np.concatenate([b, d0, -d0])
    res = linprog(np.concatenate([np.zeros(n), np.ones(n)]), A_ub=A, b_ub=ub,
                  bounds=[(None, None)] * n + [(0, None)] * n, method="highs")
    return (res.x[:n] if res.success else None), x_star


def linear_correction(Qr, U, m):
    """
    Diagonal compensating the register's coupling errors without knowing the optimum: each wrong coupling
    (2 U_ij instead of 2 Q_ij) linearised around occupations m (x_i x_j ~ x_i m_j + x_j m_i - m_i m_j):
    D_i = Q_ii + sum_j 2 (Q_ij - U_ij) m_j. m = 1/2 everywhere is the least-squares fit over all states.
    """
    E = 2 * (Qr - U)
    np.fill_diagonal(E, 0.0)
    return np.diag(Qr) + E @ np.asarray(m, dtype=float)


def register_for(Qr, config=None):
    """qubo-solver's register for Qr: (register, U in variable order, qubit position -> variable index)."""
    import torch
    from qubosolver import Instance, QuantumSolvingConfig
    from qubosolver.solver._embedder import _get_embedder
    config = config or QuantumSolvingConfig()
    reg = _get_embedder(Instance(matrix=torch.tensor(Qr, dtype=torch.float32)), config, backend=None).embed()
    var = [int(i) for i in reg.qubits_ids]                ## bitstring position k <-> variable var[k]
    order = np.argsort(var)
    U = np.asarray(reg.interaction_matrix(), dtype=float)[np.ix_(order, order)]
    return reg, U, var


def run_on_register(D, Qr, reg, var, config=None):
    """
    The atoms on a fixed register, with the drive built from the diagonal D (proportional_diagonal):
    qubo-solver's own compile and backend, without its embedder. Returns (X in variable order, counts, r)
    with r the drive's detuning rescale (1 = the diagonal reached the atoms unscaled).
    """
    import torch
    from qubosolver import Instance, QuantumSolvingConfig, solving
    from qubosolver.drive_shaping import proportional_diagonal
    from qubosolver.drive_shaping._device_specs import detuning_amplitude_ratio, max_virtual_amplitude
    config = config or QuantumSolvingConfig()
    M = Qr.copy()
    np.fill_diagonal(M, D)
    inst = Instance(matrix=torch.tensor(M, dtype=torch.float32))
    drive = proportional_diagonal.build_drive(inst, reg, device=config.device, dmm=True, kappa=1.0)
    program = solving.analog_quantum_sampling.compile(reg, drive, config.device, default_sequence_duration=6000)
    counter = config.backend.run(program).results().final_bitstrings
    X = np.zeros((len(counter), len(var)))
    for row, b in enumerate(counter):
        X[row, var] = [int(ch) for ch in b]
    d = np.abs(0.5 * np.asarray(D))
    omega = min(float(d.max()), max_virtual_amplitude(config.device, reg))
    r = min(1.0, detuning_amplitude_ratio(config.device) * omega * (1 - 1e-3) / float(d.max()))
    return X, np.array(list(counter.values())), r


def collect(P, seeds, stats=None):
    """
    (seed, slot, live, qubo) of every antenna QUBO of the greedy pipeline that keeps atoms.
    stats (dict, optional) gets: calls (all antenna QUBOs), users and unserved (summed over slots).
    """
    area = (P["side_m"] / 1000) ** 2
    K, L = int(round(P["ue_density"] * area)), int(round(P["ap_density"] * area))
    cons = [leakage(2.0, LEAKAGE_DB_REALISTIC, 5.55, p_adjacent=adjacent_probability(P["capacity"]),
                    far_db=FAR_DB_REALISTIC)]
    out = []
    if stats is not None:
        stats.update({"calls": 0, "users": 0, "unserved": 0, "K": K, "L": L})
    for seed in seeds:
        snaps = DynamicScenario(L=L, K=K, semilla=seed, channel_Hz=P["carrier_hz"] / P["capacity"],
                                fast_shadow=True).run(P["T"])
        current = {}

        def hook(G, w, cap):
            q = build_antenna_qubo(G, w, None)
            live = len(hansen_recursive(q["Q"])[3])
            if stats is not None:
                stats["calls"] += 1
            if live:
                out.append((seed, current["t"], live, {**q, "graph": (G.copy(), dict(w))}))   ## graph: for defer
            return greedy_oracle(G, w, cap)

        M_prev = None
        for t, s in enumerate(snaps):
            current["t"] = t
            M_prev, unserved, _ = assign_users_to_antennas(s, P["capacity"], P["range_m"], M_prev=M_prev,
                                                           constraints=cons, compatible=best_antennas(P["best_aps"]),
                                                           oracle=hook, max_candidates=P["max_qubo_users"])
            if stats is not None:
                stats["users"] += len(s["uids"])
                stats["unserved"] += len(unserved)
    return out


def defer_problem(q):
    """The hubs of q deferred as in the pipeline: (q_d, deferred users, atoms after the fixing of q_d)."""
    from solveQUBO import defer_hubs
    G, w = q["graph"]
    G_q, deferred = defer_hubs(G, w)
    q_d = build_antenna_qubo(G_q, w, None)
    return q_d, deferred, len(hansen_recursive(q_d["Q"])[3])


def quantum_with_defer(q, q_d, deferred, drive, method="quantum_pre", timeout_s=600.0):
    """
    The atoms on the deferred QUBO q_d, hubs added back. found_own / ratio_own: against q_d's optimum
    (the atoms' own job); found_full / ratio_full: against the full QUBO's optimum (if <= 22 live).
    """
    from buildQUBO import decode
    from solveQUBO import add_back
    G, w = q["graph"]
    e_own, e_full = exact_energy(q_d), exact_energy(q)
    pos = {u: k for k, u in enumerate(q["users"])}

    def full_energy(x):
        xf = np.zeros(q["Q"].shape[0])
        xf[[pos[u] for u in add_back(G, w, decode(q_d, x), deferred)]] = 1.0
        return energy(q, xf)

    r = {"e_own": e_own, "e_full": e_full}
    t1 = time.perf_counter()
    try:
        _, meta = solve_qubo_timeout(q_d, method, timeout_s, drive_shaping=drive)
    except TimeoutError:
        return {**r, "timed_out": True, "time_s": time.perf_counter() - t1}
    X, c, E = np.array(meta["bitstrings"], dtype=float), np.array(meta["counts"]), np.array(meta["energies"])
    r.update({"atoms": meta["atoms"], "time_s": time.perf_counter() - t1,
              "found_own": bool(E.min() <= e_own + 1e-6),
              "p_own": float(c[E <= e_own + 1e-6].sum() / c.sum()) if len(c) else 0.0,
              "ratio_own": float(E.min() / e_own)})
    if e_full is not None:
        Ef = np.array([full_energy(x) for x in X])
        r.update({"found_full": bool(Ef.min() <= e_full + 1e-6), "ratio_full": float(Ef.min() / e_full)})
    return r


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

    ## Scenario chosen on 18.11 (scenario test): 1250 UEs/km2, 400 APs/km2, C = 4 on 100 MHz, 10 candidates
    P_C4 = {**P, "ue_density": 1250, "ap_density": 400, "capacity": 4, "best_aps": 10}

    MODE = "dmm2"       ## "sizes": quantum_pre per size band / "pulses": drive shaping options on the failing sizes
                      ## "layout": does the atom register encode a problem with the same optimum?
                      ## "sparse": weak couplings dropped before the atoms, everything judged on the full QUBO
                      ## "defer": hubs deferred as in the pipeline (defer_hubs, atoms, add_back), judged on the full QUBO
                      ## "threshold": with defer, up to 10 problems per atom count (after defer), 3 runs each
                      ## "scenarios": channels x candidates; atoms sent after defer, then a sample on the emulator
                      ## "embedders": layout methods compared on the deferred problems of P_C4 (no emulator)
                      ## "dmm": per-atom detunings corrected for the register's couplings, same register both ways
                      ## "dmm2": corrections that do not need the optimum, against plain and the "dmm" upper bound
    if MODE == "dmm2":
        SEEDS_M, PER_SIZE, SIZES_M = list(range(2, 12)), 6, range(3, 13)   ## same selection as "dmm"
        OUT_M2 = os.path.join("results", "dmm2_test_UE1250_AP400_C4_B10.json")
        pool = []
        for seed, slot, live, q in collect(P_C4, SEEDS_M):
            q_d, deferred, n = defer_problem(q)
            if n in SIZES_M:
                pool.append((n, q_d))
        rng = np.random.default_rng(4)
        picked = []
        for n in SIZES_M:
            idx = [i for i, p in enumerate(pool) if p[0] == n]
            picked += sorted(rng.choice(idx, min(PER_SIZE, len(idx)), replace=False).tolist()) if idx else []
        METHODS = ["plain", "average", "marginals", "best_shot", "upper_bound"]
        rows = []
        if os.path.exists(OUT_M2):
            with open(OUT_M2, encoding="utf-8") as f:
                rows = json.load(f)["results"]
        done = {r["pool_index"] for r in rows}
        for i in picked:
            if i in done:
                continue
            n, q_d = pool[i]
            Q, N = q_d["Q"], q_d["Q"].shape[0]
            fixed, _, shift, live = hansen_recursive(Q)
            Qr = Q[np.ix_(live, live)] + np.diag(shift[live])
            E_all = np.sort(np.einsum("si,ij,sj->s", all_states(n), Qr, all_states(n)))
            reg, U, var = register_for(Qr)
            x_star = ground_x(Qr)
            e_own = float(energy(q_d, lift(x_star, live, fixed, N)))
            r = {"pool_index": i, "atoms": n}

            def run(name, D):
                X, c, rescale = run_on_register(D, Qr, reg, var)
                E = energy(q_d, np.array([lift(x, live, fixed, N) for x in X]))
                r.update({f"{name}_found": bool(E.min() <= e_own + 1e-6),
                          f"{name}_p": float(c[E <= e_own + 1e-6].sum() / c.sum()),
                          f"{name}_ratio": float(E.min() / e_own), f"{name}_rescale": rescale,
                          f"{name}_size": float(np.abs(D - np.diag(Qr)).sum() / np.abs(np.diag(Qr)).sum())})
                return X, c, E

            X0, c0, E0 = run("plain", np.diag(Qr))
            run("average", linear_correction(Qr, U, np.full(n, 0.5)))
            run("marginals", linear_correction(Qr, U, (X0 * c0[:, None]).sum(0) / c0.sum()))
            run("best_shot", linear_correction(Qr, U, X0[int(np.argmin(E0))]))
            D_ub, _ = dmm_correction(Qr, U, float(E_all[1] - E_all[0]))
            if D_ub is not None:
                run("upper_bound", D_ub)
            rows.append(r)
            print(f"  {n:2d} atoms (#{i})  " + "  ".join(
                f"{m}: {'FOUND' if r[f'{m}_found'] else 'missed'} {r[f'{m}_p']:.0%}" for m in METHODS if f"{m}_found" in r),
                flush=True)
            with open(OUT_M2 + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"params": {**P_C4, "seeds": SEEDS_M}, "results": rows}, f)
            os.replace(OUT_M2 + ".tmp", OUT_M2)

        print(f"\n{'atoms':>5s} {'n':>3s} " + " ".join(f"{m:>22s}" for m in METHODS))
        print(f"{'':>9s} " + " ".join(f"{'found / shots on opt':>22s}" for m in METHODS))
        for lo, hi in [(3, 5), (6, 8), (9, 10), (11, 12), (3, 12)]:
            R = [r for r in rows if lo <= r["atoms"] <= hi]
            if R:
                cells = []
                for m in METHODS:
                    M_ = [r for r in R if f"{m}_found" in r]
                    cells.append(f"{sum(r[f'{m}_found'] for r in M_):>4d}/{len(M_):<3d} {np.median([r[f'{m}_p'] for r in M_]):6.1%}"
                                 if M_ else "")
                print(f"{lo:2d}-{hi:<2d} {len(R):3d} " + " ".join(f"{c:>22s}" for c in cells))
        for m in METHODS:
            M_ = [r for r in rows if f"{m}_rescale" in r]
            print(f"  {m:12s} correction size median {np.median([r[f'{m}_size'] for r in M_]):.0%}, "
                  f"rescaled by the device in {sum(r[f'{m}_rescale'] < 0.999 for r in M_)}/{len(M_)}")
        print(f"saved {OUT_M2}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

    if MODE == "dmm":
        SEEDS_M, PER_SIZE, SIZES_M = list(range(2, 12)), 6, range(3, 13)   ## 3-5 atoms: control of the custom path
        OUT_M = os.path.join("results", "dmm_test_UE1250_AP400_C4_B10.json")
        pool = []
        for seed, slot, live, q in collect(P_C4, SEEDS_M):
            q_d, deferred, n = defer_problem(q)
            if n in SIZES_M:
                pool.append((n, q_d))
        rng = np.random.default_rng(4)
        picked = []
        for n in SIZES_M:
            idx = [i for i, p in enumerate(pool) if p[0] == n]
            picked += sorted(rng.choice(idx, min(PER_SIZE, len(idx)), replace=False).tolist()) if idx else []
        print(f"{len(pool)} deferred problems with {SIZES_M[0]}-{SIZES_M[-1]} atoms; {len(picked)} picked", flush=True)

        rows = []
        if os.path.exists(OUT_M):
            with open(OUT_M, encoding="utf-8") as f:
                rows = json.load(f)["results"]
        done = {r["pool_index"] for r in rows}
        for i in picked:
            if i in done:
                continue
            n, q_d = pool[i]
            Q, N = q_d["Q"], q_d["Q"].shape[0]
            fixed, _, shift, live = hansen_recursive(Q)
            Qr = Q[np.ix_(live, live)] + np.diag(shift[live])
            E_all = np.sort(np.einsum("si,ij,sj->s", all_states(n), Qr, all_states(n)))
            gap = float(E_all[1] - E_all[0])               ## best vs second best state of the real problem
            reg, U, var = register_for(Qr)
            D_fix, x_star = dmm_correction(Qr, U, gap)
            e_own = float(energy(q_d, lift(x_star, live, fixed, N)))
            ## the atoms' problem with the original diagonal: is its optimum ours?
            Q_emb = np.diag(np.diag(Qr)) + np.triu(U, 1) + np.triu(U, 1).T
            layout_ok = bool(np.all(ground_x(Q_emb) == x_star))
            r = {"pool_index": i, "atoms": n, "gap": gap, "layout_optimal": layout_ok,
                 "correction_found": D_fix is not None,
                 "correction_size": float(np.abs(D_fix - np.diag(Qr)).sum() / np.abs(np.diag(Qr)).sum())
                 if D_fix is not None else None}
            for name, D in [("plain", np.diag(Qr)), ("corrected", D_fix)]:
                if D is None:
                    continue
                t1 = time.perf_counter()
                X, c, rescale = run_on_register(D, Qr, reg, var)
                E = energy(q_d, np.array([lift(x, live, fixed, N) for x in X]))
                r.update({f"{name}_found": bool(E.min() <= e_own + 1e-6),
                          f"{name}_p": float(c[E <= e_own + 1e-6].sum() / c.sum()),
                          f"{name}_ratio": float(E.min() / e_own), f"{name}_rescale": rescale,
                          f"{name}_time_s": time.perf_counter() - t1})
            rows.append(r)
            print(f"  {n:2d} atoms (#{i})  layout optimum {'ours' if layout_ok else 'DIFFERENT'}  "
                  + (f"correction {r['correction_size']:.0%} of the diagonal  " if D_fix is not None else "no correction  ")
                  + f"plain: {'FOUND' if r['plain_found'] else 'missed'} ({r['plain_p']:.1%})"
                  + (f"  corrected: {'FOUND' if r['corrected_found'] else 'missed'} ({r['corrected_p']:.1%}, "
                     f"rescale {r['corrected_rescale']:.2f})" if D_fix is not None else ""), flush=True)
            with open(OUT_M + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"params": {**P_C4, "seeds": SEEDS_M}, "results": rows}, f)
            os.replace(OUT_M + ".tmp", OUT_M)

        print(f"\n{'atoms':>5s} {'n':>3s} {'layout ok':>9s} {'plain found':>11s} {'plain shots':>11s} "
              f"{'corrected found':>15s} {'corrected shots':>15s} {'correction':>10s} {'rescaled':>8s}")
        for n in SIZES_M:
            R = [r for r in rows if r["atoms"] == n]
            C = [r for r in R if "corrected_found" in r]
            if R:
                print(f"{n:5d} {len(R):3d} {np.mean([r['layout_optimal'] for r in R]):9.0%} "
                      f"{np.mean([r['plain_found'] for r in R]):11.0%} {np.median([r['plain_p'] for r in R]):11.1%} "
                      f"{np.mean([r['corrected_found'] for r in C]) if C else 0:15.0%} "
                      f"{np.median([r['corrected_p'] for r in C]) if C else 0:15.1%} "
                      f"{np.median([r['correction_size'] for r in C]) if C else 0:10.0%} "
                      f"{sum(r['corrected_rescale'] < 0.999 for r in C):8d}")
        print(f"saved {OUT_M}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

    if MODE == "embedders":
        from qubosolver import QuantumSolvingConfig
        from qubosolver.solver.config.embedding import Config as EmbeddingConfig
        EMBEDDERS = {
            "blade_200": EmbeddingConfig(),                                  ## qubo-solver's default
            "blade_1000": EmbeddingConfig(blade_steps_per_round=1000),
            "greedy_tri": EmbeddingConfig(algorithm="greedy_layout", greedy_layout_lattice="triangular"),
            "greedy_square": EmbeddingConfig(algorithm="greedy_layout", greedy_layout_lattice="square"),
        }
        SEEDS_E, PER_SIZE = list(range(2, 12)), 6
        OUT_E = os.path.join("results", "embedder_test_UE1250_AP400_C4_B10.json")
        pool = []
        for seed, slot, live, q in collect(P_C4, SEEDS_E):
            q_d, deferred, n = defer_problem(q)
            if 6 <= n <= 12:
                pool.append((n, q_d))
        rng = np.random.default_rng(3)
        picked = []
        for n in range(6, 13):
            idx = [i for i, p in enumerate(pool) if p[0] == n]
            picked += sorted(rng.choice(idx, min(PER_SIZE, len(idx)), replace=False).tolist()) if idx else []
        print(f"{len(pool)} deferred problems with 6-12 atoms; {len(picked)} picked", flush=True)
        rows = []
        for i in picked:
            n, q_d = pool[i]
            e_own = exact_energy(q_d)
            for name, emb in EMBEDDERS.items():
                try:
                    chk = layout_check(q_d, config=QuantumSolvingConfig(embedding=emb))
                except Exception as err:     ## e.g. a lattice too small for the problem
                    rows.append({"embedder": name, "pool_index": i, "atoms": n, "error": repr(err)[:200]})
                    continue
                if chk is None:
                    continue
                rows.append({"embedder": name, "pool_index": i, "atoms": n, "residual": chk["residual"],
                             "fake_vs_weight": chk["fake_vs_weight"], "embed_s": chk["embed_s"],
                             "layout_optimal": bool(chk["e_emb"] <= e_own + 1e-6),
                             "layout_ratio": chk["e_emb"] / e_own})
        with open(OUT_E, "w", encoding="utf-8") as f:
            json.dump({"params": {**P_C4, "seeds": SEEDS_E}, "results": rows}, f)
        print(f"\n{'embedder':14s} {'atoms':>5s} {'n':>3s} {'right optimum':>13s} {'opt energy/ours':>15s} "
              f"{'residual':>8s} {'errors':>6s} {'time':>5s}")
        for name in EMBEDDERS:
            for lo, hi in [(6, 7), (8, 9), (10, 12), (6, 12)]:
                R = [r for r in rows if r["embedder"] == name and lo <= r["atoms"] <= hi]
                ok = [r for r in R if "error" not in r]
                if R:
                    print(f"{name:14s} {lo:2d}-{hi:<2d} {len(ok):3d} {np.mean([r['layout_optimal'] for r in ok]):13.0%} "
                          f"{np.mean([r['layout_ratio'] for r in ok]):15.3f} {np.median([r['residual'] for r in ok]):8.0%} "
                          f"{len(R) - len(ok):6d} {np.median([r['embed_s'] for r in ok]):4.1f}s")
        print(f"saved {OUT_E}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

    if MODE == "scenarios":
        from qubosolver.solver import DriveShapingConfig
        DRIVE = DriveShapingConfig(algorithm="proportional_diagonal")
        UE, AP = 1250, 400                    ## users and antennas per km2: load 0.78 at C=4, 0.52 at C=6
        CAPACITIES, CANDIDATES = [4, 6], [3, 5, 10]
        SEEDS_S, SAMPLE = list(range(2, 12)), 30
        ## Own optimum found per run, by atoms sent (threshold test, C=8, 2500 UEs/km2); 1-5 atoms: all found
        RELIABLE = {6: 0.93, 7: 0.87, 8: 0.77, 9: 0.60, 10: 0.63, 11: 0.47, 12: 0.27}
        OUT_C = os.path.join("results", f"scenario_test_UE{UE}_AP{AP}.json")
        out = []
        if os.path.exists(OUT_C):
            with open(OUT_C, encoding="utf-8") as f:
                out = json.load(f)["scenarios"]
        done = {(s["capacity"], s["best_aps"]) for s in out}
        for cap, best in itertools.product(CAPACITIES, CANDIDATES):
            if (cap, best) in done:
                continue
            Pc = {**P, "ue_density": UE, "ap_density": AP, "capacity": cap, "best_aps": best}
            stats = {}
            problems = collect(Pc, SEEDS_S, stats)
            sent = []                         ## (atoms after defer, problem, q_d, deferred)
            for p in problems:
                q_d, deferred, n = defer_problem(p[3])
                sent.append((n, p, q_d, deferred))
            n_sent = np.array([s[0] for s in sent])
            on_atoms = n_sent[n_sent > 0]
            expected = (sum(RELIABLE.get(n, 0.0 if n > 12 else 1.0) for n in on_atoms) / len(on_atoms)
                        if len(on_atoms) else None)
            s = {"capacity": cap, "best_aps": best, "channel_mhz": P["carrier_hz"] / cap / 1e6,
                 "K": stats["K"], "L": stats["L"], "load": UE / (cap * AP),
                 "served": 1 - stats["unserved"] / stats["users"], "qubos": stats["calls"],
                 "with_atoms_before_defer": len(problems), "with_atoms": int(len(on_atoms)),
                 "atoms_hist": {int(n): int(np.sum(on_atoms == n)) for n in np.unique(on_atoms)},
                 "over_10": int(np.sum(on_atoms > 10)), "expected_found": expected, "sample": []}
            print(f"\nC={cap} ({s['channel_mhz']:.1f} MHz), {best} candidates: K={s['K']}, L={s['L']}, "
                  f"load {s['load']:.2f}, served {s['served']:.1%}; {s['qubos']} antenna QUBOs, "
                  f"{s['with_atoms']} send atoms after defer ({s['with_atoms_before_defer']} before), "
                  f"atoms sent {dict(sorted(s['atoms_hist'].items()))}, over 10: {s['over_10']}"
                  + (f", expected own optimum found {expected:.0%}" if expected is not None else ""), flush=True)

            rng = np.random.default_rng(2)
            idx = [i for i, x in enumerate(sent) if x[0] > 0]
            for i in sorted(rng.choice(idx, min(SAMPLE, len(idx)), replace=False).tolist()) if idx else []:
                n, (seed, slot, live, q), q_d, deferred = sent[i]
                r = {"seed": int(seed), "slot": slot, "live": live, "atoms_sent": n, "deferred": len(deferred),
                     **quantum_with_defer(q, q_d, deferred, DRIVE, METHOD, TIMEOUT_S)}
                s["sample"].append(r)
                print(f"    {n:2d} atoms ({len(deferred)} hubs deferred)  "
                      + ("TIMEOUT" if r.get("timed_out") else
                         f"own optimum {'FOUND' if r['found_own'] else 'missed'} (best/opt {r['ratio_own']:.3f})  "
                         + (f"full optimum {'found' if r['found_full'] else 'missed'}  " if "found_full" in r else "")
                         + f"{r['time_s']:.0f} s"), flush=True)
            out.append(s)
            with open(OUT_C + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"params": {**P, "ue_density": UE, "ap_density": AP, "seeds": SEEDS_S,
                                      "drive": "proportional_diagonal"}, "scenarios": out}, f)
            os.replace(OUT_C + ".tmp", OUT_C)

        print(f"\n{'C':>2s} {'cand':>4s} {'served':>6s} {'QUBOs':>6s} {'to atoms':>8s} {'max atoms':>9s} {'over 10':>7s} "
              f"{'expected':>8s} {'sample':>6s} {'own found':>9s} {'full found':>10s} {'time':>5s}")
        for s in out:
            S = [r for r in s["sample"] if "found_own" in r]
            F = [r["found_full"] for r in S if "found_full" in r]
            hist = s["atoms_hist"]
            print(f"{s['capacity']:2d} {s['best_aps']:4d} {s['served']:6.1%} {s['qubos']:6d} "
                  f"{s['with_atoms'] / s['qubos']:8.1%} {max(map(int, hist)) if hist else 0:9d} {s['over_10']:7d} "
                  f"{s['expected_found'] if s['expected_found'] is not None else 1:8.0%} {len(S):6d} "
                  f"{np.mean([r['found_own'] for r in S]) if S else 0:9.0%} {np.mean(F) if F else 0:10.0%} "
                  f"{np.median([r['time_s'] for r in S]) if S else 0:4.0f}s")
        print(f"saved {OUT_C}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

    if MODE == "threshold":
        from qubosolver.solver import DriveShapingConfig
        from buildQUBO import decode
        from solveQUBO import add_back, defer_hubs
        DRIVE = DriveShapingConfig(algorithm="proportional_diagonal")
        SEEDS_T, SIZES, PER_SIZE, REPEATS = list(range(2, 12)), range(6, 14), 10, 3
        OUT_T = os.path.join("results", "threshold_test_UE2500_AP400_C8_B10.json")

        pool = []                       ## (seed, slot, live before, live after defer, q, q_d, deferred)
        for seed, slot, live, q in collect(P, SEEDS_T):
            G, w = q["graph"]
            G_q, deferred = defer_hubs(G, w)
            q_d = build_antenna_qubo(G_q, w, None)
            pool.append((seed, slot, live, len(hansen_recursive(q_d["Q"])[3]), q, q_d, deferred))
        n_after = np.array([p[3] for p in pool])
        print(f"{len(pool)} QUBOs from seeds {SEEDS_T}; atoms after defer: "
              + ", ".join(f"{n}: {np.sum(n_after == n)}" for n in SIZES), flush=True)
        rng = np.random.default_rng(1)
        picked = []
        for n in SIZES:
            idx = [i for i, p in enumerate(pool) if p[3] == n]
            picked += sorted(rng.choice(idx, min(PER_SIZE, len(idx)), replace=False).tolist())

        rows = []
        if os.path.exists(OUT_T):
            with open(OUT_T, encoding="utf-8") as f:
                rows = json.load(f)["results"]
        done = {(r["pool_index"], r["rep"]) for r in rows}
        for i in picked:
            seed, slot, live, live_d, q, q_d, deferred = pool[i]
            G, w = q["graph"]
            e_own = exact_energy(q_d)                   ## the problem the atoms get
            e_full = exact_energy(q)                    ## None above 22 live variables
            pos = {u: k for k, u in enumerate(q["users"])}
            for rep in range(REPEATS):
                if (i, rep) in done:
                    continue
                r = {"pool_index": i, "rep": rep, "seed": int(seed), "slot": slot, "live": live, "atoms_sent": live_d,
                     "deferred": len(deferred), "e_own": e_own, "e_full": e_full}
                t1 = time.perf_counter()
                try:
                    _, meta = solve_qubo_timeout(q_d, METHOD, TIMEOUT_S, drive_shaping=DRIVE)
                    X, c = np.array(meta["bitstrings"], dtype=float), np.array(meta["counts"])
                    E = np.array(meta["energies"])
                    r.update({"atoms": meta["atoms"], "time_s": time.perf_counter() - t1,
                              "found_own": bool(E.min() <= e_own + 1e-6),
                              "p_own": float(c[E <= e_own + 1e-6].sum() / c.sum()) if len(c) else 0.0,
                              "ratio_own": float(E.min() / e_own)})
                    if e_full is not None:              ## hubs added back, judged on the full QUBO
                        def full_energy(x):
                            xf = np.zeros(q["Q"].shape[0])
                            xf[[pos[u] for u in add_back(G, w, decode(q_d, x), deferred)]] = 1.0
                            return energy(q, xf)
                        Ef = np.array([full_energy(x) for x in X])
                        r.update({"found_full": bool(Ef.min() <= e_full + 1e-6), "ratio_full": float(Ef.min() / e_full)})
                except TimeoutError:
                    r.update({"timed_out": True, "time_s": time.perf_counter() - t1})
                rows.append(r)
                print(f"  {live_d:2d} atoms (#{i}, run {rep + 1})  "
                      + ("TIMEOUT" if r.get("timed_out") else
                         f"own optimum {'FOUND' if r['found_own'] else 'missed'} ({r['p_own']:.1%} of shots, "
                         f"best/opt {r['ratio_own']:.3f})  "
                         + (f"full optimum {'found' if r['found_full'] else 'missed'}  " if "found_full" in r else "")
                         + f"{r['time_s']:.0f} s"), flush=True)
                with open(OUT_T + ".tmp", "w", encoding="utf-8") as f:
                    json.dump({"params": {**P, "seeds": SEEDS_T, "drive": "proportional_diagonal",
                                          "repeats": REPEATS}, "results": rows}, f)
                os.replace(OUT_T + ".tmp", OUT_T)

        print(f"\n{'atoms':>5s} {'problems':>8s} {'runs':>4s} {'own opt found':>13s} {'every run':>9s} {'no run':>6s} "
              f"{'shots on it':>11s} {'best/opt':>8s} {'full opt found':>14s} {'time':>5s}")
        for n in SIZES:
            R = [r for r in rows if r["atoms_sent"] == n and "found_own" in r]
            if not R:
                continue
            per = {}
            for r in R:
                per.setdefault(r["pool_index"], []).append(r["found_own"])
            F = [r["found_full"] for r in R if "found_full" in r]
            print(f"{n:5d} {len(per):8d} {len(R):4d} {np.mean([r['found_own'] for r in R]):13.0%} "
                  f"{sum(all(v) for v in per.values()):9d} {sum(not any(v) for v in per.values()):6d} "
                  f"{np.median([r['p_own'] for r in R]):11.1%} {np.mean([r['ratio_own'] for r in R]):8.3f} "
                  f"{np.mean(F) if F else 0:14.0%} {np.median([r['time_s'] for r in R]):4.0f}s")
        print(f"saved {OUT_T}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

    if MODE == "defer":
        from qubosolver.solver import DriveShapingConfig
        from buildQUBO import decode
        from solveQUBO import add_back, defer_hubs
        DRIVE = DriveShapingConfig(algorithm="proportional_diagonal")
        OUT_D = os.path.join("results", "defer_test_UE2500_AP400_C8_B10.json")

        def full_x(q, users):
            """0/1 vector of the full QUBO with these users selected."""
            pos = {u: k for k, u in enumerate(q["users"])}
            x = np.zeros(q["Q"].shape[0])
            x[[pos[u] for u in users]] = 1.0
            return x

        rows = []
        if os.path.exists(OUT_D):
            with open(OUT_D, encoding="utf-8") as f:
                rows = json.load(f)["results"]
        done = {r["index"] for r in rows}
        for i, (seed, slot, live, q) in enumerate(chosen):
            if i in done:
                continue
            G, w = q["graph"]
            G_q, deferred = defer_hubs(G, w)
            q_d = build_antenna_qubo(G_q, w, None)
            live_d = len(hansen_recursive(q_d["Q"])[3])
            e_opt = exact_energy(q)
            ## defer alone: the deferred problem solved exactly, hubs added back, judged on the full QUBO
            e_defer = float(energy(q, full_x(q, add_back(G, w, decode(q_d, exact_x(q_d)), deferred))))
            r = {"index": i, "seed": int(seed), "slot": slot, "live": live, "deferred": len(deferred),
                 "live_deferred": live_d, "e_opt": e_opt, "defer_opt_ratio": e_defer / e_opt}
            chk = layout_check(q_d) if live_d >= 2 else None
            if chk is not None:            ## layout of the deferred problem, against its own optimum
                r.update({"layout_ratio": chk["e_emb"] / exact_energy(q_d), "residual": chk["residual"]})
            t1 = time.perf_counter()
            if live_d:
                try:
                    _, meta = solve_qubo_timeout(q_d, METHOD, TIMEOUT_S, drive_shaping=DRIVE)
                    X, c = np.array(meta["bitstrings"], dtype=float), np.array(meta["counts"])
                    E = np.array([energy(q, full_x(q, add_back(G, w, decode(q_d, x), deferred))) for x in X])
                    r.update({"atoms": meta["atoms"], "time_s": time.perf_counter() - t1,
                              "found": bool(E.min() <= e_opt + 1e-6),
                              "p_opt": float(c[E <= e_opt + 1e-6].sum() / c.sum()) if len(c) else 0.0,
                              "ratio_best": float(E.min() / e_opt),
                              "ratio_mean": float((E * c).sum() / c.sum() / e_opt) if len(c) else None})
                except TimeoutError:
                    r.update({"timed_out": True, "time_s": time.perf_counter() - t1})
            else:                          ## after defer, the fixing solves the rest alone
                r.update({"atoms": 0, "time_s": 0.0, "found": r["defer_opt_ratio"] >= 1 - 1e-9,
                          "p_opt": 1.0 if r["defer_opt_ratio"] >= 1 - 1e-9 else 0.0,
                          "ratio_best": r["defer_opt_ratio"], "ratio_mean": r["defer_opt_ratio"]})
            rows.append(r)
            print(f"  live {live:2d} -> {live_d:2d} after deferring {len(deferred):2d} hubs (#{i})  "
                  f"defer optimum/ours {r['defer_opt_ratio']:.3f}  layout/own opt {r.get('layout_ratio', float('nan')):.3f}  "
                  + ("TIMEOUT" if r.get("timed_out") else
                     f"quantum {'FOUND' if r['found'] else 'missed'} (best/opt {r['ratio_best']:.3f}, "
                     f"shots on opt {r['p_opt']:.1%}, {r['time_s']:.0f} s)"), flush=True)
            with open(OUT_D + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"params": {**P, "seeds": SEEDS, "drive": "proportional_diagonal"}, "results": rows}, f)
            os.replace(OUT_D + ".tmp", OUT_D)

        print(f"\n{'atoms':>6s} {'n':>3s} {'hubs deferred':>13s} {'atoms left':>10s} {'defer opt/ours':>14s} "
              f"{'layout/own opt':>14s} {'quantum found':>13s} {'best/opt':>8s} {'time':>5s}")
        for lo, hi in BANDS:
            R = [r for r in rows if lo <= r["live"] <= hi]
            ok = [r for r in R if "found" in r]
            L_ = [r["layout_ratio"] for r in R if "layout_ratio" in r]
            if R:
                print(f"{lo:2d}-{hi:<3d} {len(R):3d} {np.mean([r['deferred'] for r in R]):13.1f} "
                      f"{np.mean([r['live_deferred'] for r in R]):10.1f} "
                      f"{np.mean([r['defer_opt_ratio'] for r in R]):14.3f} {np.mean(L_) if L_ else 1.0:14.3f} "
                      f"{np.mean([r['found'] for r in ok]) if ok else 0:13.0%} "
                      f"{np.mean([r['ratio_best'] for r in ok]) if ok else 0:8.3f} "
                      f"{np.median([r['time_s'] for r in R]):4.0f}s")
        print(f"saved {OUT_D}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

    if MODE == "sparse":
        from qubosolver.solver import DriveShapingConfig
        TAUS = [0.0, 0.05, 0.1, 0.2]   ## dropped: couplings below tau x largest weight (0, 23, 51, 76% of them)
        DRIVE = DriveShapingConfig(algorithm="proportional_diagonal")   ## best and fastest in the pulse test
        OUT_S = os.path.join("results", "sparse_test_UE2500_AP400_C8_B10.json")
        rows = []
        if os.path.exists(OUT_S):
            with open(OUT_S, encoding="utf-8") as f:
                rows = json.load(f)["results"]
        done = {(r["tau"], r["index"]) for r in rows}
        for tau in TAUS:
            for i, (seed, slot, live, q) in enumerate(chosen):
                if (tau, i) in done:
                    continue
                qs = sparsify(q, tau)
                e_opt = exact_energy(q)
                live_s = len(hansen_recursive(qs["Q"])[3])
                r = {"tau": tau, "index": i, "seed": int(seed), "slot": slot, "live": live, "live_sparse": live_s,
                     "e_opt": e_opt,
                     ## cost of dropping couplings alone: the sparse problem's optimum, judged on the full QUBO
                     "sparse_opt_ratio": float(energy(q, exact_x(qs)) / e_opt)}
                chk = layout_check(qs, judge=q) if live_s >= 2 else None
                if chk is not None:
                    r.update({"layout_ratio": chk["e_emb"] / e_opt, "residual": chk["residual"]})
                t1 = time.perf_counter()
                if live_s:
                    try:
                        _, meta = solve_qubo_timeout(qs, METHOD, TIMEOUT_S, drive_shaping=DRIVE)
                        X, c = np.array(meta["bitstrings"], dtype=float), np.array(meta["counts"])
                        E = energy(q, X)                       ## the shots judged on the full QUBO
                        r.update({"atoms": meta["atoms"], "time_s": time.perf_counter() - t1,
                                  "found": bool(E.min() <= e_opt + 1e-6),
                                  "p_opt": float(c[E <= e_opt + 1e-6].sum() / c.sum()) if len(c) else 0.0,
                                  "ratio_best": float(E.min() / e_opt),
                                  "ratio_mean": float((E * c).sum() / c.sum() / e_opt) if len(c) else None})
                    except TimeoutError:
                        r.update({"timed_out": True, "time_s": time.perf_counter() - t1})
                else:                                          ## the fixing solves the sparse problem alone
                    r.update({"atoms": 0, "time_s": 0.0, "found": r["sparse_opt_ratio"] >= 1 - 1e-9,
                              "p_opt": 1.0 if r["sparse_opt_ratio"] >= 1 - 1e-9 else 0.0,
                              "ratio_best": r["sparse_opt_ratio"], "ratio_mean": r["sparse_opt_ratio"]})
                rows.append(r)
                print(f"  tau {tau:4.2f}  live {live:2d}->{live_s:2d} (#{i})  sparse optimum/ours "
                      f"{r['sparse_opt_ratio']:.3f}  layout/ours {r.get('layout_ratio', float('nan')):.3f}  "
                      + ("TIMEOUT" if r.get("timed_out") else
                         f"quantum {'FOUND' if r['found'] else 'missed'} (best/opt {r['ratio_best']:.3f}, "
                         f"shots on opt {r['p_opt']:.1%}, {r['time_s']:.0f} s)"), flush=True)
                with open(OUT_S + ".tmp", "w", encoding="utf-8") as f:
                    json.dump({"params": {**P, "seeds": SEEDS, "taus": TAUS, "drive": "proportional_diagonal"},
                               "results": rows}, f)
                os.replace(OUT_S + ".tmp", OUT_S)

        for tau in TAUS:
            print(f"\ntau {tau}: {'atoms':>6s} {'n':>3s} {'atoms left':>10s} {'sparse opt/ours':>15s} "
                  f"{'layout opt/ours':>15s} {'quantum found':>13s} {'best/opt':>8s} {'time':>5s}")
            for lo, hi in BANDS:
                R = [r for r in rows if r["tau"] == tau and lo <= r["live"] <= hi]
                ok = [r for r in R if "found" in r]
                L_ = [r["layout_ratio"] for r in R if "layout_ratio" in r]
                if R:
                    print(f"         {lo:2d}-{hi:<3d} {len(R):3d} {np.mean([r['live_sparse'] for r in R]):10.1f} "
                          f"{np.mean([r['sparse_opt_ratio'] for r in R]):15.3f} "
                          f"{np.mean(L_) if L_ else 1.0:15.3f} "
                          f"{np.mean([r['found'] for r in ok]) if ok else 0:13.0%} "
                          f"{np.mean([r['ratio_best'] for r in ok]) if ok else 0:8.3f} "
                          f"{np.median([r['time_s'] for r in R]):4.0f}s")
        print(f"saved {OUT_S}   ({time.perf_counter() - t0:.0f} s)")
        raise SystemExit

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
