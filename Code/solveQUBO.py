import itertools
import json
import logging
import os
import time
import warnings

import numpy as np

from buildQUBO import antenna_objective, build_antenna_qubo, decode, energy

logging.disable(logging.INFO)


def brute_force(qubo, max_vars=22):
    """Returns (x, energy)."""
    N = qubo["Q"].shape[0]
    if N > max_vars:
        raise ValueError(f"{N} variables, brute force limited to {max_vars}")
    if N == 0:
        return np.zeros(0), qubo["offset"]
    best_x, best_e = None, np.inf
    for start in range(0, 2 ** N, 2 ** 16):
        ids = np.arange(start, min(start + 2 ** 16, 2 ** N))
        X = ((ids[:, None] >> np.arange(N)[None, :]) & 1).astype(float)
        E = energy(qubo, X)
        i = int(np.argmin(E))
        if E[i] < best_e:
            best_x, best_e = X[i], float(E[i])
    return best_x, best_e


def linear_correction(Qr, U, m):
    """
    Diagonal compensating the register's coupling errors without knowing the optimum: each wrong coupling
    (2 U_ij instead of 2 Q_ij) linearised around occupations m (x_i x_j ~ x_i m_j + x_j m_i - m_i m_j):
    D_i = Q_ii + sum_j 2 (Q_ij - U_ij) m_j. Around a state m (0/1), the atoms' problem then matches Qr
    for the flips of single users; m = 1/2 everywhere is the least-squares fit over all states.
    """
    E = 2 * (Qr - U)
    np.fill_diagonal(E, 0.0)
    return np.diag(Qr) + E @ np.asarray(m, dtype=float)


def register_for(Qr, config=None):
    """
    qubo-solver's register for Qr: (register, U in variable order, qubit position -> variable index).
    U comes in the QUBO's units (U_ij ~ Q_ij). BLaDE is not deterministic and depends on the diagonal,
    so a correction is only valid on the register it was computed for.
    """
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


def solve_two_pass(qubo, min_atoms=6, **solver_kwargs):
    """
    quantum_2pass: variable fixing (as qubo-solver's preprocessing), then the atoms on one register
    (proportional_diagonal drive), no postprocessing. From min_atoms live variables, a second run on the
    same register with the diagonal corrected for the register's coupling errors around the first run's
    best shot (linear_correction). Shots of both runs are pooled. Needs a device with DMM.
    Returns (x, meta) as solve_qubo, with the best energy of each pass in meta.
    """
    from checkFixing import hansen_recursive, lift
    from qubosolver import QuantumSolvingConfig
    t0 = time.perf_counter()
    Q, N = qubo["Q"], qubo["Q"].shape[0]
    fixed, _, shift, live = hansen_recursive(Q)
    n = len(live)
    Qr = Q[np.ix_(live, live)] + np.diag(shift[live])
    if n <= 1:                                     ## nothing for the atoms: the fixing (and one sign) decides
        x_live = (np.diag(Qr) < 0).astype(float)
        return lift(x_live, live, fixed, N), {"time_s": time.perf_counter() - t0, "atoms": 0}
    config = QuantumSolvingConfig(**solver_kwargs)
    reg, U, var = register_for(Qr, config)
    full = lambda X: np.array([lift(x, live, fixed, N) for x in X])

    X1, c1, r1 = run_on_register(np.diag(Qr), Qr, reg, var, config)
    E1 = energy(qubo, full(X1))
    runs, meta = [(X1, c1)], {"pass1_best": float(E1.min()), "rescale": [r1]}
    if n >= min_atoms:
        X2, c2, r2 = run_on_register(linear_correction(Qr, U, X1[int(np.argmin(E1))]), Qr, reg, var, config)
        runs.append((X2, c2))
        meta.update({"pass2_best": float(energy(qubo, full(X2)).min()), "rescale": [r1, r2]})

    pooled = {}
    for X, c in runs:
        for x, k in zip(X, c):
            pooled[tuple(x.astype(int))] = pooled.get(tuple(x.astype(int)), 0) + int(k)
    X = np.array(list(pooled), dtype=float)
    counts = np.array(list(pooled.values()))
    Xf = full(X)
    E = energy(qubo, Xf)
    i = int(np.argmin(E))
    meta.update({"time_s": time.perf_counter() - t0, "atoms": n, "passes": len(runs),
                 "shots": int(counts.sum()), "distinct": int(len(X)), "p_best": float(counts[i] / counts.sum()),
                 "energies": [float(e) for e in E], "counts": [int(k) for k in counts],
                 "bitstrings": Xf.astype(int).tolist()})
    return Xf[i], meta


def solve_qubo(qubo, method="tabu_search", **solver_kwargs):
    """
    Lowest-energy state found by 'method' (brute force, tabu search,
    simulated annealing, quantum + pre/postprocessing, quantum_pre (preprocessing
    only, so the state comes from the atoms), quantum_raw, or quantum_2pass (solve_two_pass)).
    Returns (x, meta): x the 0/1 vector, meta with time_s and, for the quantum
    methods, atoms (0 if qubo-solver solved it without the emulator: trivial or
    fully fixed by preprocessing), shots, distinct bitstrings, p_best (share of
    shots on the returned state), energies and counts of the distinct bitstrings.
    """
    N = qubo["Q"].shape[0]
    t0 = time.perf_counter()
    if N == 0:
        return np.zeros(0), {"time_s": 0.0}
    if method == "brute_force":
        x, _ = brute_force(qubo)
        return x, {"time_s": time.perf_counter() - t0}
    if method == "quantum_2pass":
        return solve_two_pass(qubo, **solver_kwargs)

    import torch
    from qubosolver import ClassicalSolvingConfig, Instance, QuantumSolvingConfig, Solver, SolverConfig

    quantum = method in ("quantum", "quantum_pre", "quantum_raw")
    if quantum:
        from qubosolver.drive_shaping._device_specs import support_dmm
        solving = QuantumSolvingConfig(**solver_kwargs)
        if not support_dmm(solving.device):
            warnings.warn(f"device {solving.device} has no DMM: every atom gets the same detuning, so the "
                          "QUBO diagonal, including the shifts from variables fixed to 1, does not reach the atoms")
        config = SolverConfig(solving=solving, preprocessing=method != "quantum_raw",
                              postprocessing=method == "quantum")
    else:
        config = SolverConfig(solving=ClassicalSolvingConfig(algorithm=method, **solver_kwargs))
    solver = Solver(Instance(matrix=torch.tensor(qubo["Q"], dtype=torch.float32)), config)
    solution = solver.solve()
    X = solution.bitstrings.detach().cpu().numpy().astype(float)
    E = energy(qubo, X)
    i = int(np.argmin(E))
    meta = {"time_s": time.perf_counter() - t0}
    if quantum:
        register = getattr(solver._solver, "_cached_register", None)
        counts = solution.counts.detach().cpu().numpy() if solution.counts.numel() else np.zeros(0)
        meta.update({
            "atoms": int(register.n_qubits) if register is not None else 0,
            "shots": int(counts.sum()),
            "distinct": int(len(X)),
            "p_best": float(counts[i] / counts.sum()) if counts.sum() else 1.0,
            "energies": [float(e) for e in E],
            "counts": [int(c) for c in counts] if len(counts) == len(E) else [],
            "bitstrings": X.astype(int).tolist(),
        })
    return X[i], meta


_POOL = None


def solve_qubo_timeout(qubo, method, timeout_s, **solver_kwargs):
    """
    solve_qubo in a worker process, killed after timeout_s (raises TimeoutError).
    The worker is kept between calls, so torch and qubo-solver load only once.
    """
    import multiprocessing
    global _POOL
    if _POOL is None:
        _POOL = multiprocessing.Pool(1)
    job = _POOL.apply_async(solve_qubo, (qubo, method), solver_kwargs)
    ## Short waits against the wall clock: one long job.get(timeout_s) overran by more than
    ## 6 minutes on a 1 h limit (17.11), possibly because its timer does not run while the PC sleeps.
    deadline = time.time() + timeout_s
    while not job.ready():
        if time.time() > deadline:
            _POOL.terminate()
            _POOL = None
            raise TimeoutError(f"{method} took more than {timeout_s:g} s")
        job.wait(min(5.0, max(0.1, deadline - time.time())))
    return job.get()


def reduced_hubs(G, weights, max_degree=6, penalty_factor=1.5, user_cost=0.0):
    """Users with more than max_degree couplings after the variable fixing, and the users left.
    user_cost: per-user cost on the diagonal before the fixing (as the QUBO that will be solved)."""
    from checkFixing import hansen_recursive
    q = build_antenna_qubo(G, weights, None, penalty_factor)
    if user_cost:
        q = with_user_penalty(q, user_cost)
    _, _, _, live = hansen_recursive(q["Q"])
    A = q["Q"][np.ix_(live, live)] != 0
    np.fill_diagonal(A, False)
    deg = A.sum(1)
    return [q["users"][live[i]] for i in np.argsort(-deg, kind="stable") if deg[i] > max_degree], \
        {q["users"][i] for i in live}


def defer_hubs(G, weights, max_degree=6, penalty_factor=1.5, user_cost=0.0):
    """G without its hubs. Returns (G, removed). user_cost: hubs found on the QUBO with that per-user cost."""
    removed = []
    while True:
        hubs, _ = reduced_hubs(G, weights, max_degree, penalty_factor, user_cost)
        if not hubs:
            return G, removed
        removed.append(hubs[0])
        G = G.subgraph([u for u in G.nodes if u != hubs[0]]).copy()


def add_back(G, weights, S, users):
    """Deferred users added to S (heaviest first) if no hard conflict with S and positive gain."""
    S = list(S)
    for h in sorted(users, key=lambda k: -weights[k]):
        nb = [v for v in S if G.has_edge(h, v)]
        if any(G.edges[h, v]["hard"] for v in nb):
            continue
        if weights[h] - sum(G.edges[h, v]["weight"] for v in nb) > 0:
            S.append(h)
    return S


def truncate_hubs(G, weights, max_degree=6, penalty_factor=1.5):
    """G with the weakest soft couplings of each hub dropped until no hub is left 
       or only hard couplings remain."""
    G, stuck = G.copy(), set()
    while True:
        hubs, live = reduced_hubs(G, weights, max_degree, penalty_factor)
        hubs = [h for h in hubs if h not in stuck]
        if not hubs:
            return G
        h = hubs[0]
        soft = [v for v in G.neighbors(h) if v in live and not G.edges[h, v]["hard"]]
        if not soft:
            stuck.add(h)
            continue
        G.remove_edge(h, min(soft, key=lambda v: (G.edges[h, v]["weight"], v)))


def with_user_penalty(qubo, lam):
    """The QUBO with a cost lam per selected user (lam added to the users' diagonal): capacity as a
    Lagrange multiplier. Only the diagonal changes, so no couplings (and no atom geometry) are added."""
    shift = np.zeros(qubo["Q"].shape[0])
    shift[:qubo["n_users"]] = lam
    return {**qubo, "Q": qubo["Q"] + np.diag(shift)}


def weight_multiplier(qubo, capacity):
    """
    Per-user cost without solving anything: the (capacity+1)-th largest user weight, so roughly only the
    'capacity' heaviest users keep a positive net weight. 0 if the antenna has at most 'capacity' users.
    """
    w = np.sort(-np.diag(qubo["Q"])[:qubo["n_users"]])[::-1]
    return float(w[capacity]) if len(w) > capacity else 0.0


def exact_multiplier(qubo, capacity, max_live=16, iters=20):
    """
    Measurement only (it solves the problem classically): the smallest per-user cost whose QUBO optimum
    has at most 'capacity' users, by bisection with exact solves. Returns (lam, x_above, x_at): the optima
    just below lam (more than capacity users, to be pruned) and at lam. None if a solve has > max_live.
    """
    from checkFixing import ground_x, hansen_recursive, lift
    N, n = qubo["Q"].shape[0], qubo["n_users"]

    def solve_at(lam):
        Q = with_user_penalty(qubo, lam)["Q"]
        fixed, _, shift, live = hansen_recursive(Q)
        if len(live) > max_live:
            return None
        return lift(ground_x(Q[np.ix_(live, live)] + np.diag(shift[live])), live, fixed, N)

    x = solve_at(0.0)
    if x is None:
        return None
    if x[:n].sum() <= capacity:
        return 0.0, x, x
    lo, hi, x_lo = 0.0, float(-np.diag(qubo["Q"])[:n].max()) + 1e-6, x
    x_hi = solve_at(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        x = solve_at(mid)
        if x is None:
            return None
        if x[:n].sum() > capacity:
            lo, x_lo = mid, x
        else:
            hi, x_hi = mid, x
    return hi, x_lo, x_hi


def prune_to_capacity(G, weights, S, capacity):
    """assign_users_to_antennas' 'objective' prune: drop the user whose removal leaves the best value."""
    S = list(S)
    while len(S) > capacity:
        S.remove(max(S, key=lambda k: (antenna_objective(G, weights, [x for x in S if x != k]), k)))
    return S


def make_qubo_oracle(method="tabu_search", capacity_in_qubo=False, penalty_factor=1.5, hub_policy=None,
                     max_degree=6, timeout_s=None, max_atoms=None, reference=None, slow_s=None, verbose=False,
                     prune_shots=False, capacity_penalty=None, penalty_fraction=1.0, cost_aware_defer=False,
                     **solver_kwargs):
    """
    Oracle with the signature of greedy_oracle: oracle(G, weights, capacity) -> users.

    Builds the antenna QUBO, solves it with 'method' and decodes it. If the
    solution breaks a hard edge, the user of the pair with the lowest weight is dropped.
    capacity_in_qubo=False: capacity is left to the prune step of  assign_users_to_antennas,
    which works better for every solver.
    hub_policy: None, "defer" or "truncate" for users with more than max_degree
    couplings after the variable fixing.
    Quantum methods only:
      timeout_s: solve in a worker process, killed after timeout_s; the call falls back to 'reference'
      max_atoms: QUBOs with more live variables after the fixing go to 'reference' without the emulator
      reference: classical method (e.g. "tabu_search") also solved on every QUBO that reaches the atoms:
                 e_ref, gap (sampled best - e_ref), p_ref (share of shots at or below e_ref)
      slow_s:    problems slower than slow_s (or timed out) are kept in oracle.slow as problem records
      verbose:   print each QUBO that reaches the atoms before solving it
      prune_shots: prune every distinct shot to capacity and return the best pruned set (instead of
                 pruning only the lowest-energy shot); prune_gain in meta = value gained by it
    capacity_penalty: None, or "weight": a cost per selected user (weight_multiplier, no solving) added
    to the diagonal so the optimum keeps close to 'capacity' users; lambda in meta.
      penalty_fraction: lambda = penalty_fraction * weight_multiplier of the antenna's full QUBO
                        (calibration: the exact multiplier is ~0.7x, 0.5 keeps the loss < 1%)
      cost_aware_defer: hubs found on the QUBO with the cost (else on the QUBO without it)

    oracle.calls collects, per call: users, variables, feasible as returned, hubs, time, meta.
    """
    quantum = method.startswith("quantum")

    def solve(qubo):
        """(x, meta, shots) of 'method', with the atom cap, time limit and reference of the quantum methods.
        shots: the distinct sampled bitstrings (quantum methods on the atoms), else None."""
        if not quantum:
            return (*solve_qubo(qubo, method, **solver_kwargs), None)
        from checkFixing import hansen_recursive
        live = len(hansen_recursive(qubo["Q"])[3])
        if max_atoms is not None and live > max_atoms:
            x, meta = solve_qubo(qubo, reference, **solver_kwargs)
            return x, {**meta, "live": live, "too_big": True}, None
        if verbose and live:
            print(f"      {method}: {qubo['Q'].shape[0]} variables, {live} live after fixing", flush=True)
        t0 = time.perf_counter()
        try:
            if timeout_s is None:
                x, meta = solve_qubo(qubo, method, **solver_kwargs)
            else:
                x, meta = solve_qubo_timeout(qubo, method, timeout_s, **solver_kwargs)
        except TimeoutError:
            x, meta = solve_qubo(qubo, reference, **solver_kwargs)
            meta = {**meta, "timed_out": True, "time_s": time.perf_counter() - t0}
        meta = {**meta, "live": live}
        E, counts = np.array(meta.pop("energies", [])), np.array(meta.pop("counts", []))
        shots = meta.pop("bitstrings", None)
        if reference and meta.get("atoms", 0) and len(E):
            e_ref = min(energy(qubo, solve_qubo(qubo, reference)[0]), E.min())
            meta.update({"e_ref": float(e_ref), "gap": float(E.min() - e_ref),
                         "p_ref": float(counts[E <= e_ref + 1e-6].sum() / counts.sum()) if len(counts) else None})
        return x, meta, (shots if len(E) else None)

    def oracle(G, weights, capacity):
        if G.number_of_nodes() == 0:
            return []
        G_q, deferred = G, []
        lam = 0.0
        if capacity_penalty == "weight":
            lam = penalty_fraction * weight_multiplier(build_antenna_qubo(G, weights, None, penalty_factor), capacity)
        if hub_policy == "defer":
            G_q, deferred = defer_hubs(G, weights, max_degree, penalty_factor, lam if cost_aware_defer else 0.0)
        elif hub_policy == "truncate":
            G_q = truncate_hubs(G, weights, max_degree, penalty_factor)

        def finish(S):
            """Hard pairs dropped (lighter user first), deferred hubs added back."""
            S = list(S)
            for u, v in itertools.combinations(sorted(S, key=lambda k: -weights[k]), 2):
                if u in S and v in S and G.has_edge(u, v) and G.edges[u, v]["hard"]:
                    S.remove(v)
            return add_back(G, weights, S, deferred)

        S, qubo, feasible, meta, shots = [], None, True, {}, None
        if G_q.number_of_nodes():
            qubo = build_antenna_qubo(G_q, weights, capacity if capacity_in_qubo else None, penalty_factor)
            if lam > 0:
                qubo = with_user_penalty(qubo, lam)
            x, meta, shots = solve(qubo)
            meta = {**meta, "lambda": lam}
            if slow_s is not None and (meta.get("timed_out") or meta.get("time_s", 0) > slow_s):
                from buildQUBO import problem_record
                oracle.slow.append({**problem_record(None, G_q, weights, capacity, qubo),
                                    "method": method, "meta": meta})
            S = decode(qubo, x)
            feasible = antenna_objective(G, weights, S) > -np.inf
        S = finish(S)
        if prune_shots and shots:
            ## every distinct shot pruned to capacity; the best pruned set wins (ties: the lower-energy shot)
            base = antenna_objective(G, weights, prune_to_capacity(G, weights, S, capacity))
            best, best_S = base, None
            for b in sorted(shots, key=lambda b: energy(qubo, np.array(b, dtype=float))):
                T = prune_to_capacity(G, weights, finish(decode(qubo, np.array(b, dtype=float))), capacity)
                v = antenna_objective(G, weights, T)
                if v > best + 1e-12:
                    best, best_S = v, T
            if best_S is not None:
                S = best_S
            meta = {**meta, "prune_gain": float(best - base)}
        oracle.calls.append({"users": G.number_of_nodes(), "variables": qubo["Q"].shape[0] if qubo else 0,
                             "feasible": feasible, "deferred": len(deferred),
                             "dropped_couplings": G.number_of_edges() - G_q.number_of_edges() if hub_policy == "truncate" else 0,
                             **meta})
        return sorted(S, key=lambda k: -weights[k])
    oracle.calls, oracle.slow = [], []
    oracle.__name__ = f"qubo_{method}" + ("_capacity" if capacity_in_qubo else "") + (f"_{hub_policy}" if hub_policy else "")
    return oracle


def solutions_path(qubos_path, method):
    head, name = os.path.split(qubos_path)
    return os.path.join(head, name.replace("qubos_", f"solutions_{method}_"))


if __name__ == "__main__":

    from buildQUBO import load_qubos, problem_graph, problem_qubo

    from dynamic_scenario import K_REALISTIC, CAPACITY_REALISTIC
    QUBOS = os.path.join("results", f"qubos_K{K_REALISTIC}_C{CAPACITY_REALISTIC}_seed2.json")
    METHODS = ["tabu_search", "simulated_annealing", "quantum", "quantum_raw"]
    SOLVER_KWARGS = {"simulated_annealing": {"max_iter": 5000}}
    LIMIT = None                     ## solve only the first LIMIT QUBOs, None = all
    MAX_QUBITS = {"quantum_raw": 12}  ## skip larger QUBOs for a method

    data = load_qubos(QUBOS)
    records = data["problems"][:LIMIT] if LIMIT else data["problems"]
    print(f"{QUBOS}: {len(records)} QUBOs  "
          f"(capacity {'in' if data['params']['capacity_in_qubo'] else 'not in'} the QUBO)")

    for method in METHODS:
        out, t0 = [], time.perf_counter()
        for rec in records:
            if rec["summary"]["variables"] > MAX_QUBITS.get(method, np.inf):
                out.append({"slot": rec["slot"], "antenna": rec["antenna"], "skipped": True,
                            "variables": rec["summary"]["variables"], "couplings": rec["summary"]["couplings"]})
                continue
            G, w, cap = problem_graph(rec)
            q = problem_qubo(rec)
            x, meta = solve_qubo(q, method, **SOLVER_KWARGS.get(method, {}))
            S = decode(q, x)
            e = energy(q, x) if len(x) else q["offset"]
            ground = rec["reference"].get("ground_energy")
            out.append({
                "slot": rec["slot"], "antenna": rec["antenna"],
                "variables": rec["summary"]["variables"], "couplings": rec["summary"]["couplings"],
                "x": [int(v) for v in x], "users": [int(u) for u in S], "energy": float(e),
                "ground_found": None if ground is None else bool(e <= ground + 1e-6),
                "feasible": bool(antenna_objective(G, w, S) > -np.inf),
                "within_capacity": len(S) <= cap,
                **meta,
            })
        total = time.perf_counter() - t0

        skipped = sum(o.get("skipped", False) for o in out)
        pairs = [(o, r) for o, r in zip(out, records) if not o.get("skipped")]
        out_s = [o for o, _ in pairs]
        v = np.array([o["variables"] for o in out_s])
        gf = [o["ground_found"] for o in out_s if o["ground_found"] is not None]
        gaps = [o["energy"] - r["reference"]["ground_energy"] for o, r in pairs
                if r["reference"].get("ground_energy") is not None]
        skip_txt = f"  ({skipped} QUBOs with more than {MAX_QUBITS[method]} qubits skipped)" if skipped else ""
        print(f"\n  {method}{skip_txt}", flush=True)
        print(f"    qubits (variables) mean {v.mean():.1f}, 90% {np.percentile(v, 90):.0f}, max {v.max()}   "
              f"couplings mean {np.mean([o['couplings'] for o in out_s]):.1f}")
        if method.startswith("quantum"):
            atoms = np.array([o.get("atoms", 0) for o in out_s])
            used = atoms > 0
            on_qpu = [o for o in out_s if o.get("atoms", 0)]
            print(f"    on the emulator: {used.sum()}/{len(out_s)} QUBOs (rest trivial or fixed by preprocessing), "
                  f"atoms mean {atoms[used].mean() if used.any() else 0:.1f}, max {atoms.max()}")
            if on_qpu:
                print(f"    shots per QUBO {np.mean([o['shots'] for o in on_qpu]):.0f}   "
                      f"distinct bitstrings mean {np.mean([o['distinct'] for o in on_qpu]):.1f}   "
                      f"share of shots on the returned state mean {np.mean([o['p_best'] for o in on_qpu]):.1%}")
        print(f"    ground state found {np.mean(gf):6.1%}   mean energy above ground {np.mean(gaps):.4f}   "
              f"feasible (no hard pair) {np.mean([o['feasible'] for o in out_s]):6.1%}   "
              f"within capacity {np.mean([o['within_capacity'] for o in out_s]):6.1%}")
        print(f"    time per QUBO mean {np.mean([o['time_s'] for o in out_s]) * 1e3:.1f} ms, total {total:.1f} s")

        path = solutions_path(QUBOS, method)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"qubos": QUBOS, "method": method, "solver_kwargs": SOLVER_KWARGS.get(method, {}),
                       "solutions": out}, f)
        print(f"    saved {path}", flush=True)
