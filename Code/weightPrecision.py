import json
import os
import time

import numpy as np

from buildConflictGraph import FAR_DB_REALISTIC, LEAKAGE_DB_REALISTIC, leakage
from buildQUBO import antenna_objective, build_antenna_qubo, decode, load_qubos, problem_graph
from checkFixing import ground_x, hansen_recursive, lift
from solveQUBO import add_back, defer_hubs, prune_to_capacity, weight_multiplier, with_user_penalty

QUBO_FILE = os.path.join("results", "qubos_S400_UE1250_AP400_C4_B10_seed2.json")
PENALTY_FRACTION, MAX_DEGREE, PENALTY_FACTOR = 0.7, 6, 1.5
MAX_LIVE = 16                              ## exact solve by enumeration
SIGMAS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
MODES = ["weights", "couplings", "both"]
DB_STEPS = [0.25, 0.5, 1.0, 2.0, 3.0]
REPEATS = 30
TOL = 1e-9


def device_problem(G, w, C):
    """What the pipeline sends to the atoms: (Q of the deferred antenna QUBO with the cost, fixing, deferred)."""
    lam = PENALTY_FRACTION * weight_multiplier(build_antenna_qubo(G, w, None, PENALTY_FACTOR), C)
    G_q, deferred = defer_hubs(G, w, MAX_DEGREE, PENALTY_FACTOR, lam)
    if G_q.number_of_nodes() == 0:
        return None
    qubo = with_user_penalty(build_antenna_qubo(G_q, w, None, PENALTY_FACTOR), lam)
    fixed, _, shift, live = hansen_recursive(qubo["Q"])
    return {"qubo": qubo, "fixed": fixed, "shift": shift, "live": live, "deferred": deferred}


def served(G, w, C, dp, x_live):
    """Served group and its true value for a solution of the live variables."""
    q = dp["qubo"]
    x = lift(x_live, dp["live"], dp["fixed"], q["Q"].shape[0])
    S = prune_to_capacity(G, w, add_back(G, w, decode(q, x), dp["deferred"]), C)
    return frozenset(S), antenna_objective(G, w, S)


def best_served(G, w, C):
    dp = device_problem(G, w, C)
    if dp is None:
        S = prune_to_capacity(G, w, add_back(G, w, [], list(G.nodes)), C)
        return frozenset(S), antenna_objective(G, w, S), None
    q, live = dp["qubo"], dp["live"]
    Qr = q["Q"][np.ix_(live, live)] + np.diag(dp["shift"][live])
    S, v = served(G, w, C, dp, ground_x(Qr) if len(live) else np.zeros(0))
    return S, v, dp


def jitter(Qr, sigma, mode, rng):
    """Qr with a uniform relative error of up to +-sigma on the diagonal, the couplings or both (symmetric)."""
    n = Qr.shape[0]
    E = rng.uniform(-sigma, sigma, (n, n))
    E = np.triu(E) + np.triu(E, 1).T
    mask = np.zeros((n, n), dtype=bool)
    if mode in ("weights", "both"):
        mask |= np.eye(n, dtype=bool)
    if mode in ("couplings", "both"):
        mask |= ~np.eye(n, dtype=bool)
    return Qr * (1 + np.where(mask, E, 0.0))


def dynamic_range(Qr):
    """Smallest !=zero |coefficient| and smallest gap between distinct diagonal values, over the largest |coefficient|."""
    a = np.abs(Qr[np.abs(Qr) > 0])
    d = np.unique(np.round(np.diag(Qr), 12))
    gaps = np.diff(d)
    return float(a.min() / a.max()), (float(gaps.min() / a.max()) if len(gaps) else None)


def part1(problems, rng):
    print("\n1: precision of the numbers on the device")
    out, dr = {m: {} for m in MODES}, []
    cases = []
    for rec in problems:
        G, w, C = problem_graph(rec)
        S0, v0, dp = best_served(G, w, C)
        if dp is None or not (2 <= len(dp["live"]) <= MAX_LIVE):
            continue
        live = dp["live"]
        Qr = dp["qubo"]["Q"][np.ix_(live, live)] + np.diag(dp["shift"][live])
        cases.append((G, w, C, dp, Qr, S0, v0))
        dr.append(dynamic_range(Qr))
    print(f"  {len(cases)} problems reach the atoms (2-{MAX_LIVE} live variables), {REPEATS} draws per level")
    r_min = np.array([a for a, _ in dr])
    g_min = np.array([b for _, b in dr if b is not None])
    print(f"  smallest |coefficient| / largest, median {np.median(r_min):.3f}, min {r_min.min():.2e}")
    print(f"  smallest gap between two different weights / largest coefficient, median {np.median(g_min):.3f}, "
          f"min {g_min.min():.2e}")
    print("  error up to   mode        group changed   value lost (mean)   value lost (worst)   problems with any loss")
    for mode in MODES:
        for s in SIGMAS:
            changed, loss, any_loss = [], [], []
            for G, w, C, dp, Qr, S0, v0 in cases:
                ch, ls = 0, []
                for _ in range(REPEATS):
                    S, v = served(G, w, C, dp, ground_x(jitter(Qr, s, mode, rng)))
                    ch += S != S0
                    ls.append(max(0.0, (v0 - v) / v0) if v0 > 0 else 0.0)
                changed.append(ch / REPEATS)
                loss.append(np.mean(ls))
                any_loss.append(max(ls) > TOL)
            out[mode][s] = {"changed": float(np.mean(changed)), "loss_mean": float(np.mean(loss)),
                            "loss_worst": float(np.max(loss)), "any_loss_share": float(np.mean(any_loss))}
            print(f"  {s:8.1%}     {mode:10s}  {np.mean(changed):10.1%}       {100 * np.mean(loss):8.3f}%"
                  f"           {100 * np.max(loss):7.2f}%            {np.mean(any_loss):6.0%}")
    return out, {"n": len(cases), "min_coeff_ratio_median": float(np.median(r_min)),
                 "min_weight_gap_median": float(np.median(g_min))}


def rebuild(rec, p):
    """(G, w) of an antenna problem rebuilt from received powers p (one per user, in variable order)."""
    G, w0, C = problem_graph(rec)
    users = rec["users"]
    max_se, cap = 5.55, 5.55
    _, alpha, strength, _ = leakage(2.0, LEAKAGE_DB_REALISTIC, max_se, p_adjacent=0.5, far_db=FAR_DB_REALISTIC)
    scen = {"powgain": np.asarray(p)[None, :]}
    idx = {u: i for i, u in enumerate(users)}
    cont = {u: int(round((w0[u] - min(se, cap) / cap) / 0.5)) for u, se in zip(users, rec["se"])}
    G = G.copy()
    G.remove_edges_from(list(G.edges))
    w = {}
    for u in users:
        se = float(np.log2(1 + p[idx[u]]))
        G.nodes[u]["se"] = se
        w[u] = min(se, cap) / cap + 0.5 * cont[u]
    for i, u in enumerate(users):
        for v in users[i + 1:]:
            st = strength(idx[u], idx[v], 0, scen)
            if st > 0:
                G.add_edge(u, v, weight=alpha * st, hard=False, kinds={"leakage"})
    return G, w, C


def full_q(G, w, users):
    """User x user matrix of the antenna problem: -w on the diagonal, couplings/2 off it."""
    idx = {u: i for i, u in enumerate(users)}
    Q = np.zeros((len(users), len(users)))
    for u in users:
        Q[idx[u], idx[u]] = -w[u]
    for u, v, d in G.edges(data=True):
        Q[idx[u], idx[v]] = Q[idx[v], idx[u]] = d["weight"] / 2
    return Q


def part2(problems, rng):
    print("\n2: local tuning")
    cases, worst_rebuild = [], 0.0
    for rec in problems:
        G, w, C = problem_graph(rec)
        S0, v0, dp = best_served(G, w, C)
        if dp is None or not (2 <= len(dp["live"]) <= MAX_LIVE):
            continue
        p = 2.0 ** np.array(rec["se"]) - 1
        G1, w1, _ = rebuild(rec, p)
        worst_rebuild = max(worst_rebuild, np.abs(full_q(G1, w1, rec["users"]) - full_q(G, w, rec["users"])).max())
        cases.append((rec, p, full_q(G, w, rec["users"]), S0))
    print(f"  {len(cases)} problems; rebuild check (powers recovered from SE): largest difference to the saved "
          f"numbers {worst_rebuild:.1e}")
    print("  change (dB)  weights unchanged   weight change (median)   coupling change (median)   "
          "couplings appear/vanish   best group changed")
    out = {}
    for s in DB_STEPS:
        unchanged, dw, dc, flip, changed, regret = [], [], [], [], [], []
        for rec, p, Q0, S0 in cases:
            for _ in range(max(1, REPEATS // 3)):
                p1 = p * 10 ** (rng.normal(0, s, len(p)) / 10)
                G1, w1, C1 = rebuild(rec, p1)
                Q1 = full_q(G1, w1, rec["users"])
                d0, d1 = -np.diag(Q0), -np.diag(Q1)
                unchanged.append(np.mean(np.abs(d1 - d0) <= 1e-12))
                dw.append(np.median(np.abs(d1 - d0) / d0))
                iu = np.triu_indices(len(p), 1)
                o0, o1 = Q0[iu], Q1[iu]
                both = (o0 > 0) & (o1 > 0)
                if both.any():
                    dc.append(np.median(np.abs(o1[both] - o0[both]) / o0[both]))
                flip.append(np.mean((o0 > 0) != (o1 > 0)) / max(np.mean(o0 > 0), 1e-12))
                S1, v1, _ = best_served(G1, w1, C1)
                changed.append(S1 != S0)
                ## value lost by keeping the old group in the changed scenario (what a device blind to the change does)
                v_old = antenna_objective(G1, w1, list(S0))
                regret.append(max(0.0, (v1 - v_old) / v1) if v1 > 0 else 0.0)
        out[s] = {"weights_unchanged": float(np.mean(unchanged)), "weight_change_median": float(np.median(dw)),
                  "coupling_change_median": float(np.median(dc)), "couplings_flip": float(np.mean(flip)),
                  "best_changed": float(np.mean(changed)), "keep_old_loss_mean": float(np.mean(regret)),
                  "keep_old_loss_p90": float(np.percentile(regret, 90)),
                  "keep_old_any_loss": float(np.mean(np.array(regret) > TOL))}
        print(f"  {s:8.2f}      {np.mean(unchanged):10.0%}          {np.median(dw):10.1%}              "
              f"{np.median(dc):10.1%}                {np.mean(flip):10.0%}              {np.mean(changed):8.0%}")
        print(f"                keeping the old group: loses value in {np.mean(np.array(regret) > TOL):.0%} of cases, "
              f"mean loss {100 * np.mean(regret):.2f}%, 90th percentile {100 * np.percentile(regret, 90):.2f}%")
    return out


def figures(p1, p2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from finalStats import COLOR, INK2, MUTED, SURFACE  ## same chart style as finalStats
    col = {"weights": COLOR["greedy"], "couplings": COLOR["exact"], "both": COLOR["tabu_search"]}
    lab = {"weights": "Weights only", "couplings": "Couplings only", "both": "Both"}
    for key, ylabel, title, fname in [
            ("changed", "Problems whose served group changes", "Device error: how often the answer changes",
             "weight_precision_changed.png"),
            ("loss_mean", "Value lost (mean)", "Device error: value lost", "weight_precision_loss.png")]:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for m in MODES:
            y = [p1[m][s][key] for s in SIGMAS]
            ax.plot([100 * s for s in SIGMAS], y, "-o", color=col[m], lw=2, ms=7, markeredgecolor=SURFACE,
                    markeredgewidth=2, label=lab[m])
            nudge = {"weights": -7, "couplings": 0, "both": 7}[m]   ## weights and both end close together
            ax.annotate(lab[m], (100 * SIGMAS[-1], y[-1]), xytext=(6, nudge), textcoords="offset points",
                        va="center", fontsize=9, color=INK2)
        ax.axvline(5, color=MUTED, lw=1, ls="--")
        ax.text(5, 1.0, " Pulser default\n laser noise 5%", transform=ax.get_xaxis_transform(), va="top",
                fontsize=8, color=MUTED)
        ax.set_xscale("log")
        ax.set_xticks([100 * s for s in SIGMAS], [f"{100 * s:g}%" for s in SIGMAS])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0 if key == "changed" else 2))
        ax.set_ylim(0, None)
        ax.set_xlabel("Relative error on the encoded numbers (up to +-)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper left")
        fig.subplots_adjust(right=0.82)
        fig.tight_layout()
        fig.savefig(os.path.join("results", fname), dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    t0 = time.perf_counter()
    rng = np.random.default_rng(23112026)
    problems = load_qubos(QUBO_FILE)["problems"]
    print(f"{len(problems)} antenna problems from {QUBO_FILE}")
    p1, info = part1(problems, rng)
    p2 = part2(problems, rng)
    figures(p1, p2)
    with open(os.path.join("results", "weight_precision.json"), "w", encoding="utf-8") as f:
        json.dump({"1": {m: {str(s): v for s, v in d.items()} for m, d in p1.items()}, "part1_info": info,
                   "2": {str(s): v for s, v in p2.items()},
                   "settings": {"sigmas": SIGMAS, "db_steps": DB_STEPS, "repeats": REPEATS, "max_live": MAX_LIVE,
                                "penalty_fraction": PENALTY_FRACTION, "qubo_file": QUBO_FILE}}, f)
    print(f"\nsaved results/weight_precision.json and results/weight_precision_*.png ({time.perf_counter() - t0:.0f} s)")
