# Hybrid quantum-classical optimisation for Cell-Free Massive MIMO

MSc in Quantum Computing project (VPIMA801, University of Southern Denmark), in collaboration with [Pasqal](https://www.pasqal.com/).

The project assigns users to antennas in a dynamic cell-free network. A classical pipeline splits the problem into one small graph per antenna and timeslot, writes each one as a QUBO and solves it with an emulated neutral atom sampler. The result is compared with greedy, exact and tabu search solvers on the same scenarios.

**Status:** finished (December 2026). All quantum results come from emulation, nothing was run on a quantum processor.

- Report: [`SDU docs/Quantum_combinatorial_optimization_algorithms_for_scheduling_in_Cell_Free_communication_systems.pdf`](SDU%20docs/Quantum_combinatorial_optimization_algorithms_for_scheduling_in_Cell_Free_communication_systems.pdf)
- Project description: [`SDU docs/VPIMA801_Project_description.pdf`](SDU%20docs/VPIMA801_Project_description.pdf)

## Main results

Mean over 30 random scenarios of 10 timeslots. All schedules are valid and serve every user in every slot. Spectral efficiency (SE) and rates are in bits/s/Hz.

| | Greedy | Exact | Tabu | Emulator |
|---|---|---|---|---|
| Total SE per slot | 1055.9 | 1051.0 | 1056.8 | 1054.2 |
| Worst user rate | 2.83 | 3.02 | 3.11 | 3.08 |
| 10th percentile rate | 4.57 | 4.58 | 4.72 | 4.67 |
| Handovers | 224 | 245 | 443 | 399 |
| Loss per antenna vs exact | 0.23% | 0% | 1.68% | 1.22% |

- **The hybrid pipeline works, without an overall advantage.** The emulator is statistically level with greedy in total SE. It improves the weakest users, at the cost of 1.8 times as many handovers.
- **Solving each antenna better does not improve the network.** The exact solver gives a slightly but significantly lower total SE than greedy, which suggests that the limit is how the antennas are coordinated.
- **The sampler finds good solutions.** It samples the best known QUBO solution in 98% of the calls that use atoms (2 to 12 atoms).

![Total SE per slot minus greedy, one point per seed](Code/results/final_stats_se_vs_greedy.png)

## Formulation

In every timeslot, each user is assigned to one antenna.

- **Antennas.** Each antenna has its own 100 MHz carrier, split into `C = 4` channels, so it serves at most 4 users per slot. A user may only use antennas within 300 m that are among its 10 strongest.
- **One graph per antenna and timeslot.** The nodes are the users still unassigned that the antenna can serve, at most 25.
- **Node weight.** Link quality plus a continuity bonus: `w_u = SE(u, a) / 5.55 + 0.5 · [a served u in the previous slot]`. SE is capped at 5.55 bits/s/Hz (uplink 64QAM).
- **Edges.** Adjacent channel leakage: `J_uv` is the weighted SE that the pair is expected to lose by sharing the antenna. Hard conflicts are supported, but the final scenario has none.
- **Objective.** `max Σ w_u x_u − Σ J_uv x_u x_v`, with at most `C` users.

### One timeslot

1. **Order the antennas.** Those that served the most users in the previous slot go first, then those with the most users in range.
2. **Build the antenna graph** from the users still unassigned.
3. **Call the oracle**, which solves the per-antenna problem. It is interchangeable: `greedy`, `exact`, `tabu_search` or `quantum_2pass` (emulator).
4. **Prune to `C`.** If the oracle returns too many users, drop the one whose removal hurts the objective least.
5. **Repair coverage.** Users left out are served by a min-cost max-flow that moves as few assigned users as possible.

### QUBO and neutral atoms

All off-diagonal terms are non-negative, as the atom embedding requires. For the solvers that use the QUBO:

1. **Capacity cost.** A linear cost per user approximates the capacity limit without adding couplings.
2. **Hub deferral.** Users with more than 6 couplings are set aside and added back at the end if they improve the solution.
3. **Variable fixing.** Variables whose optimal value is known are fixed classically. Only the rest are sent to the atoms.
4. **Two-pass sampling** (emulator only). The first pass samples the QUBO. For 6 atoms or more, a second pass corrects the detunings for the couplings that the register cannot reproduce. This needs local detuning (DMM).
5. **Best shot** (emulator only). Every distinct sample is completed and pruned, and the best group is kept.

### Scenario

- 400 m × 400 m area with wrap-around, 64 antennas on an 8 × 8 grid (400/km²) and 200 users at random positions (1,250/km²).
- Uplink with fractional power control, up to 100 mW per user.
- 3GPP urban microcell path loss with correlated shadowing.
- Between slots, 20–50% of the users change: half are replaced by new users and half move, at 1.3 m/s (pedestrians) or 8.3 m/s (vehicles).

## Repository layout

| Path | Contents |
|---|---|
| **Scenario** | |
| `Code/functionsSetup.py` | Network setup: positions, path loss, shadowing |
| `Code/generate_scenario.py` | Static scenario data and interference matrix |
| `Code/dynamic_scenario.py` | `DynamicScenario`: users arrive, leave and move between slots |
| **Pipeline** | |
| `Code/buildConflictGraph.py` | Per-antenna graphs: candidates and constraints |
| `Code/buildQUBO.py` | QUBO of the per-antenna problem |
| `Code/greedySolver.py` | Greedy oracle, prune, coverage repair and scheduler |
| `Code/solveQUBO.py` | QUBO oracles: tabu search and emulator, capacity cost, hub deferral, two-pass correction |
| `Code/evaluate.py` | Validity checks and network metrics |
| `Code/runPipeline.py` | Final experiment: 4 oracles on 30 seeds |
| **Analysis** | |
| `Code/finalStats.py` | Statistics and figures of the final experiment |
| `Code/handoverSweep.py` | Effect of the continuity weight on SE and handovers |
| `Code/weightPrecision.py` | Sensitivity to encoding errors and outdated channel information |
| `Code/noisyEmulator.py` | Emulator with the default Pulser noise models |
| `Code/noDmm.py` | Emulator with and without local detuning |
| **Development tests** | |
| `Code/checkFixing.py`, `Code/checkEmbedding.py` | Variable fixing, and register couplings against the QUBO |
| `Code/atomSizeTest.py`, `Code/scaleScenario.py` | Tests by number of atoms and by scenario size |
| **Other** | |
| `Code/results/` | Saved runs (JSON) and figures |
| `Meeting follow ups/` | Items reviews from the project meetings |
| `Bibliography/` | Reference papers and reading lists |
| `SDU docs/` | Report and project description |

## Getting started

The results were produced with Python 3.13. The package versions are pinned in `Code/requirements.txt`.

```bash
cd Code
pip install -r requirements.txt
```

Run every script from `Code/`, because paths are relative to that folder.

### See the results

The runs are saved in `Code/results/`, so these commands take seconds:

```bash
python runPipeline.py      # reuses the 30 saved seeds and prints the summary
python finalStats.py       # statistics and final_stats_* figures
python handoverSweep.py    # continuity weight sweep
```

They rewrite the figures and summary files in `results/`.

### Run it again

- **Quick test:** `python greedySolver.py` runs the classical pipeline in a few seconds. It uses a larger 1 km² scenario, so its numbers are not those of the table above.
- **Final experiment:** change `RUN_TAG` or set `REUSE = False` at the bottom of `runPipeline.py`. The emulator takes around 30 minutes per seed. With `REUSE = False` the saved runs are overwritten.
- **Robustness tests:** `weightPrecision.py` always recalculates and takes about a minute. `noisyEmulator.py` and `noDmm.py` continue from their saved JSON, so delete it to start again.

Parameters are set in each script. For the final experiment they are in the `P` dictionary of `runPipeline.py`.

## Main references

- W. da Silva Coelho, L. Henriet, L.-P. Henry. *A quantum pricing-based column generation framework for hard combinatorial problems*. arXiv:2301.02637, 2023.
- Ö. T. Demir, E. Björnson, L. Sanguinetti. *Foundations of User-Centric Cell-Free Massive MIMO*. Foundations and Trends in Signal Processing, 2021.
- A. Lucas. *Ising formulations of many NP problems*. Frontiers in Physics, 2014.
- Pasqal. [*Qubo solver*](https://github.com/pasqal-io/qubo-solver), and H. Silvério et al. [*Pulser*](https://doi.org/10.22331/q-2022-01-24-629). Quantum, 2022.

## Author

Marta Benavente Vilas