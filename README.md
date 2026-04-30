# Multi-Objective Volunteer Assignment in Emergency Response

**Paper:** "A Multi-Objective Stochastic Model for Fair Volunteer Assignment in Emergency Response: An Evolutionary Algorithm Solution"    
**Authors:** Anandsagar Gaikwad, Abhinav Pratap Rai, Aditya Kumar, Akash Yadav, Sumit Mishra 
**Affiliation:** Department of Computer Science and Engineering, Rajiv Gandhi Institute of Petroleum Technology, Amethi, Uttar Pradesh 229304, India and Department of Computer Science and Engineering NIT Waranagal

---

## Overview

This repository contains the complete, self-contained Python implementation for the paper. It includes:

- A **from-scratch NSGA-II** implementation (no external MOEA library)
- **Four objective functions** for volunteer assignment under stochastic dropout
- A **city-calibrated hybrid instance generator** (Warangal, India)
- Three **single-objective baselines** for comparison
- All **figures and tables** from the paper, fully reproducible
- **Statistical validation** via Wilcoxon rank-sum tests (30 independent runs)

The code requires only standard scientific Python packages and runs entirely on a laptop — no GPU, no special hardware.

---

## Problem Statement

Assigning volunteers to emergency tasks is a four-way optimisation problem. A coordinator must simultaneously:

| Objective | Symbol | Direction |
|-----------|--------|-----------|
| Minimise total travel distance (response time) | O1 | ↓ |
| Maximise skill–task alignment | O2 | ↓ (stored as negative) |
| Minimise workload variance (fairness) | O3 | ↓ |
| Minimise expected coverage shortfall (dropout robustness) | O4 | ↓ |

**O4** is the key technical contribution — a closed-form surrogate for expected unmet demand under stochastic volunteer availability:

```
O4(X) = Σ_j  max(0, q_j − Σ_i x_ij · p_i)
```

where `p_i` is volunteer `i`'s reliability and `q_j` is task `j`'s demand. This avoids Monte Carlo sampling while correctly incentivising redundant or high-reliability assignments for critical tasks.

---

## Repository Structure

```
volunteer-assignment-nsga2/
│
├── volunteer_assignment.py          # Core module — all base classes
│   ├── SyntheticInstance            # Clustered Gaussian dataset generator
│   ├── Objectives                   # O1–O4 evaluation (vectorised NumPy)
│   ├── Encoding                     # Slot-expansion chromosome encoding
│   ├── Repair                       # Deterministic capacity-feasibility operator
│   ├── NSGA2                        # Full NSGA-II from scratch
│   ├── Baselines                    # RAG, WS-GA, Random Greedy
│   ├── Metrics                      # Hypervolume (exact 2-D), IGD
│   ├── Plots                        # All five paper figures (Fig. 2–5)
│   └── run_experiments()            # Reproduces Tables 2–3 and Figs. 2–5
│
├── volunteer_assignment_extended.py # Extension module — hybrid + sensitivity
│   ├── HybridInstance               # City-calibrated Warangal spatial model
│   ├── SensitivityAnalysis          # S1 reliability, S2 demand, S3 fairness
│   ├── ExtendedMetrics              # IGD, Spread-Δ, reference front builder
│   ├── StatTests                    # Wilcoxon rank-sum tests
│   ├── run_real_world_experiments() # Flood / Earthquake / Cyclone scenarios
│   ├── run_extended_synthetic()     # Small / Medium / Large + all metrics
│   └── _plot_*()                    # Figures R0–R4
│
├── run_experiments.py               # Unified runner — saves final_results.json
│
└── README.md                        # This file
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install numpy scipy matplotlib
```

That's it. No MOEA libraries, no special packages.

### 2. Run synthetic experiments only (~90 seconds)

Reproduces Tables 2–3 and Figures 2–5 from the paper.

```bash
python volunteer_assignment.py
```

Output → `./faceit_outputs/`

### 3. Run extended experiments (~5 minutes)

Adds hybrid scenarios (Flood/Earthquake/Cyclone), IGD, Spread, runtime analysis, sensitivity analysis, and Wilcoxon tests.

```bash
python volunteer_assignment_extended.py
```

Output → `./faceit_outputs_real/`

### 4. Run everything and save full results (~15 minutes)

Runs all 30-run experiments and saves `final_results.json` (used for Table 4 verification).

```bash
python run_experiments.py
```

---

## Experimental Configurations

### Synthetic instances (Table 2)

| Config | nv | nt | Runs | Pop | Gens |
|--------|----|----|------|-----|------|
| Small  | 40 | 15 | 30   | 35  | 45   |
| Medium | 70 | 25 | 30   | 50  | 60   |
| Large  | 100| 35 | 30   | 60  | 70   |

### Hybrid scenarios — Warangal city (Table 3)

| Scenario   | nv | nt | Reliability dist. | Runs |
|------------|----|----|-------------------|------|
| Flood      | 70 | 25 | Beta(3.0, 2.0)    | 30   |
| Earthquake | 80 | 28 | Beta(2.5, 2.5)    | 30   |
| Cyclone    | 60 | 20 | Beta(4.0, 1.5)    | 30   |

---

## Key Results

All results below are from `final_results.json` (30 independent runs each).

### Table 2 — Synthetic experiment metrics

| Config | HV (mean ± std) | IGD   | Spread (Δ) | Runtime |
|--------|-----------------|-------|------------|---------|
| Small  | 534.3 ± 139.3   | 0.342 |    0.438   |  ~1.4 s |
| Medium | 1306.6 ± 326.7  | 0.413 |    0.448   |  ~3.9 s |
| Large  | 2070.5 ± 393.3  | 0.342 |    0.453   |  ~6.6 s |

### Table 3 — Hybrid scenario metrics

| Scenario   | HV (mean ± std)  | IGD   | Spread (Δ) | Runtime |
|------------|------------------|-------|------------|---------|
| Flood      | 1623.9 ± 319.6   | 0.308 |    0.454   |  ~4.2 s |
| Earthquake | 1585.5 ± 394.3   | 0.316 |    0.453   |  ~5.1 s |
| Cyclone    | 1111.9 ± 226.7   | 0.300 |    0.443   |  ~3.2 s |

### Table 4 — Statistical validation (Wilcoxon, p < 0.0001 in all cases)

NSGA-II improvement over baselines on O4 (expected unmet demand):

| Config     | vs RAG  | vs WS-GA | vs Random Greedy |
|------------|---------|----------|------------------|
| Small      | 43.9%   | 36.6%    | 47.5%            |
| Medium     | 38.8%   | 35.2%    | 47.7%            |
| Large      | 36.4%   | 35.2%    | 45.2%            |
| Flood      | 33.0%   | 32.1%    | 41.3%            |
| Earthquake | 30.2%   | 31.2%    | 38.1%            |
| Cyclone    | 45.8%   | 41.9%    | 51.8%            |


---

## Algorithm Design

### Slot-expansion chromosome encoding

Each task `j` requiring `q_j` volunteers occupies `q_j` consecutive slots in the chromosome. The chromosome is a 1-D integer array of length `G = Σ q_j`, where each gene stores a volunteer index. This handles variable task demand naturally and makes the repair operator straightforward.

### Hybrid population initialisation

The starting population is seeded with three types:
- **Random** (1/3): uniform random gene values — ensures exploration
- **Reliability-greedy** (1/3): slots filled by reliability rank with 15% perturbation — seeds exploitation
- **Random remainder** (1/3): fills up to `pop_size`

### Repair operator

After every crossover and mutation, overloaded volunteers have their lowest-urgency assignments dropped until all capacity constraints are satisfied. This deterministic O(nv × nt) repair maintains feasibility throughout evolution without penalty functions.

### Hypervolume computation

HV is computed on the **2-D projection** of the Pareto front onto the (O1, O4) plane using the exact sweep-line algorithm. Reference point = 1.1 × per-dimension maximum across all solutions in the run. Full 4-D HV computation is deferred to future work.

---

## Figures Generated

| File | Description | Paper ref |
|------|-------------|-----------|
| `fig2_pareto.png` | Pareto fronts (O1 vs O4) for Small and Medium | Fig. 2 |
| `fig3_convergence.png` | HV convergence curves ± 1σ, all three configs | Fig. 3 |
| `fig4_tradeoff.png` | Fairness–distance scatter coloured by dropout risk | Fig. 4 |
| `fig5_barcomparison.png` | Avg objective values across all methods | Fig. 5 |
| `real_fig0_map.png` | Warangal city spatial layout, all three scenarios | Fig. R0 |
| `real_fig1_pareto.png` | Pareto fronts for Flood / Earthquake / Cyclone | Fig. R1 |
| `real_fig2_igd_spread.png` | IGD and Spread-Δ bars by scenario | Fig. R2 |
| `real_fig3_runtime.png` | Runtime per run, hybrid scenarios | Fig. R3 |
| `real_fig4_sensitivity.png` | Sensitivity analysis S1–S3 | Fig. R4 |

---

## Baselines

| Baseline | Description | O1 | O4 |
|----------|-------------|----|----|
| **Risk-Adjusted Greedy (RAG)** | Greedy min-cost matching over composite cost `c_ij = 0.5·d_ij + 0.3·(1−p_i) − 0.2·SM_ij` | Best | Worst |
| **Weighted-Sum GA (WS-GA)** | Single-objective scalarised GA, equal weights [0.25, 0.25, 0.25, 0.25] | Medium | Medium |
| **Random Greedy (RG)** | Random slot assignment + capacity repair | Worst | Worst |

---

## Limitations

The following limitations are disclosed in the paper (Section 7):

1. **Synthetic attributes** — Hybrid instances use a spatially grounded Warangal model, but skill vectors, reliability values, and task demands are synthetically generated from parametric distributions, not from a live volunteer registry.
2. **O4 independence assumption** — The O4 surrogate assumes each volunteer's reliability is independent of others. Correlated failures (shared transport, communication channels) are not modelled.
3. **Single-epoch formulation** — The framework optimises one decision epoch. Rolling-horizon re-dispatch and mid-incident volunteer departures are left to future work.
4. **Skill representation** — Cosine similarity does not distinguish between partially matched and fully certified volunteers.
5. **IGD non-transferability** — IGD values are relative to within-configuration reference fronts and cannot be compared across different problem families or studies.


---

## License

This code is released for academic reproducibility in conjunction with the FACEIT-2026 paper submission. Please contact the authors for any other use.
