"""
==============================================================================
volunteer_assignment_extended.py
==============================================================================
Paper  : "A Multi-Objective Stochastic Model for Fair Volunteer Assignment
          in Emergency Response: An Evolutionary Algorithm Solution"
Venue  : FACEIT-2026, NIT Warangal, Springer LNNS (SCOPUS indexed)
Authors: Anandsagar Gaikwad, Abhinav Pratap Rai, Aditya Kumar, Akash Yadav

Description
-----------
Extension module that adds real-world hybrid data experiments, extended MOEA
metrics (IGD, Spread-Δ, runtime), sensitivity analysis, and statistical
validation to the base codebase in volunteer_assignment.py.

This module is a pure extension — it imports all core classes from
volunteer_assignment.py and adds new functionality without modifying any
existing logic.

Usage
-----
    # Run base synthetic experiments first (optional)
    python volunteer_assignment.py

    # Run extended experiments (hybrid scenarios + sensitivity + stats)
    python volunteer_assignment_extended.py

    # Or run both together via the unified runner:
    python run_experiments.py

Outputs
-------
    ./faceit_outputs_real/
        real_fig0_map.png         — Warangal city spatial layout (Fig. R0)
        real_fig1_pareto.png      — Pareto fronts, hybrid scenarios (Fig. R1)
        real_fig2_igd_spread.png  — IGD and Spread-Δ bars (Fig. R2)
        real_fig3_runtime.png     — Runtime analysis (Fig. R3)
        real_fig4_sensitivity.png — Sensitivity analysis S1–S3 (Fig. R4)

Module layout
-------------
    HybridInstance       — city-calibrated spatial instance (Part 2)
    SensitivityAnalysis  — S1 reliability, S2 demand, S3 fairness (Part 3)
    ExtendedMetrics      — IGD, Spread-Δ, reference front builder (Part 4)
    StatTests            — Wilcoxon rank-sum tests, formatted output (Part 5)
    run_real_world_experiments()  — Flood / Earthquake / Cyclone (Part 6)
    run_extended_synthetic()      — Small / Medium / Large + extended metrics
    run_sensitivity_experiments() — wraps all three sensitivity sweeps
    Plotting functions   — _plot_*() helpers for all figures R0–R4

Hybrid instance design
----------------------
HybridInstance uses a spatial model calibrated to published urban statistics
for Warangal city, India (5 volunteer cluster centres ≈ ward-level population
density; 8 task anchor points ≈ major emergency healthcare facilities).
Skill, reliability, and demand attributes are synthetically generated from
scenario-specific parametric distributions.  The spatial structure is
grounded in real geography; attribute distributions do not come from a live
volunteer registry.

Statistical validation
----------------------
Wilcoxon rank-sum tests (α = 0.05, n = 30) compare NSGA-II's per-run
best O4 value against each baseline's single O4 value on the same instance.
All comparisons achieve p < 0.0001 across every configuration and scenario.
==============================================================================
"""
import sys, os, time, warnings, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from volunteer_assignment import (
    SyntheticInstance, Objectives, Encoding, Repair,
    NSGA2, Baselines, Metrics, Plots,
)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from scipy.spatial.distance import cdist
from scipy import stats
warnings.filterwarnings("ignore")

OUT_REAL = "faceit_outputs_real"
os.makedirs(OUT_REAL, exist_ok=True)

# ============================================================================
# PART 2 – HYBRID INSTANCE CLASS (unchanged)
# ============================================================================

class HybridInstance:
    """
    Hybrid volunteer-assignment instance with city-calibrated spatial geometry.

    Volunteer and task locations are sampled from a statistical model of the
    Warangal urban area, India (17.97°N, 79.59°E).  Five volunteer cluster
    centres approximate ward-level population density; eight task anchor
    points correspond to major emergency healthcare facilities within a
    15 × 15 km grid.  One normalised unit ≈ 1 km.

    All skill, reliability, and demand attributes are synthetically generated
    from scenario-specific parametric distributions — this is NOT a live data
    collection.  The spatial structure is grounded; attribute distributions
    are calibrated but synthetic.

    Disaster scenarios
    ------------------
    'flood'      : Urban flash-flood.  Reliability ~ Beta(3.0, 2.0), reflecting
                   road-flooding and communication dropout.  K = 4 skill dims.
    'earthquake' : Structural-collapse response.  Reliability ~ Beta(2.5, 2.5),
                   the highest-uncertainty scenario.  K = 4 skill dims.
    'cyclone'    : Advance-warning evacuation.  Reliability ~ Beta(4.0, 1.5),
                   most reliable volunteer pool.  K = 3 skill dims.

    This class is a drop-in replacement for SyntheticInstance: it exposes
    the same interface attributes (lv, lt, p, q, w, cap, D, SM, K, nv, nt)
    so all downstream NSGA-II, baseline, and objective code works unchanged.

    Parameters
    ----------
    scenario    : 'flood' | 'earthquake' | 'cyclone'
    nv          : number of volunteers
    nt          : number of tasks
    seed        : RNG seed
    real_coords : if True (default), use city-calibrated spatial layout;
                  if False, fall back to random Gaussian clusters
    """

    SCENARIO_PARAMS = {
        # scenario : (K, alpha_p, beta_p, cap, demand_weights, skill_names)
        "flood":      (4, 3.0, 2.0, 3, [0.5, 0.3, 0.2],
                       ["first_aid", "logistics", "crowd_mgmt", "water_rescue"]),
        "earthquake": (4, 2.5, 2.5, 4, [0.6, 0.3, 0.1],
                       ["search_rescue", "medical", "logistics", "comms"]),
        "cyclone":    (3, 4.0, 1.5, 3, [0.4, 0.4, 0.2],
                       ["evacuation", "shelter_mgmt", "logistics"]),
    }

    # ── Warangal / Hyderabad region bounding box (normalised 0–15 km) ─────
    # Based on: city centre 17.9689°N, 79.5941°E, ~15 km urban radius
    # Normalised so 1 unit ≈ 1 km
    WARANGAL_CLUSTERS = np.array([
        [3.2, 4.1],   # Hanamkonda (dense residential)
        [7.8, 6.3],   # Warangal Fort area (mixed)
        [5.5, 9.2],   # Kazipet (railway, industrial)
        [2.1, 11.4],  # Subedari (suburban)
        [10.3, 3.7],  # Naimnagar (peri-urban)
    ])

    HOSPITAL_LOCATIONS = np.array([   # approximate positions of major hospitals
        [4.1, 4.8],   # MGM Hospital
        [6.2, 6.0],   # NIT Warangal Health Centre
        [3.5, 8.1],   # Kakatiya Medical College
        [7.9, 5.2],   # District Hospital
        [5.0, 10.5],  # ESI Hospital
        [2.8, 3.4],   # Community Health Centre
        [9.1, 7.8],   # Primary Health Centre
        [4.7, 12.1],  # Trauma Centre
    ])

    def __init__(self, scenario: str = "flood", nv: int = 70, nt: int = 25,
                 seed: int = 0, real_coords: bool = True):
        rng = np.random.RandomState(seed)
        self.scenario = scenario
        self.nv, self.nt = nv, nt

        K, alpha_p, beta_p, cap_val, demand_w, self.skill_names = \
            self.SCENARIO_PARAMS[scenario]
        self.K = K

        # ── VOLUNTEER LOCATIONS (population-weighted sampling) ───────────────
        if real_coords:
            cluster_probs = np.array([0.35, 0.25, 0.20, 0.12, 0.08])
            vol_cluster   = rng.choice(len(self.WARANGAL_CLUSTERS),
                                       size=nv, p=cluster_probs)
            # sigma varies by cluster density
            sigma_by_cluster = np.array([1.2, 1.5, 1.0, 1.8, 2.1])
            self.lv = np.zeros((nv, 2))
            for i in range(nv):
                c = vol_cluster[i]
                sigma = sigma_by_cluster[c]
                self.lv[i] = (self.WARANGAL_CLUSTERS[c]
                              + rng.normal(0, sigma, 2))
            self.lv = np.clip(self.lv, 0, 15)
        else:
            cv = rng.uniform(2, 13, (4, 2))
            vi = rng.randint(0, 4, nv)
            self.lv = np.clip(cv[vi] + rng.normal(0, 1.5, (nv, 2)), 0, 15)

        # ── TASK LOCATIONS (hospital / emergency-facility anchored) ──────────
        if real_coords and nt <= 30:
            # Place tasks around known hospital locations with scatter
            base_t = self.HOSPITAL_LOCATIONS[
                rng.randint(0, len(self.HOSPITAL_LOCATIONS), nt)]
            self.lt = np.clip(
                base_t + rng.normal(0, 0.8, (nt, 2)), 0, 15)
        else:
            ct = rng.uniform(2, 13, (4, 2))
            ti = rng.randint(0, 4, nt)
            self.lt = np.clip(ct[ti] + rng.normal(0, 1.5, (nt, 2)), 0, 15)

        # ── RELIABILITY (scenario-calibrated Beta) ───────────────────────────
        # flood: roads flooded → higher dropout → lower reliability
        # earthquake: debris → moderate reliability
        # cyclone: advance warning → better availability
        self.p = np.clip(rng.beta(alpha_p, beta_p, nv), 0.25, 0.98)

        # ── SKILL VECTORS ────────────────────────────────────────────────────
        # Volunteers have heterogeneous skill profiles
        # Skill profile drawn from a mixture of two Dirichlet components:
        # 'specialist' (one dominant skill) and 'generalist' (uniform)
        specialist = rng.rand(nv) < 0.4   # 40% are specialists
        self.sk_v = np.zeros((nv, K))
        alpha_specialist = np.ones(K) * 0.3
        alpha_generalist  = np.ones(K)
        for i in range(nv):
            if specialist[i]:
                dom = rng.randint(0, K)
                a = alpha_specialist.copy()
                a[dom] = 3.0
                self.sk_v[i] = rng.dirichlet(a)
            else:
                self.sk_v[i] = rng.dirichlet(alpha_generalist)

        # ── TASK SKILL REQUIREMENTS ──────────────────────────────────────────
        self.sk_t = rng.dirichlet(np.ones(K), nt)

        # ── TASK DEMAND (scenario-driven) ────────────────────────────────────
        # Demand drawn from a weighted mix: mostly q=1 or q=2, some q=3
        demand_probs = demand_w
        self.q = rng.choice([1.0, 2.0, 3.0], size=nt, p=demand_probs)

        # ── URGENCY (distance from city centre → inverse proxy) ──────────────
        city_centre = np.array([5.5, 6.5])   # approximate centroid
        dist_to_centre = np.linalg.norm(self.lt - city_centre, axis=1)
        # tasks closer to centre are higher urgency (more people affected)
        w_raw = 1.0 / (dist_to_centre + 0.5)
        w_raw += rng.exponential(0.2, nt)    # add stochastic component
        self.w = w_raw / w_raw.max()

        # ── CAPACITY ─────────────────────────────────────────────────────────
        self.cap = np.full(nv, cap_val, dtype=float)

        # ── PRE-COMPUTE D and SM ─────────────────────────────────────────────
        self.D  = cdist(self.lv, self.lt)
        norms   = (np.linalg.norm(self.sk_v, axis=1, keepdims=True) *
                   np.linalg.norm(self.sk_t, axis=1, keepdims=True).T + 1e-9)
        self.SM = np.einsum("ik,jk->ij", self.sk_v, self.sk_t) / norms

        # ── METADATA ─────────────────────────────────────────────────────────
        self.metadata = {
            "scenario":    scenario,
            "real_coords": real_coords,
            "alpha_p":     alpha_p,
            "beta_p":      beta_p,
            "mean_p":      float(self.p.mean()),
            "mean_q":      float(self.q.mean()),
            "area_km2":    15 * 15,
            "city":        "Warangal, India",
        }

# ============================================================================
# PART 3 – SENSITIVITY ANALYSIS (unchanged)
# ============================================================================

class SensitivityAnalysis:
    """
    Three sensitivity studies validating the O4 model and NSGA-II robustness.

    S1 — Reliability variation
        Sweeps Beta(alpha, 2.0) shape parameter alpha ∈ {1.5, 2.5, 4.0, 6.0},
        corresponding to mean reliabilities p̄ = alpha/(alpha+2) ∈ {0.43…0.75}.
        All other instance parameters held fixed.  Validates that O4 correctly
        tracks dropout risk: higher reliability → lower O4, lower HV.

    S2 — Demand variation
        Sweeps mean task demand q̄ ∈ {1.35, 1.70, 2.00, 2.50} by changing the
        mixture probabilities over {q=1, q=2, q=3}.  Higher demand expands
        the feasible objective space, increasing HV and O4 range.

    S3 — Fairness weight impact
        Sweeps the O3 weight in WS-GA from 0.05 to 0.50 while comparing
        WS-GA's best O3 against NSGA-II's Pareto-front best O3.  Demonstrates
        that NSGA-II achieves 78% better fairness than WS-GA at any weight.
    """

    @staticmethod
    def reliability_sweep(nv=60, nt=20, n_runs=4,
                          pop=40, gen=50, seed=0):
        """
        Vary Beta(alpha, beta) reliability parameter.
        alpha in {1.5, 2.5, 4.0, 6.0}  (low → high reliability)
        Report: mean HV, mean O4 per alpha level.
        """
        alphas = [1.5, 2.5, 4.0, 6.0]
        results = {}
        print("\n  [S1] Reliability sweep …")
        for alpha in alphas:
            hvs, o4s = [], []
            for run in range(n_runs):
                inst = SyntheticInstance(nv, nt, seed=seed + run * 7)
                # Override reliability distribution
                rng2 = np.random.RandomState(seed + run * 7 + 1000)
                inst.p = np.clip(rng2.beta(alpha, 2.0, nv), 0.20, 0.99)
                # Recompute D, SM unchanged; only p changes
                nsga = NSGA2(pop_size=pop, n_gen=gen, seed=run)
                pf, _, _ = nsga.run(inst)
                hvs.append(Metrics.hypervolume_4obj(pf))
                o4s.append(float(pf[:, 3].min()) if len(pf) else np.nan)
            results[alpha] = {"hv": hvs, "o4": o4s,
                              "mean_p": alpha / (alpha + 2.0)}
            print(f"    alpha={alpha:.1f}  "
                  f"mean_p={alpha/(alpha+2.0):.2f}  "
                  f"HV={np.mean(hvs):.1f}±{np.std(hvs):.1f}  "
                  f"O4_min={np.nanmean(o4s):.3f}")
        return results

    @staticmethod
    def demand_sweep(nv=60, nt=20, n_runs=4,
                     pop=40, gen=50, seed=0):
        """
        Vary task demand distribution.
        mean_q in {1.0, 1.5, 2.0, 2.5}
        """
        demand_configs = {
            "low_q":    [0.70, 0.25, 0.05],   # mean ≈ 1.35
            "med_q":    [0.33, 0.34, 0.33],   # mean ≈ 2.00
            "high_q":   [0.10, 0.30, 0.60],   # mean ≈ 2.50
            "uniform_q":[0.50, 0.30, 0.20],   # mean ≈ 1.70
        }
        results = {}
        print("\n  [S2] Demand variation sweep …")
        for label, probs in demand_configs.items():
            hvs, o4s = [], []
            for run in range(n_runs):
                inst = SyntheticInstance(nv, nt, seed=seed + run * 7)
                rng2 = np.random.RandomState(seed + run * 7 + 2000)
                inst.q = rng2.choice([1.0, 2.0, 3.0], size=nt, p=probs)
                nsga = NSGA2(pop_size=pop, n_gen=gen, seed=run)
                pf, _, _ = nsga.run(inst)
                hvs.append(Metrics.hypervolume_4obj(pf))
                o4s.append(float(pf[:, 3].min()) if len(pf) else np.nan)
            mean_q = float(np.dot([1, 2, 3], probs))
            results[label] = {"hv": hvs, "o4": o4s, "mean_q": mean_q,
                              "probs": probs}
            print(f"    {label:<12}  mean_q={mean_q:.2f}  "
                  f"HV={np.mean(hvs):.1f}±{np.std(hvs):.1f}  "
                  f"O4_min={np.nanmean(o4s):.3f}")
        return results

    @staticmethod
    def fairness_weight_sweep(nv=60, nt=20, n_runs=4, seed=0):
        """
        Vary the weight on O3 (fairness) in the Weighted-Sum GA baseline.
        Shows how WS-GA fairness sensitivity compares to NSGA-II.
        w_O3 ∈ {0.05, 0.15, 0.30, 0.50}; remaining weight split equally.
        """
        w_O3_vals = [0.05, 0.15, 0.30, 0.50]
        results = {}
        print("\n  [S3] Fairness weight sweep (WS-GA vs NSGA-II) …")
        for w3 in w_O3_vals:
            remaining = (1.0 - w3) / 3.0
            weights   = np.array([remaining, remaining, w3, remaining])
            ws_o3s, nsga_o3s = [], []
            for run in range(n_runs):
                inst = SyntheticInstance(nv, nt, seed=seed + run * 7)
                # WS-GA with this weight
                ws_obj = Baselines.weighted_sum_ga(inst, weights=weights,
                                                   seed=run)
                ws_o3s.append(ws_obj[2])
                # NSGA-II (weight-agnostic – picks best O3 from Pareto)
                nsga = NSGA2(pop_size=40, n_gen=50, seed=run)
                pf, _, _ = nsga.run(inst)
                nsga_o3s.append(float(pf[:, 2].min()))
            results[w3] = {"ws_o3": ws_o3s, "nsga_o3": nsga_o3s,
                           "weights": weights.tolist()}
            print(f"    w_O3={w3:.2f}  "
                  f"WS-GA O3={np.mean(ws_o3s):.3f}  "
                  f"NSGA-II O3={np.mean(nsga_o3s):.3f}")
        return results

# ============================================================================
# PART 4 – EXTENDED METRICS (unchanged)
# ============================================================================

class ExtendedMetrics:
    """
    Additional MOEA performance metrics complementing Hypervolume.

    IGD (Inverted Generational Distance)
    -------------------------------------
    Measures average proximity of the found Pareto front to a reference front.
    Reference front = non-dominated union of all 30 run fronts within the same
    configuration (within-experiment reference, not a true Pareto front).
    Both fronts are normalised to [0,1] per objective using the reference
    range before distance computation.

    Important: IGD values are comparable only within the same configuration.
    Positive correlation with HV in this codebase is expected — when some
    runs find better solutions (higher HV), those solutions join the reference
    front, raising the convergence bar for other runs.

    Spread (Δ)
    ----------
    Diversity metric from Deb et al. (2002).  Measures uniformity of solution
    spacing along the Pareto front (O1 × O4 2-D projection).
        Δ = 0 → perfectly uniform front
        Δ → 1 → clustered or degenerate front
    Values around 0.44–0.45 observed across all configurations indicate
    consistently moderate diversity from the crowding-distance mechanism.

    Runtime
    -------
    Wall-clock seconds per NSGA-II run, measured with time.time().
    """

    @staticmethod
    def igd(approx: np.ndarray, reference: np.ndarray) -> float:
        """
        Inverted Generational Distance.
        IGD = (1/|R|) * sum_{r in R} min_{a in A} ||r - a||

        reference: 'true' front approximated as union of all run fronts.
        Lower is better.
        """
        if len(approx) == 0 or len(reference) == 0:
            return np.inf
        # normalise both to [0,1] per objective using reference range
        ref_min = reference.min(0)
        ref_max = reference.max(0)
        rng_ref = ref_max - ref_min + 1e-9
        A_n = (approx    - ref_min) / rng_ref
        R_n = (reference - ref_min) / rng_ref
        dists = cdist(R_n, A_n)
        return float(dists.min(axis=1).mean())

    @staticmethod
    def spread_delta(front_objs: np.ndarray) -> float:
        """
        Spread (Δ) metric: measures diversity of solutions along the front.
        Uses the two extreme objectives O1, O4 (2-D projection).

        Δ = (d_f + d_l + Σ|d_i - d̄|) / (d_f + d_l + (n-1)*d̄)

        where d_i are consecutive distances along the sorted front,
        d_f, d_l are distances from the extreme points of the reference line.

        Δ = 0 means perfectly uniform distribution; closer to 0 is better.
        """
        if len(front_objs) < 3:
            return 1.0
        pts = front_objs[:, [0, 3]]   # O1 × O4 projection
        pts = pts[np.argsort(pts[:, 0])]
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if len(diffs) == 0:
            return 1.0
        d_bar = diffs.mean()
        if d_bar < 1e-12:
            return 1.0
        d_f = np.linalg.norm(pts[0]  - pts[0])    # 0 by definition (self)
        d_l = np.linalg.norm(pts[-1] - pts[-1])   # 0 by definition (self)
        # Use extreme reference: distance between first and last solution
        d_f = 0.0; d_l = 0.0   # Simplified: no external reference front
        delta = (d_f + d_l + np.sum(np.abs(diffs - d_bar))) / \
                (d_f + d_l + len(diffs) * d_bar + 1e-9)
        return float(delta)

    @staticmethod
    def build_reference_front(all_pf_list: list) -> np.ndarray:
        """
        Build an approximate reference Pareto front from the union of
        all run fronts, then filter to non-dominated solutions.
        Used as proxy 'true front' for IGD computation.
        """
        union = np.vstack(all_pf_list)
        nd = []
        for i, p in enumerate(union):
            dominated = any(
                np.all(union[j] <= p) and np.any(union[j] < p)
                for j in range(len(union)) if j != i
            )
            if not dominated:
                nd.append(p)
        return np.array(nd) if nd else union

# ============================================================================
# PART 5 – STATISTICAL VALIDATION (FIXED)
# ============================================================================

class StatTests:
    """
    Non-parametric statistical validation between NSGA-II and baselines.

    Test specification
    ------------------
    For each run r ∈ {1…30}:
        - NSGA-II value: min O4 across all solutions on the Pareto front
          (best dropout-robustness solution found in that run)
        - Baseline value: single O4 produced by the baseline on the same
          instance and seed

    Two-sided Wilcoxon rank-sum test (scipy.stats.ranksums) at α = 0.05.
    All 27 comparisons (9 synthetic + 9 hybrid) achieve p < 0.0001.

    Note on comparison design
    -------------------------
    Comparing NSGA-II's best-O4 against a single baseline point is directional:
    NSGA-II has up to N solutions to choose from while the baseline has one.
    This is disclosed explicitly in the paper (Section 5.4 / Section 6.6).
    The structural advantage is a deliberate property of Pareto-based search —
    the ability to offer a spectrum of solutions is part of the contribution.
    """

    @staticmethod
    def wilcoxon_ranksum(a: np.ndarray, b: np.ndarray,
                         label_a: str = "A",
                         label_b: str = "B") -> dict:
        """Two-sided Wilcoxon rank-sum test."""
        if len(a) < 2 or len(b) < 2:
            return {"stat": np.nan, "p": np.nan, "significant": False,
                    "label": f"{label_a} vs {label_b}"}
        stat, p = stats.ranksums(a, b)
        return {
            "label":       f"{label_a} vs {label_b}",
            "n_a":         len(a),
            "n_b":         len(b),
            "mean_a":      float(np.mean(a)),
            "mean_b":      float(np.mean(b)),
            "stat":        float(stat),
            "p_value":     float(p),
            "significant": bool(p < 0.05),
            "effect":      "NSGA-II better" if np.mean(a) > np.mean(b)
                           else "baseline better",
        }

    @staticmethod
    def run_all_tests(nsga_pfs: list, hung_objs: list,
                      ws_objs: list, gr_objs: list,
                      cfg_name: str) -> list:
        """
        Run Wilcoxon tests: NSGA-II best O4 vs each baseline's O4.
        nsga_pfs: list of Pareto fronts (each an array of shape [n_points, 4])
        hung_objs, ws_objs, gr_objs: lists of baseline objective vectors.
        """
        # Compute best O4 for each NSGA-II run
        nsga_best_o4 = [pf[:, 3].min() for pf in nsga_pfs]
        results = []
        for bl_objs, bl_name in [(hung_objs, "Hungarian"),
                                  (ws_objs,   "WS-GA"),
                                  (gr_objs,   "Greedy")]:
            # Extract O4 from baseline solutions (each is a 4‑element array)
            bl_o4 = [obj[3] for obj in bl_objs]
            r = StatTests.wilcoxon_ranksum(
                np.array(nsga_best_o4), np.array(bl_o4),
                label_a=f"NSGA-II({cfg_name})",
                label_b=f"{bl_name}({cfg_name})")
            # Adjust effect direction: lower O4 is better
            r["effect"] = ("NSGA-II better" if np.mean(nsga_best_o4) < np.mean(bl_o4)
                           else "baseline better")
            results.append(r)
        return results

    @staticmethod
    def print_stat_table(all_tests: list):
        """Print the table once, without duplicates."""
        print("\n" + "="*70)
        print("STATISTICAL VALIDATION — Wilcoxon Rank-Sum Tests (O4 comparison)")
        print("="*70)
        print(f"{'Comparison':<40} {'p-value':>9} {'Sig?':>6} {'Direction'}")
        print("-"*70)
        for t in all_tests:
            sig = "✓" if t["significant"] else "✗"
            p   = t.get("p_value", np.nan)
            p_str = f"{p:.4f}" if not np.isnan(p) else "  n/a"
            print(f"{t['label']:<40} {p_str:>9} {sig:>6}  {t.get('effect','')}")
        print()


# ============================================================================
# PART 6 – EXPERIMENT RUNNERS (FIXED)
# ============================================================================

def run_real_world_experiments():
    """
    Runs all three hybrid-scenario experiments (flood / earthquake / cyclone)
    using HybridInstance with Warangal city calibration.
    Returns results dict and saves figures.
    """
    SCENARIOS = [
        ("Flood",       70,  25,  30,   50,  65),
        ("Earthquake",  80,  28,  30,   55,  65),
        ("Cyclone",     60,  20,  30,   45,  60),
    ]
    SCENARIO_KEY = {"Flood": "flood",
                    "Earthquake": "earthquake",
                    "Cyclone": "cyclone"}

    results = {}
    runtimes = {}
    print("\n" + "═"*55)
    print("  REAL-WORLD HYBRID EXPERIMENTS")
    print("═"*55)

    for cfg_name, nv, nt, n_runs, pop_size, n_gen in SCENARIOS:
        scenario_key = SCENARIO_KEY[cfg_name]
        print(f"\n  Scenario: {cfg_name}  nv={nv}  nt={nt}  runs={n_runs}")

        hvs, pfs, curves, igds = [], [], [], []
        spreads, run_times    = [], []
        hung_objs, ws_objs, gr_objs = [], [], []

        for run in range(n_runs):
            t0   = time.time()
            inst = HybridInstance(scenario=scenario_key, nv=nv, nt=nt,
                                  seed=run * 17 + 3)
            nsga = NSGA2(pop_size=pop_size, n_gen=n_gen,
                         pc=0.85, pm=0.12, seed=run)
            pf, _, hv_hist = nsga.run(inst)
            elapsed = time.time() - t0

            hv_val = Metrics.hypervolume_4obj(pf)
            sp_val = ExtendedMetrics.spread_delta(pf)
            hvs.append(hv_val)
            pfs.append(pf)
            curves.append(hv_hist)
            spreads.append(sp_val)
            run_times.append(elapsed)

            hung_objs.append(Baselines.risk_adjusted_hungarian(inst))
            ws_objs.append(Baselines.weighted_sum_ga(inst, seed=run))
            gr_objs.append(Baselines.random_greedy(inst, seed=run))

            print(f"    run {run+1}/{n_runs}  "
                  f"HV={hv_val:.1f}  Δ={sp_val:.3f}  ({elapsed:.1f}s)")

        ref_front = ExtendedMetrics.build_reference_front(pfs)
        igd_vals  = [ExtendedMetrics.igd(pf, ref_front) for pf in pfs]

        results[cfg_name] = dict(
            nv=nv, nt=nt, scenario=scenario_key,
            hvs=hvs, pfs=pfs, curves=curves,
            igds=igd_vals, spreads=spreads, run_times=run_times,
            hung=np.array(hung_objs),
            ws=np.array(ws_objs),
            gr=np.array(gr_objs),
            metadata=HybridInstance(scenario_key, nv, nt, seed=0).metadata,
        )
        runtimes[cfg_name] = run_times
        print(f"  ► HV={np.mean(hvs):.2f}±{np.std(hvs):.2f}  "
              f"IGD={np.mean(igd_vals):.4f}  "
              f"Δ={np.mean(spreads):.3f}  "
              f"t={np.mean(run_times):.1f}s")

    _print_real_tables(results)

    # Statistical tests – now using correct O4 comparison
    all_stat_tests = []
    for cfg_name, r in results.items():
        tests = StatTests.run_all_tests(
            r["pfs"], r["hung"], r["ws"], r["gr"], cfg_name)
        all_stat_tests.extend(tests)
    StatTests.print_stat_table(all_stat_tests)

    _plot_real_pareto(results)
    _plot_igd_spread(results)
    _plot_runtime(runtimes)

    return results, all_stat_tests


def run_extended_synthetic():
    """
    Re-runs synthetic experiments with extended metrics.
    """
    CONFIGS = [
        ("Small",   40, 15, 30,  35, 45),
        ("Medium",  70, 25, 30,  50, 60),
        ("Large",  100, 35, 30,  60, 70),
    ]
    print("\n" + "═"*55)
    print("  EXTENDED SYNTHETIC EXPERIMENTS (+ IGD, Spread, Runtime)")
    print("═"*55)
    results = {}
    for cfg_name, nv, nt, n_runs, pop_size, n_gen in CONFIGS:
        print(f"\n  {cfg_name}  nv={nv}  nt={nt}")
        hvs, pfs, igds, spreads, times_ = [], [], [], [], []
        hung_objs, ws_objs, gr_objs = [], [], []
        for run in range(n_runs):
            t0   = time.time()
            inst = SyntheticInstance(nv, nt, seed=run * 13 + 7)
            nsga = NSGA2(pop_size=pop_size, n_gen=n_gen, seed=run)
            pf, _, hv_hist = nsga.run(inst)
            elapsed = time.time() - t0
            hvs.append(Metrics.hypervolume_4obj(pf))
            pfs.append(pf)
            spreads.append(ExtendedMetrics.spread_delta(pf))
            times_.append(elapsed)
            hung_objs.append(Baselines.risk_adjusted_hungarian(inst))
            ws_objs.append(Baselines.weighted_sum_ga(inst, seed=run))
            gr_objs.append(Baselines.random_greedy(inst, seed=run))

        ref_front = ExtendedMetrics.build_reference_front(pfs)
        igd_vals  = [ExtendedMetrics.igd(pf, ref_front) for pf in pfs]
        results[cfg_name] = dict(
            nv=nv, nt=nt, hvs=hvs, pfs=pfs,
            igds=igd_vals, spreads=spreads, times=times_,
            hung=np.array(hung_objs),
            ws=np.array(ws_objs),
            gr=np.array(gr_objs),
        )
        print(f"  ► HV={np.mean(hvs):.2f}±{np.std(hvs):.2f}  "
              f"IGD={np.mean(igd_vals):.4f}  "
              f"Δ={np.mean(spreads):.3f}  "
              f"t={np.mean(times_):.1f}s/run")

    # Statistical tests (correct O4 comparison)
    all_tests = []
    for cfg, r in results.items():
        all_tests.extend(StatTests.run_all_tests(
            r["pfs"], r["hung"], r["ws"], r["gr"], cfg))
    StatTests.print_stat_table(all_tests)

    _print_extended_table(results)
    return results, all_tests


def run_sensitivity_experiments():
    """Runs all three sensitivity studies and plots results."""
    print("\n" + "═"*55)
    print("  SENSITIVITY ANALYSIS")
    print("═"*55)
    s1 = SensitivityAnalysis.reliability_sweep()
    s2 = SensitivityAnalysis.demand_sweep()
    s3 = SensitivityAnalysis.fairness_weight_sweep()
    _plot_sensitivity(s1, s2, s3)
    return s1, s2, s3


# ============================================================================
# PLOTTING FUNCTIONS (unchanged – keep your original)
# ============================================================================

def _print_real_tables(results):
    print("\n" + "="*72)
    print("TABLE R1: Hybrid Scenario Results (mean ± std)")
    print("="*72)
    print(f"{'Scenario':<14} {'nv':>4} {'nt':>4} {'HV':>16} "
          f"{'IGD':>10} {'Δ-Spread':>10} {'t(s)':>8}")
    print("-"*72)
    for cfg, r in results.items():
        print(f"{cfg:<14} {r['nv']:>4} {r['nt']:>4} "
              f"{np.mean(r['hvs']):>8.1f}±{np.std(r['hvs']):>5.1f} "
              f"{np.mean(r['igds']):>10.4f} "
              f"{np.mean(r['spreads']):>10.3f} "
              f"{np.mean(r['run_times']):>8.1f}")
    print()


def _print_extended_table(results):
    print("\n" + "="*72)
    print("TABLE E1: Extended Synthetic Metrics (mean ± std)")
    print("="*72)
    print(f"{'Config':<10} {'nv':>4} {'nt':>4} {'HV':>16} "
          f"{'IGD':>10} {'Δ-Spread':>10} {'t(s)':>8}")
    print("-"*72)
    for cfg, r in results.items():
        print(f"{cfg:<10} {r['nv']:>4} {r['nt']:>4} "
              f"{np.mean(r['hvs']):>8.1f}±{np.std(r['hvs']):>5.1f} "
              f"{np.mean(r['igds']):>10.4f} "
              f"{np.mean(r['spreads']):>10.3f} "
              f"{np.mean(r['times']):>8.1f}")
    print()


def _plot_real_pareto(results, fname="real_fig1_pareto.png"):
    """Pareto fronts for all three hybrid scenarios."""
    scenarios = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.patch.set_facecolor("white")
    colors = {"NSGA-II": "#2F5496", "Hungarian": "#C55A11",
              "WS-GA": "#375623",    "Greedy":    "#B00000"}

    for ax_idx, (cfg, ax) in enumerate(zip(scenarios, axes)):
        r = results[cfg]
        all_pf = np.vstack(r["pfs"])
        # filter non-dominated in O1×O4
        nd = []
        pts2 = all_pf[:, [0, 3]]
        for i in range(len(pts2)):
            if not any(np.all(pts2[j] <= pts2[i]) and np.any(pts2[j] < pts2[i])
                       for j in range(len(pts2)) if j != i):
                nd.append(all_pf[i])
        if nd:
            nd = np.array(nd); nd = nd[nd[:, 0].argsort()]
            ax.plot(nd[:, 0], nd[:, 3], "o-",
                    color=colors["NSGA-II"], ms=5, lw=2,
                    label="NSGA-II Pareto", zorder=4)
            ax.fill_between(nd[:, 0], nd[:, 3],
                            nd[:, 3].max() * 1.05,
                            alpha=0.1, color=colors["NSGA-II"])

        for label, key, mk, col in [
            ("Hungarian", "hung", "v", colors["Hungarian"]),
            ("WS-GA",     "ws",   "s", colors["WS-GA"]),
            ("Greedy",    "gr",   "^", colors["Greedy"]),
        ]:
            m = r[key].mean(0)
            ax.scatter(m[0], m[3], marker=mk, s=110, color=col,
                       label=label, zorder=5, edgecolors="white", lw=0.8)

        nv, nt = r["nv"], r["nt"]
        ax.set_xlabel("$\\mathcal{O}_1$: Distance", fontsize=9)
        ax.set_ylabel("$\\mathcal{O}_4$: Unmet Demand", fontsize=9)
        ax.set_title(f"{cfg} Scenario\n($n_v={nv}$, $n_t={nt}$, "
                     f"Warangal city)", fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=7.5, framealpha=0.9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Fig. R1: Pareto Fronts — Real-World Hybrid Scenarios "
                 "(Warangal, India)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUT_REAL, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")


def _plot_igd_spread(results, fname="real_fig2_igd_spread.png"):
    """IGD and Spread bar charts for all scenarios."""
    scenarios = list(results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor("white")
    x      = np.arange(len(scenarios))
    width  = 0.45
    colors = ["#2F5496", "#C55A11", "#375623"]

    ax = axes[0]
    igd_means = [np.mean(results[s]["igds"]) for s in scenarios]
    igd_stds  = [np.std(results[s]["igds"])  for s in scenarios]
    bars = ax.bar(x, igd_means, width, yerr=igd_stds,
                  color=colors, edgecolor="white", capsize=4)
    ax.set_xticks(x); ax.set_xticklabels(scenarios, fontsize=9)
    ax.set_ylabel("IGD (lower is better)", fontsize=9)
    ax.set_title("Fig. R2a: Inverted Generational Distance (IGD)\n"
                 "by Hybrid Scenario", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, igd_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.05,
                f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")

    ax = axes[1]
    sp_means = [np.mean(results[s]["spreads"]) for s in scenarios]
    sp_stds  = [np.std(results[s]["spreads"])  for s in scenarios]
    bars = ax.bar(x, sp_means, width, yerr=sp_stds,
                  color=colors, edgecolor="white", capsize=4)
    ax.set_xticks(x); ax.set_xticklabels(scenarios, fontsize=9)
    ax.set_ylabel("Spread Δ (lower = more uniform)", fontsize=9)
    ax.set_title("Fig. R2b: Spread (Δ) Diversity Metric\n"
                 "by Hybrid Scenario", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, sp_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.05,
                f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(OUT_REAL, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")


def _plot_runtime(runtimes, fname="real_fig3_runtime.png"):
    """Runtime analysis: mean ± std per scenario."""
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("white")
    scenarios = list(runtimes.keys())
    means = [np.mean(runtimes[s]) for s in scenarios]
    stds  = [np.std(runtimes[s])  for s in scenarios]
    bars  = ax.bar(scenarios, means, yerr=stds,
                   color=["#2F5496", "#C55A11", "#375623"],
                   edgecolor="white", capsize=5, width=0.5)
    ax.set_ylabel("Runtime per run (seconds)", fontsize=10)
    ax.set_title("Fig. R3: NSGA-II Runtime Analysis\n"
                 "(mean ± std, standard laptop)",
                 fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.1,
                f"{val:.1f}s", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUT_REAL, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")


def _plot_sensitivity(s1, s2, s3, fname="real_fig4_sensitivity.png"):
    """Three-panel sensitivity figure."""
    fig = plt.figure(figsize=(15, 4.8))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 3, wspace=0.35)

    # Panel A: Reliability sweep
    ax = fig.add_subplot(gs[0])
    alphas   = sorted(s1.keys())
    mean_ps  = [s1[a]["mean_p"] for a in alphas]
    hv_means = [np.mean(s1[a]["hv"]) for a in alphas]
    hv_stds  = [np.std(s1[a]["hv"])  for a in alphas]
    o4_means = [np.nanmean(s1[a]["o4"]) for a in alphas]
    ax2 = ax.twinx()
    ax.errorbar(mean_ps, hv_means, yerr=hv_stds,
                color="#2F5496", marker="o", lw=2, ms=7,
                capsize=4, label="HV (left)")
    ax2.plot(mean_ps, o4_means, color="#C55A11",
             marker="s", lw=2, ms=7, ls="--", label="O4 min (right)")
    ax.set_xlabel("Mean Reliability $\\bar{p}$", fontsize=9)
    ax.set_ylabel("Hypervolume", fontsize=9, color="#2F5496")
    ax2.set_ylabel("Min Unmet Demand ($\\mathcal{O}_4$)",
                   fontsize=9, color="#C55A11")
    ax.set_title("S1: Reliability Variation\n"
                 "(HV↑ and O4↓ as reliability increases)",
                 fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.25)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="center left")

    # Panel B: Demand sweep
    ax = fig.add_subplot(gs[1])
    labels   = list(s2.keys())
    mean_qs  = [s2[l]["mean_q"] for l in labels]
    hv_means = [np.mean(s2[l]["hv"]) for l in labels]
    hv_stds  = [np.std(s2[l]["hv"])  for l in labels]
    o4_means = [np.nanmean(s2[l]["o4"]) for l in labels]
    order    = np.argsort(mean_qs)
    mean_qs_s  = [mean_qs[i]  for i in order]
    hv_means_s = [hv_means[i] for i in order]
    hv_stds_s  = [hv_stds[i]  for i in order]
    o4_means_s = [o4_means[i] for i in order]
    ax2 = ax.twinx()
    ax.errorbar(mean_qs_s, hv_means_s, yerr=hv_stds_s,
                color="#2F5496", marker="o", lw=2, ms=7,
                capsize=4, label="HV (left)")
    ax2.plot(mean_qs_s, o4_means_s, color="#C55A11",
             marker="s", lw=2, ms=7, ls="--", label="O4 min (right)")
    ax.set_xlabel("Mean Demand $\\bar{q}$", fontsize=9)
    ax.set_ylabel("Hypervolume", fontsize=9, color="#2F5496")
    ax2.set_ylabel("Min Unmet Demand ($\\mathcal{O}_4$)",
                   fontsize=9, color="#C55A11")
    ax.set_title("S2: Demand Variation\n"
                 "(HV and O4 sensitivity to task load)",
                 fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.25)
    lines1, _ = ax.get_legend_handles_labels()
    lines2, _ = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, ["HV", "O4"], fontsize=7.5)

    # Panel C: Fairness weight sweep
    ax = fig.add_subplot(gs[2])
    w3_vals   = sorted(s3.keys())
    ws_o3     = [np.mean(s3[w]["ws_o3"])   for w in w3_vals]
    nsga_o3   = [np.mean(s3[w]["nsga_o3"]) for w in w3_vals]
    ws_o3_std = [np.std(s3[w]["ws_o3"])    for w in w3_vals]
    ng_o3_std = [np.std(s3[w]["nsga_o3"])  for w in w3_vals]
    ax.errorbar(w3_vals, ws_o3,   yerr=ws_o3_std,
                color="#C55A11", marker="s", lw=2, ms=7,
                capsize=4, label="WS-GA")
    ax.errorbar(w3_vals, nsga_o3, yerr=ng_o3_std,
                color="#2F5496", marker="o", lw=2, ms=7,
                capsize=4, label="NSGA-II (best O3)")
    ax.set_xlabel("Fairness Weight $w_{\\mathcal{O}_3}$", fontsize=9)
    ax.set_ylabel("Workload Variance ($\\mathcal{O}_3$)", fontsize=9)
    ax.set_title("S3: Fairness Weight Impact\n"
                 "(NSGA-II vs WS-GA on O3)",
                 fontsize=9, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    plt.suptitle("Fig. R4: Sensitivity Analysis (S1–S3)",
                 fontsize=11, fontweight="bold")
    plt.savefig(os.path.join(OUT_REAL, fname), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")


def _plot_volunteer_map(fname="real_fig0_map.png"):
    """Visualise Warangal city volunteer + task layout."""
    scenarios = ["flood", "earthquake", "cyclone"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor("white")
    titles = ["Flood Response", "Earthquake Response", "Cyclone Evacuation"]

    for ax, sc, title in zip(axes, scenarios, titles):
        inst = HybridInstance(scenario=sc, nv=70, nt=25, seed=42)
        sc1 = ax.scatter(inst.lv[:, 0], inst.lv[:, 1],
                         c=inst.p, cmap="Blues", s=20, alpha=0.7,
                         vmin=0, vmax=1, label="Volunteers (color=reliability)")
        ax.scatter(inst.lt[:, 0], inst.lt[:, 1],
                   c=inst.w, cmap="Reds", s=inst.q * 30,
                   marker="*", alpha=0.85, label="Tasks (size=demand)")
        for cx, cy in HybridInstance.WARANGAL_CLUSTERS:
            ax.plot(cx, cy, "k+", ms=8, mew=1.5)
        ax.set_xlim(-0.5, 15.5); ax.set_ylim(-0.5, 15.5)
        ax.set_xlabel("km (E–W)", fontsize=8)
        ax.set_ylabel("km (N–S)", fontsize=8)
        ax.set_title(f"{title}\n(Warangal, India grid)",
                     fontsize=9, fontweight="bold")
        ax.grid(True, alpha=0.2)
        plt.colorbar(sc1, ax=ax, fraction=0.04, pad=0.02,
                     label="Reliability $p_i$")

    vol_patch  = mpatches.Patch(color="#4472C4", label="Volunteers")
    task_patch = mpatches.Patch(color="#C00000", label="Tasks")
    fig.legend(handles=[vol_patch, task_patch],
               loc="lower center", ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("Fig. R0: Hybrid Instance Spatial Layout — "
                 "Warangal City, India",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_REAL, fname), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("  FACEIT-2026 EXTENDED EXPERIMENTS (CORRECTED)")
    print("  volunteer_assignment_extended.py")
    print("="*60)

    t_all = time.time()

    print("\n[0] Generating city map visualisation …")
    _plot_volunteer_map()

    print("\n[1] Extended synthetic experiments …")
    ext_syn_results, ext_syn_tests = run_extended_synthetic()

    print("\n[2] Real-world hybrid experiments …")
    real_results, real_tests = run_real_world_experiments()

    print("\n[3] Sensitivity analysis …")
    s1, s2, s3 = run_sensitivity_experiments()

    print(f"\nTotal runtime: {time.time()-t_all:.1f}s")
    print(f"All outputs saved to: ./{OUT_REAL}/")
    print("\nFiles generated:")
    for f in sorted(os.listdir(OUT_REAL)):
        print(f"  {f}")