"""
==============================================================================
run_experiments.py  —  Unified experiment runner
==============================================================================
Runs ALL experiments from the paper in one command and saves the complete
results to final_results.json (used for Table 4 verification and paper audit).

    python run_experiments.py

Expected total runtime: 10–18 minutes on a standard laptop (Intel Core i5,
32 GB RAM).  Results saved to ./final_results.json.

Output structure
----------------
    {
        "synthetic":       { "Small": {...}, "Medium": {...}, "Large": {...} },
        "synthetic_tests": [ list of Wilcoxon test result dicts ],
        "real":            { "Flood": {...}, "Earthquake": {...}, "Cyclone": {...} },
        "real_tests":      [ list of Wilcoxon test result dicts ]
    }

Each config dict contains: hvs, pfs, igds, spreads, times/run_times,
hung (Risk-Adjusted Greedy objectives), ws (WS-GA objectives),
gr (Random Greedy objectives), and metadata.

Note: Pareto front solutions (pfs) are stored as lists of lists (not ndarrays)
for JSON serialisation.  Use numpy.array(run_pf) to recover numeric arrays.
==============================================================================
"""

import json
import time
import numpy as np
from volunteer_assignment_extended import (
    run_real_world_experiments,
    run_extended_synthetic,
)

print("="*60)
print("RUNNING FINAL EXPERIMENTS (30 runs per config)")
print("="*60)

start = time.time()

# Run ONCE (functions already handle multiple runs)
syn_results, syn_tests = run_extended_synthetic()
real_results, real_tests = run_real_world_experiments()

end = time.time()

print("\nDONE")
print(f"Total time: {(end-start)/60:.2f} minutes")

# Save properly (NOT string)
final_output = {
    "synthetic": syn_results,
    "synthetic_tests": syn_tests,
    "real": real_results,
    "real_tests": real_tests
}

def convert(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    return obj

with open("final_results.json", "w") as f:
    json.dump(final_output, f, indent=2, default=convert)