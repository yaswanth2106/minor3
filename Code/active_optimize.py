"""
Active Learning Optimization — Round 2
=======================================
Optimizes 9 antenna parameters (stub + feed/patch) using
Gaussian Process surrogate + Expected Improvement.

Round 2 changes vs Round 1:
  - Added Wf, L1, r1 to optimization (9 vars total)
  - Relaxed S11 threshold: -10 → -8 dB
  - Reduced penalty weight: 50× → 10×
  - More initial samples: 20 → 30 (9D space)
  - Increased patience: 2 → 3

Usage:
    python active_optimize.py

Outputs:
    r2_optimization_data.csv      -- aggregated metrics per geometry
    r2_optimization_curves.csv    -- full S-param curves
    r2_optimization_top.csv       -- top 10 ranked geometries
    r2_optimization_progress.png  -- 4-panel summary plot
"""

import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from ansys.aedt.core import Hfss
import matplotlib.pyplot as plt
import os
import time

# ============================================================
# CONFIGURATION
# ============================================================
PARAM_NAMES = ["W2", "W3", "L4", "L6", "d", "q", "Wf", "L1", "r1"]
PARAM_BOUNDS = {
    # Stub parameters
    "W2": (0.8, 2.5),     # mm -- Stub base width
    "W3": (8.0, 16.0),    # mm -- Stub flag width
    "L4": (25.0, 38.0),   # mm -- Stub height
    "L6": (0.3, 2.0),     # mm -- Stub flag extension
    "d":  (15.0, 25.0),   # mm -- Element spacing
    "q":  (1.0, 5.0),     # mm -- Patch-to-stub gap
    # Feed/patch parameters (NEW in Round 2)
    "Wf": (2.0, 4.0),     # mm -- Feed line width
    "L1": (1.5, 3.5),     # mm -- Feed notch height
    "r1": (7.0, 9.5),     # mm -- Patch radius
}
FIXED_PARAMS = {}  # No fixed params in Round 2 — all are optimized

# Active learning settings
INITIAL_SAMPLES = 30      # More samples for 9D space
BATCH_SIZE = 5
MAX_ITERATIONS = 10       # More iterations for larger space
CONVERGENCE_PATIENCE = 3  # More patience before early stop
MIN_IMPROVEMENT = 0.5     # dB -- minimum score improvement to count

# File paths (Round 2 — separate from Round 1 data)
DATA_FILE = "r2_optimization_data.csv"
FULL_CURVES_FILE = "r2_optimization_curves.csv"
AEDT_PATH = r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt"

# UWB band for evaluation
FREQ_MIN = 3.1   # GHz
FREQ_MAX = 10.6  # GHz

# S11 constraint (RELAXED in Round 2: was -10.0 dB, now -8.0 dB)
S11_THRESHOLD = -8.0   # dB -- worst S11 must be below this
S11_PENALTY_WEIGHT = 10.0  # was 50.0 in Round 1


# ============================================================
# HFSS SIMULATION
# ============================================================
def connect_hfss():
    """Connect to the existing HFSS project."""
    print("  Connecting to HFSS...")
    hfss = Hfss(project=AEDT_PATH, design="HFSSDesign2")
    print("  Connected.")
    return hfss


def run_hfss_simulation(hfss, params):
    """
    Set parameters in HFSS, solve, and extract S-parameters.

    Parameters
    ----------
    hfss : Hfss
        Connected HFSS session.
    params : dict
        {param_name: value_in_mm} for the optimization variables.

    Returns
    -------
    freqs : np.ndarray
        Frequency points in GHz.
    s11_db, s21_db : np.ndarray
        S-parameter magnitudes in dB.
    """
    # Set optimization variables
    for name, val in params.items():
        hfss[name] = f"{val}mm"

    # Ensure fixed params stay at baseline
    for name, val in FIXED_PARAMS.items():
        hfss[name] = f"{val}mm"

    # Solve
    hfss.analyze()

    # Extract S-parameters
    data = hfss.post.get_solution_data(
        expressions=["S(1,1)", "S(2,1)"],
        setup_sweep_name="Setup1 : Sweep",
    )
    mag, phase = data.full_matrix_mag_phase

    s11_arr = mag["S(1,1)"]
    s21_arr = mag["S(2,1)"]

    freqs   = s11_arr[:, -2]   # frequency column
    s11_mag = s11_arr[:, -1]
    s21_mag = s21_arr[:, -1]

    s11_db = 20 * np.log10(np.maximum(s11_mag, 1e-15))
    s21_db = 20 * np.log10(np.maximum(s21_mag, 1e-15))

    return freqs, s11_db, s21_db


def compute_band_metrics(freqs, s11_db, s21_db):
    """
    Compute worst-case S11 and S21 within the UWB band.

    Returns
    -------
    worst_s11 : float
        Max S11 in band (closest to 0 = worst match).
    worst_s21 : float
        Max S21 in band (closest to 0 = worst isolation).
    score : float
        Objective to minimize: worst_s21 + penalty if S11 violated.
    """
    band_mask = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)

    if band_mask.sum() == 0:
        print("    [WARN] No frequency points in UWB band!")
        return 0.0, 0.0, 100.0

    s11_band = s11_db[band_mask]
    s21_band = s21_db[band_mask]

    worst_s11 = float(np.max(s11_band))  # max = closest to 0 = worst
    worst_s21 = float(np.max(s21_band))  # max = closest to 0 = worst

    # Score = worst S21 + penalty if S11 constraint violated
    # Penalty weight reduced in Round 2 so optimizer can focus on S21
    s11_penalty = max(0.0, worst_s11 - S11_THRESHOLD) * S11_PENALTY_WEIGHT
    score = worst_s21 + s11_penalty

    return worst_s11, worst_s21, score


# ============================================================
# LATIN HYPERCUBE SAMPLING
# ============================================================
def generate_lhs_samples(n_samples, seed=42):
    """Generate n space-filling LHS samples in the 6D parameter space."""
    n_dims = len(PARAM_NAMES)
    sampler = LatinHypercube(d=n_dims, seed=seed)
    unit_samples = sampler.random(n=n_samples)

    bounds_lo = np.array([PARAM_BOUNDS[p][0] for p in PARAM_NAMES])
    bounds_hi = np.array([PARAM_BOUNDS[p][1] for p in PARAM_NAMES])

    samples = []
    for i in range(n_samples):
        point = {}
        for j, name in enumerate(PARAM_NAMES):
            val = bounds_lo[j] + unit_samples[i, j] * (bounds_hi[j] - bounds_lo[j])
            point[name] = round(val, 2)
        samples.append(point)

    return samples


# ============================================================
# GAUSSIAN PROCESS SURROGATE
# ============================================================
def train_gp(X, y):
    """
    Train a Gaussian Process regressor on collected data.

    Uses Matern 5/2 kernel (smooth, suitable for engineering surfaces)
    with automatic hyperparameter optimization.

    Parameters
    ----------
    X : np.ndarray, shape (n, 6)
        Parameter values.
    y : np.ndarray, shape (n,)
        Objective scores.

    Returns
    -------
    gp : GaussianProcessRegressor
        Fitted GP.
    scaler : StandardScaler
        Input scaler (GP works better with normalized inputs).
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kernel = (
        ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3))
        * Matern(
            length_scale=np.ones(X.shape[1]),
            nu=2.5,
            length_scale_bounds=(1e-2, 1e2),
        )
        + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    )

    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        normalize_y=True,
        random_state=42,
    )
    gp.fit(X_scaled, y)

    return gp, scaler


def expected_improvement(X_candidates, gp, scaler, y_best, xi=0.01):
    """
    Compute Expected Improvement for candidate points.

    EI(x) = (y_best - mu(x)) * Phi(Z) + sigma(x) * phi(Z)
    where Z = (y_best - mu(x) - xi) / sigma(x)

    We are MINIMIZING the score, so improvement = y_best - prediction.
    """
    X_scaled = scaler.transform(X_candidates)
    mu, sigma = gp.predict(X_scaled, return_std=True)

    sigma = np.maximum(sigma, 1e-9)

    improvement = y_best - mu
    Z = (improvement - xi) / sigma
    ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)

    # EI should be non-negative
    ei = np.maximum(ei, 0.0)

    return ei


def suggest_next_batch(gp, scaler, y_best, batch_size):
    """
    Use Expected Improvement to suggest the next batch of points.

    Strategy: generate many random candidates, compute EI, select top
    candidates with a diversity filter to avoid clustering.
    """
    bounds = [PARAM_BOUNDS[p] for p in PARAM_NAMES]

    # Generate large random candidate pool
    n_random = 50000
    rng = np.random.default_rng()
    candidates = np.column_stack([
        rng.uniform(lo, hi, size=n_random)
        for lo, hi in bounds
    ])

    # Compute EI for all candidates
    ei_values = expected_improvement(candidates, gp, scaler, y_best)

    # Greedy selection with diversity filter
    selected = []
    mask = np.ones(len(candidates), dtype=bool)

    # Minimum distance between selected points (10% of average range)
    avg_range = np.mean([hi - lo for lo, hi in bounds])
    min_dist = avg_range * 0.10

    for _ in range(batch_size):
        # Find best EI among remaining candidates
        remaining_ei = ei_values.copy()
        remaining_ei[~mask] = -1.0
        best_idx = np.argmax(remaining_ei)

        if remaining_ei[best_idx] <= 0:
            # No positive EI left; add a random point for exploration
            remaining_indices = np.where(mask)[0]
            if len(remaining_indices) > 0:
                best_idx = rng.choice(remaining_indices)
            else:
                break

        selected.append(candidates[best_idx])

        # Remove nearby points to ensure diversity
        dists = np.linalg.norm(candidates - candidates[best_idx], axis=1)
        mask[dists < min_dist] = False

    selected = np.array(selected)
    return np.round(selected, 2)


# ============================================================
# DATA I/O
# ============================================================
def save_aggregated_row(df, params, worst_s11, worst_s21, score):
    """Append one row to the aggregated metrics DataFrame and save."""
    row = {**params, "worst_s11": worst_s11, "worst_s21": worst_s21, "score": score}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(DATA_FILE, index=False)
    return df


def save_full_curves(params, freqs, s11_db, s21_db):
    """Append full S-param curves to the curves CSV."""
    rows = []
    for f, a, b in zip(freqs, s11_db, s21_db):
        rows.append({**params, "freq_GHz": f, "S11_dB": a, "S21_dB": b})
    curve_df = pd.DataFrame(rows)
    write_header = not os.path.exists(FULL_CURVES_FILE)
    curve_df.to_csv(FULL_CURVES_FILE, mode="a", header=write_header, index=False)


# ============================================================
# PLOTTING
# ============================================================
def generate_plots(df):
    """Generate 4-panel optimization summary plot."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    n = len(df)
    evals = range(1, n + 1)

    # --- Panel 1: Score over evaluations ---
    ax = axes[0, 0]
    ax.plot(evals, df["score"].values, "o", alpha=0.3, markersize=4, color="steelblue")
    ax.plot(evals, df["score"].cummin().values, "-", linewidth=2, color="red",
            label="Best so far")
    ax.set_xlabel("Evaluation #")
    ax.set_ylabel("Score (lower = better)")
    ax.set_title("Optimization Progress")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Worst S21 over evaluations ---
    ax = axes[0, 1]
    ax.plot(evals, df["worst_s21"].values, "o", alpha=0.3, markersize=4, color="steelblue")
    # Track best feasible S21 (where S11 constraint is met)
    feasible = df[df["worst_s11"] < S11_THRESHOLD]
    if len(feasible) > 0:
        best_s21_series = df["worst_s21"].copy()
        # For infeasible points, set S21 to a large value so cummin ignores them
        best_s21_series[df["worst_s11"] >= S11_THRESHOLD] = 0
        cummin_s21 = best_s21_series.cummin()
        ax.plot(evals, cummin_s21.values, "-", linewidth=2, color="blue",
                label="Best feasible S21")
    ax.axhline(y=-25, color="red", linestyle="--", alpha=0.7, label="Paper baseline (−25 dB)")
    ax.axhline(y=-30, color="green", linestyle="--", alpha=0.7, label="Target (−30 dB)")
    ax.set_xlabel("Evaluation #")
    ax.set_ylabel("Worst S₂₁ in band (dB)")
    ax.set_title("Isolation Improvement")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Panel 3: S11 constraint check ---
    ax = axes[1, 0]
    colors = ["green" if s < S11_THRESHOLD else "red" for s in df["worst_s11"]]
    ax.scatter(evals, df["worst_s11"].values, c=colors, s=20, alpha=0.6)
    ax.axhline(y=S11_THRESHOLD, color="red", linestyle="--",
               label=f"S₁₁ < {S11_THRESHOLD} dB constraint")
    ax.set_xlabel("Evaluation #")
    ax.set_ylabel("Worst S₁₁ in band (dB)")
    ax.set_title("Impedance Match Constraint")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Panel 4: Parameter distribution of top 10 ---
    ax = axes[1, 1]
    top10 = df.nsmallest(10, "score")
    param_data = []
    for p in PARAM_NAMES:
        lo, hi = PARAM_BOUNDS[p]
        normalized = (top10[p] - lo) / (hi - lo)
        param_data.append(normalized.values)

    bp = ax.boxplot(param_data, labels=PARAM_NAMES, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightblue")
    ax.set_ylabel("Normalized value (0 = min, 1 = max)")
    ax.set_title("Top 10 Geometries: Parameter Distribution")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("r2_optimization_progress.png", dpi=150)
    print("  Saved r2_optimization_progress.png")


# ============================================================
# MAIN ACTIVE LEARNING LOOP
# ============================================================
def main():
    print("=" * 60)
    print("  ACTIVE LEARNING OPTIMIZATION")
    print("  UWB MIMO Antenna — Stub Dimensions")
    print("=" * 60)
    print(f"\n  Variables : {PARAM_NAMES}")
    print(f"  Fixed     : {FIXED_PARAMS}")
    print(f"  Bounds    :")
    for p in PARAM_NAMES:
        print(f"    {p:>3s}: {PARAM_BOUNDS[p][0]:>6.2f} – {PARAM_BOUNDS[p][1]:>6.2f} mm")
    print(f"\n  Initial samples : {INITIAL_SAMPLES}")
    print(f"  Batch size      : {BATCH_SIZE}")
    print(f"  Max iterations  : {MAX_ITERATIONS}")
    print(f"  Max total solves: {INITIAL_SAMPLES + MAX_ITERATIONS * BATCH_SIZE}")

    # ----------------------------------------------------------
    # Load existing data (resume support)
    # ----------------------------------------------------------
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
        print(f"\n  Resuming from {len(df)} existing evaluations.")
    else:
        df = pd.DataFrame(columns=PARAM_NAMES + ["worst_s11", "worst_s21", "score"])

    # ----------------------------------------------------------
    # Connect to HFSS
    # ----------------------------------------------------------
    hfss = connect_hfss()

    # ----------------------------------------------------------
    # PHASE A: Initial LHS sampling
    # ----------------------------------------------------------
    n_existing = len(df)
    if n_existing < INITIAL_SAMPLES:
        n_needed = INITIAL_SAMPLES - n_existing
        print(f"\n{'='*60}")
        print(f"  PHASE A: Initial LHS Sampling ({n_needed} remaining)")
        print(f"{'='*60}")

        all_lhs = generate_lhs_samples(INITIAL_SAMPLES)
        lhs_to_run = all_lhs[n_existing:]

        for i, params in enumerate(lhs_to_run, start=n_existing + 1):
            params_str = ", ".join(f"{k}={v}" for k, v in params.items())
            print(f"\n  [Init {i}/{INITIAL_SAMPLES}] {params_str}")
            t0 = time.time()

            try:
                freqs, s11_db, s21_db = run_hfss_simulation(hfss, params)
                worst_s11, worst_s21, score = compute_band_metrics(
                    freqs, s11_db, s21_db
                )

                save_full_curves(params, freqs, s11_db, s21_db)
                df = save_aggregated_row(df, params, worst_s11, worst_s21, score)

                elapsed = time.time() - t0
                print(
                    f"    → S11={worst_s11:.1f} dB, S21={worst_s21:.1f} dB, "
                    f"score={score:.2f}  ({elapsed:.0f}s)"
                )

            except Exception as e:
                print(f"    [ERROR] Simulation failed: {e}")
                # Save a penalty row so we don't retry this point
                df = save_aggregated_row(df, params, 0.0, 0.0, 100.0)
                continue

    # ----------------------------------------------------------
    # PHASE B: Active Learning Iterations
    # ----------------------------------------------------------
    best_score_history = []
    no_improve_count = 0

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n{'='*60}")
        print(f"  ACTIVE LEARNING — Iteration {iteration}/{MAX_ITERATIONS}")
        print(f"  Total evaluations: {len(df)}")
        print(f"{'='*60}")

        # --- Train GP ---
        X = df[PARAM_NAMES].values
        y = df["score"].values

        print("\n  Training Gaussian Process...")
        gp, scaler = train_gp(X, y)
        print(f"    Kernel: {gp.kernel_}")
        print(f"    Log-marginal-likelihood: {gp.log_marginal_likelihood_value_:.2f}")

        # --- Current best ---
        best_idx = int(np.argmin(y))
        y_best = y[best_idx]
        best_row = df.iloc[best_idx]
        best_params_str = ", ".join(
            f"{p}={best_row[p]:.2f}" for p in PARAM_NAMES
        )
        print(f"\n  Current best (eval #{best_idx + 1}):")
        print(f"    Score    = {y_best:.2f}")
        print(f"    S21      = {best_row['worst_s21']:.1f} dB")
        print(f"    S11      = {best_row['worst_s11']:.1f} dB")
        print(f"    Params   = {best_params_str}")

        best_score_history.append(y_best)

        # --- Check convergence ---
        if len(best_score_history) >= 2:
            improvement = best_score_history[-2] - best_score_history[-1]
            print(f"\n  Improvement from last iteration: {improvement:.3f}")
            if improvement < MIN_IMPROVEMENT:
                no_improve_count += 1
                print(
                    f"  No significant improvement "
                    f"({no_improve_count}/{CONVERGENCE_PATIENCE})"
                )
                if no_improve_count >= CONVERGENCE_PATIENCE:
                    print("\n  *** CONVERGED — stopping active learning ***")
                    break
            else:
                no_improve_count = 0

        # --- Suggest next batch ---
        print(f"\n  Computing Expected Improvement for {BATCH_SIZE} new points...")
        next_batch = suggest_next_batch(gp, scaler, y_best, BATCH_SIZE)
        print(f"  Suggested {len(next_batch)} points.")

        # --- Run suggested points in HFSS ---
        for j, point in enumerate(next_batch):
            params = dict(zip(PARAM_NAMES, point))
            params_str = ", ".join(f"{k}={v}" for k, v in params.items())
            print(f"\n  [{iteration}.{j+1}] {params_str}")
            t0 = time.time()

            try:
                freqs, s11_db, s21_db = run_hfss_simulation(hfss, params)
                worst_s11, worst_s21, score = compute_band_metrics(
                    freqs, s11_db, s21_db
                )

                save_full_curves(params, freqs, s11_db, s21_db)
                df = save_aggregated_row(df, params, worst_s11, worst_s21, score)

                elapsed = time.time() - t0
                marker = "  ★ NEW BEST!" if score < y_best else ""
                print(
                    f"    → S11={worst_s11:.1f} dB, S21={worst_s21:.1f} dB, "
                    f"score={score:.2f}  ({elapsed:.0f}s){marker}"
                )

                if score < y_best:
                    y_best = score

            except Exception as e:
                print(f"    [ERROR] Simulation failed: {e}")
                df = save_aggregated_row(df, params, 0.0, 0.0, 100.0)
                continue

    # ----------------------------------------------------------
    # FINAL REPORT
    # ----------------------------------------------------------
    print(f"\n{'='*60}")
    print("  OPTIMIZATION COMPLETE")
    print(f"{'='*60}")
    print(f"\n  Total HFSS evaluations: {len(df)}")

    # Filter out failed runs (score = 100)
    df_valid = df[df["score"] < 99.0].copy()
    df_sorted = df_valid.sort_values("score")

    print(f"\n  Top 5 geometries (by score):")
    print("  " + "-" * 75)
    for rank, (_, row) in enumerate(df_sorted.head(5).iterrows(), 1):
        params_str = ", ".join(f"{p}={row[p]:.2f}" for p in PARAM_NAMES)
        feasible = "✓" if row["worst_s11"] < S11_THRESHOLD else "✗"
        print(
            f"  #{rank} [{feasible}] S21={row['worst_s21']:.1f} dB, "
            f"S11={row['worst_s11']:.1f} dB | {params_str}"
        )

    # Baseline for comparison
    baseline = {
        "W2": 1.5, "W3": 12.4, "L4": 32.6, "L6": 1.0,
        "d": 20.0, "q": 2.5, "Wf": 3.0, "L1": 2.5, "r1": 8.4,
    }
    baseline_str = ", ".join(f"{k}={v}" for k, v in baseline.items())
    print(f"\n  Baseline: {baseline_str}")

    # Best feasible result
    feasible_df = df_sorted[df_sorted["worst_s11"] < S11_THRESHOLD]
    if len(feasible_df) > 0:
        best = feasible_df.iloc[0]
        print(f"\n  ★ Best feasible result:")
        print(f"    S21 = {best['worst_s21']:.1f} dB  (target: < -30 dB)")
        print(f"    S11 = {best['worst_s11']:.1f} dB  (constraint: < {S11_THRESHOLD} dB)")
        for p in PARAM_NAMES:
            diff = best[p] - baseline.get(p, 0)
            print(f"    {p} = {best[p]:.2f} mm  (Δ = {diff:+.2f})")
    else:
        print(f"\n  [!] No feasible result found (all S11 > {S11_THRESHOLD} dB)")

    # Save top results
    df_sorted.head(10).to_csv("r2_optimization_top.csv", index=False)
    print(f"\n  Saved r2_optimization_top.csv")

    # Generate plots
    print("\n  Generating plots...")
    generate_plots(df)




if __name__ == "__main__":
    main()
