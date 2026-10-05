"""
Multi-Objective Active Learning — Round 3
==========================================
Optimizes 9 antenna parameters for 7 MIMO performance metrics using
Gaussian Process surrogate + Expected Improvement.

Key difference from Round 1/2:
  - Extracts FULL complex 2x2 S-matrix (S11, S12, S21, S22)
  - Computes 7 MIMO metrics: S11, S21, ECC, DG, CCL, TARC, bandwidth
  - Multi-objective score with weighted penalties

Usage:
    python active_optimize_r3.py

Outputs:
    r3_data.csv             -- aggregated metrics per geometry
    r3_curves.csv           -- full S-param curves (complex)
    r3_top.csv              -- top 10 ranked geometries
    r3_progress.png         -- summary plots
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
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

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
    # Feed/patch parameters
    "Wf": (2.0, 4.0),     # mm -- Feed line width
    "L1": (1.5, 3.5),     # mm -- Feed notch height
    "r1": (7.0, 9.5),     # mm -- Patch radius
}
FIXED_PARAMS = {}  # All params are optimized

BASELINE = {
    "W2": 1.5, "W3": 12.4, "L4": 32.6, "L6": 1.0,
    "d": 20.0, "q": 2.5, "Wf": 3.0, "L1": 2.5, "r1": 8.4,
}

# Active learning settings (Lean budget: 8 initial + 4 AL iterations x 2 = 16 total)
INITIAL_SAMPLES = 8
BATCH_SIZE = 2
MAX_ITERATIONS = 4
CONVERGENCE_PATIENCE = 2
MIN_IMPROVEMENT = 0.5

# File paths
DATA_FILE = "r3_data.csv"
FULL_CURVES_FILE = "r3_curves.csv"
AEDT_PATH = r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt"

# UWB band
FREQ_MIN = 3.1   # GHz
FREQ_MAX = 10.6  # GHz

# Constraint thresholds
S11_THRESHOLD = -10.0     # dB
ECC_THRESHOLD = 0.5       # must be below
CCL_THRESHOLD = 0.4       # bits/s/Hz, must be below

# Penalty weights for multi-objective score
W_S21 = 1.0               # primary: isolation
W_S11 = 10.0              # penalty per dB above threshold
W_ECC = 100.0             # penalty per unit above threshold
W_BW = 0.5                # reward per GHz of bandwidth


# ============================================================
# MIMO METRICS (computed from complex S-parameters)
# ============================================================
def compute_ecc(s11_c, s12_c, s21_c, s22_c):
    """
    Envelope Correlation Coefficient from S-parameters.
    ECC = |S11*·S12 + S21*·S22|² /
          ((1-|S11|²-|S21|²)(1-|S22|²-|S12|²))
    Returns ECC per frequency point.
    """
    numerator = np.abs(
        np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c
    ) ** 2

    denom1 = 1.0 - np.abs(s11_c)**2 - np.abs(s21_c)**2
    denom2 = 1.0 - np.abs(s22_c)**2 - np.abs(s12_c)**2

    # Clamp to avoid division by zero or negative values
    denom1 = np.maximum(denom1, 1e-10)
    denom2 = np.maximum(denom2, 1e-10)

    ecc = numerator / (denom1 * denom2)
    return np.clip(ecc, 0.0, 1.0)


def compute_dg(ecc):
    """Diversity Gain: DG = 10 * sqrt(1 - ECC²)"""
    return 10.0 * np.sqrt(np.maximum(1.0 - ecc**2, 0.0))


def compute_tarc(s11_c, s12_c, s21_c, s22_c):
    """
    Total Active Reflection Coefficient (equal excitation).
    TARC = sqrt(|S11+S12|² + |S21+S22|²) / sqrt(2)
    Returns TARC in dB per frequency point.
    """
    tarc_lin = np.sqrt(
        np.abs(s11_c + s12_c)**2 + np.abs(s21_c + s22_c)**2
    ) / np.sqrt(2.0)
    tarc_db = 20.0 * np.log10(np.maximum(tarc_lin, 1e-15))
    return tarc_db


def compute_ccl(s11_c, s12_c, s21_c, s22_c):
    """
    Channel Capacity Loss.
    CCL = -log2(det(ψ))
    where ψ_ii = 1-|Sii|²-|Sij|², ψ_ij = -(Sii*·Sij + Sji*·Sjj)
    Returns CCL per frequency point (bits/s/Hz).
    """
    psi11 = 1.0 - np.abs(s11_c)**2 - np.abs(s12_c)**2
    psi22 = 1.0 - np.abs(s22_c)**2 - np.abs(s21_c)**2
    psi12 = -(np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c)
    psi21 = -(np.conj(s22_c) * s21_c + np.conj(s12_c) * s11_c)

    det_psi = psi11 * psi22 - psi12 * psi21
    det_psi_real = np.real(det_psi)
    det_psi_real = np.maximum(det_psi_real, 1e-15)

    ccl = -np.log2(det_psi_real)
    return ccl


def compute_bandwidth(freqs, s11_db, threshold=-10.0):
    """
    Compute -10 dB bandwidth from S11 curve.
    Returns bandwidth in GHz.
    """
    below_threshold = s11_db < threshold
    if not np.any(below_threshold):
        return 0.0

    # Find connected regions below threshold
    indices = np.where(below_threshold)[0]
    if len(indices) == 0:
        return 0.0

    # Total bandwidth (sum of all regions below threshold)
    freq_below = freqs[below_threshold]
    bw = freq_below[-1] - freq_below[0]
    return float(bw)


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
    Set parameters, solve, extract full complex 2x2 S-matrix.

    Returns
    -------
    freqs : np.ndarray
        Frequency points in GHz.
    s11_c, s12_c, s21_c, s22_c : np.ndarray (complex)
        Complex S-parameters at each frequency.
    """
    # Set all parameters
    for name, val in params.items():
        hfss[name] = f"{val}mm"
    for name, val in FIXED_PARAMS.items():
        hfss[name] = f"{val}mm"

    # Solve specifically Setup1 sweep
    try:
        hfss.analyze_setup("Setup1")
    except Exception:
        hfss.analyze()

    # Extract full S-matrix (all 4 parameters)
    data = hfss.post.get_solution_data(
        expressions=["S(1,1)", "S(1,2)", "S(2,1)", "S(2,2)"],
        setup_sweep_name="Setup1 : Sweep",
    )
    mag, phase = data.full_matrix_mag_phase

    # Extract magnitude and phase arrays
    s11_mag = mag["S(1,1)"][:, -1]
    s12_mag = mag["S(1,2)"][:, -1]
    s21_mag = mag["S(2,1)"][:, -1]
    s22_mag = mag["S(2,2)"][:, -1]

    s11_ph = np.deg2rad(phase["S(1,1)"][:, -1])
    s12_ph = np.deg2rad(phase["S(1,2)"][:, -1])
    s21_ph = np.deg2rad(phase["S(2,1)"][:, -1])
    s22_ph = np.deg2rad(phase["S(2,2)"][:, -1])

    freqs = mag["S(1,1)"][:, -2]

    # Convert to complex
    s11_c = s11_mag * np.exp(1j * s11_ph)
    s12_c = s12_mag * np.exp(1j * s12_ph)
    s21_c = s21_mag * np.exp(1j * s21_ph)
    s22_c = s22_mag * np.exp(1j * s22_ph)

    return freqs, s11_c, s12_c, s21_c, s22_c


def compute_all_metrics(freqs, s11_c, s12_c, s21_c, s22_c):
    """
    Compute all 7 MIMO metrics from the full complex S-matrix.

    Returns
    -------
    metrics : dict
        All aggregated band metrics.
    per_freq : dict
        Per-frequency arrays for curve saving.
    """
    band_mask = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)

    if band_mask.sum() == 0:
        print("    [WARN] No frequency points in UWB band!")
        return None, None

    # dB magnitudes
    s11_db = 20 * np.log10(np.maximum(np.abs(s11_c), 1e-15))
    s21_db = 20 * np.log10(np.maximum(np.abs(s21_c), 1e-15))
    s12_db = 20 * np.log10(np.maximum(np.abs(s12_c), 1e-15))
    s22_db = 20 * np.log10(np.maximum(np.abs(s22_c), 1e-15))

    # Per-frequency MIMO metrics
    ecc = compute_ecc(s11_c, s12_c, s21_c, s22_c)
    dg = compute_dg(ecc)
    tarc_db = compute_tarc(s11_c, s12_c, s21_c, s22_c)
    ccl = compute_ccl(s11_c, s12_c, s21_c, s22_c)

    # Band-aggregated metrics
    s11_band = s11_db[band_mask]
    s21_band = s21_db[band_mask]
    ecc_band = ecc[band_mask]
    dg_band = dg[band_mask]
    tarc_band = tarc_db[band_mask]
    ccl_band = ccl[band_mask]

    worst_s11 = float(np.max(s11_band))
    worst_s21 = float(np.max(s21_band))
    worst_ecc = float(np.max(ecc_band))
    min_dg = float(np.min(dg_band))
    worst_tarc = float(np.max(tarc_band))
    worst_ccl = float(np.max(np.real(ccl_band)))
    bandwidth = compute_bandwidth(freqs, s11_db)

    # Multi-objective score
    score = W_S21 * worst_s21  # primary: minimize worst isolation
    score += W_S11 * max(0.0, worst_s11 - S11_THRESHOLD)   # S11 penalty
    score += W_ECC * max(0.0, worst_ecc - ECC_THRESHOLD)    # ECC penalty
    score -= W_BW * bandwidth                                # reward bandwidth

    metrics = {
        "worst_s11": worst_s11,
        "worst_s21": worst_s21,
        "worst_ecc": worst_ecc,
        "min_dg": min_dg,
        "worst_tarc": worst_tarc,
        "worst_ccl": worst_ccl,
        "bandwidth": bandwidth,
        "score": score,
    }

    per_freq = {
        "freqs": freqs,
        "S11_dB": s11_db, "S12_dB": s12_db,
        "S21_dB": s21_db, "S22_dB": s22_db,
        "ECC": ecc, "DG": dg,
        "TARC_dB": tarc_db, "CCL": np.real(ccl),
    }

    return metrics, per_freq


# ============================================================
# LATIN HYPERCUBE SAMPLING
# ============================================================
def generate_lhs_samples(n_samples, seed=42):
    """Generate n space-filling LHS samples in the 9D parameter space."""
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
    """Train a GP regressor on collected data."""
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
    """Compute Expected Improvement (minimization)."""
    X_scaled = scaler.transform(X_candidates)
    mu, sigma = gp.predict(X_scaled, return_std=True)
    sigma = np.maximum(sigma, 1e-9)
    improvement = y_best - mu
    Z = (improvement - xi) / sigma
    ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
    return np.maximum(ei, 0.0)


def suggest_next_batch(gp, scaler, y_best, batch_size):
    """Use EI to suggest next batch with diversity filter."""
    bounds = [PARAM_BOUNDS[p] for p in PARAM_NAMES]
    n_random = 50000
    rng = np.random.default_rng()
    candidates = np.column_stack([
        rng.uniform(lo, hi, size=n_random) for lo, hi in bounds
    ])

    ei_values = expected_improvement(candidates, gp, scaler, y_best)

    selected = []
    mask = np.ones(len(candidates), dtype=bool)
    avg_range = np.mean([hi - lo for lo, hi in bounds])
    min_dist = avg_range * 0.10

    for _ in range(batch_size):
        remaining_ei = ei_values.copy()
        remaining_ei[~mask] = -1.0
        best_idx = np.argmax(remaining_ei)
        if remaining_ei[best_idx] <= 0:
            remaining_indices = np.where(mask)[0]
            if len(remaining_indices) > 0:
                best_idx = rng.choice(remaining_indices)
            else:
                break
        selected.append(candidates[best_idx])
        dists = np.linalg.norm(candidates - candidates[best_idx], axis=1)
        mask[dists < min_dist] = False

    return np.round(np.array(selected), 2)


# ============================================================
# DATA I/O
# ============================================================
METRIC_COLS = ["worst_s11", "worst_s21", "worst_ecc", "min_dg",
               "worst_tarc", "worst_ccl", "bandwidth", "score"]


def save_aggregated_row(df, params, metrics):
    """Append one row with all metrics and save."""
    row = {**params, **metrics}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(DATA_FILE, index=False)
    return df


def save_full_curves(params, per_freq):
    """Append full S-param + MIMO metric curves to CSV."""
    rows = []
    n = len(per_freq["freqs"])
    for i in range(n):
        row = {**params}
        row["freq_GHz"] = per_freq["freqs"][i]
        for key in ["S11_dB", "S12_dB", "S21_dB", "S22_dB",
                     "ECC", "DG", "TARC_dB", "CCL"]:
            row[key] = per_freq[key][i]
        rows.append(row)
    curve_df = pd.DataFrame(rows)
    write_header = not os.path.exists(FULL_CURVES_FILE)
    curve_df.to_csv(FULL_CURVES_FILE, mode="a", header=write_header, index=False)


# ============================================================
# PLOTTING
# ============================================================
def generate_plots(df):
    """Generate 6-panel summary plot."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    n = len(df)
    evals = range(1, n + 1)

    # 1. Score progress
    ax = axes[0, 0]
    ax.plot(evals, df["score"].values, "o", alpha=0.3, markersize=4, color="steelblue")
    ax.plot(evals, df["score"].cummin().values, "-", linewidth=2, color="red", label="Best")
    ax.set_xlabel("Evaluation #")
    ax.set_ylabel("Score (lower = better)")
    ax.set_title("Multi-Objective Score")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Worst S21
    ax = axes[0, 1]
    ax.plot(evals, df["worst_s21"].values, "o", alpha=0.3, markersize=4, color="steelblue")
    ax.axhline(y=-25, color="red", linestyle="--", alpha=0.7, label="Paper (-25 dB)")
    ax.axhline(y=-30, color="green", linestyle="--", alpha=0.7, label="Target (-30 dB)")
    ax.set_xlabel("Evaluation #")
    ax.set_ylabel("Worst S₂₁ (dB)")
    ax.set_title("Isolation")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Worst ECC
    ax = axes[0, 2]
    ax.plot(evals, df["worst_ecc"].values, "o", alpha=0.5, markersize=4, color="purple")
    ax.axhline(y=0.5, color="red", linestyle="--", label="Threshold (0.5)")
    ax.axhline(y=0.01, color="green", linestyle="--", label="Ideal (< 0.01)")
    ax.set_xlabel("Evaluation #")
    ax.set_ylabel("Worst ECC in band")
    ax.set_title("Envelope Correlation")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    # 4. Bandwidth
    ax = axes[1, 0]
    ax.plot(evals, df["bandwidth"].values, "o", alpha=0.5, markersize=4, color="teal")
    ax.axhline(y=7.5, color="green", linestyle="--", label="Full UWB (7.5 GHz)")
    ax.set_xlabel("Evaluation #")
    ax.set_ylabel("Bandwidth (GHz)")
    ax.set_title("-10 dB Bandwidth")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 5. Min DG
    ax = axes[1, 1]
    ax.plot(evals, df["min_dg"].values, "o", alpha=0.5, markersize=4, color="orange")
    ax.axhline(y=9.95, color="green", linestyle="--", label="Ideal (> 9.95)")
    ax.set_xlabel("Evaluation #")
    ax.set_ylabel("Min DG in band (dB)")
    ax.set_title("Diversity Gain")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 6. Parameter distribution of top 10
    ax = axes[1, 2]
    top10 = df.nsmallest(10, "score")
    param_data = []
    for p in PARAM_NAMES:
        lo, hi = PARAM_BOUNDS[p]
        normalized = (top10[p] - lo) / (hi - lo)
        param_data.append(normalized.values)
    bp = ax.boxplot(param_data, tick_labels=PARAM_NAMES, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightblue")
    ax.set_ylabel("Normalized (0=min, 1=max)")
    ax.set_title("Top 10: Parameter Distribution")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("r3_progress.png", dpi=150)
    print("  Saved r3_progress.png")


# ============================================================
# MAIN ACTIVE LEARNING LOOP
# ============================================================
def main():
    print("=" * 65)
    print("  MULTI-OBJECTIVE ACTIVE LEARNING — Round 3")
    print("  UWB MIMO Antenna — 9 params, 7 metrics")
    print("=" * 65)
    print(f"\n  Variables : {PARAM_NAMES}")
    print(f"  Bounds    :")
    for p in PARAM_NAMES:
        print(f"    {p:>3s}: {PARAM_BOUNDS[p][0]:>6.2f} – {PARAM_BOUNDS[p][1]:>6.2f} mm")
    print(f"\n  Metrics   : S11, S21, ECC, DG, CCL, TARC, Bandwidth")
    print(f"  Initial   : {INITIAL_SAMPLES}")
    print(f"  Batch     : {BATCH_SIZE}")
    print(f"  Max iters : {MAX_ITERATIONS}")
    print(f"  Max solves: {INITIAL_SAMPLES + MAX_ITERATIONS * BATCH_SIZE}")

    # Load existing data (resume support)
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
        print(f"\n  Resuming from {len(df)} existing evaluations.")
    else:
        df = pd.DataFrame(columns=PARAM_NAMES + METRIC_COLS)

    # Connect to HFSS
    hfss = connect_hfss()

    # ----------------------------------------------------------
    # PHASE A: Initial LHS sampling
    # ----------------------------------------------------------
    n_existing = len(df)
    if n_existing < INITIAL_SAMPLES:
        n_needed = INITIAL_SAMPLES - n_existing
        print(f"\n{'='*65}")
        print(f"  PHASE A: Initial LHS Sampling ({n_needed} remaining)")
        print(f"{'='*65}")

        all_lhs = generate_lhs_samples(INITIAL_SAMPLES)
        lhs_to_run = all_lhs[n_existing:]

        for i, params in enumerate(lhs_to_run, start=n_existing + 1):
            params_str = ", ".join(f"{k}={v}" for k, v in params.items())
            print(f"\n  [Init {i}/{INITIAL_SAMPLES}] {params_str}")
            t0 = time.time()

            try:
                freqs, s11_c, s12_c, s21_c, s22_c = run_hfss_simulation(hfss, params)
                metrics, per_freq = compute_all_metrics(freqs, s11_c, s12_c, s21_c, s22_c)

                if metrics is None:
                    df = save_aggregated_row(df, params, {k: 0.0 for k in METRIC_COLS[:-1]} | {"score": 100.0})
                    continue

                save_full_curves(params, per_freq)
                df = save_aggregated_row(df, params, metrics)

                elapsed = time.time() - t0
                print(
                    f"    → S11={metrics['worst_s11']:.1f} dB, "
                    f"S21={metrics['worst_s21']:.1f} dB, "
                    f"ECC={metrics['worst_ecc']:.4f}, "
                    f"DG={metrics['min_dg']:.2f}, "
                    f"BW={metrics['bandwidth']:.1f} GHz, "
                    f"score={metrics['score']:.2f}  ({elapsed:.0f}s)"
                )

            except Exception as e:
                print(f"    [ERROR] {e}")
                df = save_aggregated_row(df, params, {k: 0.0 for k in METRIC_COLS[:-1]} | {"score": 100.0})
                continue

    # ----------------------------------------------------------
    # PHASE B: Active Learning Iterations
    # ----------------------------------------------------------
    best_score_history = []
    no_improve_count = 0

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n{'='*65}")
        print(f"  ACTIVE LEARNING — Iteration {iteration}/{MAX_ITERATIONS}")
        print(f"  Total evaluations: {len(df)}")
        print(f"{'='*65}")

        X = df[PARAM_NAMES].values
        y = df["score"].values

        print("\n  Training Gaussian Process...")
        gp, scaler = train_gp(X, y)

        best_idx = int(np.argmin(y))
        y_best = y[best_idx]
        best_row = df.iloc[best_idx]
        print(f"\n  Current best (eval #{best_idx + 1}):")
        print(f"    Score = {y_best:.2f}")
        print(f"    S21   = {best_row['worst_s21']:.1f} dB")
        print(f"    S11   = {best_row['worst_s11']:.1f} dB")
        print(f"    ECC   = {best_row['worst_ecc']:.4f}")
        print(f"    DG    = {best_row['min_dg']:.2f} dB")
        print(f"    BW    = {best_row['bandwidth']:.1f} GHz")
        params_str = ", ".join(f"{p}={best_row[p]:.2f}" for p in PARAM_NAMES)
        print(f"    Params= {params_str}")

        best_score_history.append(y_best)

        # Convergence check
        if len(best_score_history) >= 2:
            improvement = best_score_history[-2] - best_score_history[-1]
            print(f"\n  Improvement: {improvement:.3f}")
            if improvement < MIN_IMPROVEMENT:
                no_improve_count += 1
                print(f"  No significant improvement ({no_improve_count}/{CONVERGENCE_PATIENCE})")
                if no_improve_count >= CONVERGENCE_PATIENCE:
                    print("\n  *** CONVERGED ***")
                    break
            else:
                no_improve_count = 0

        # Suggest next batch
        print(f"\n  Suggesting {BATCH_SIZE} new points via EI...")
        next_batch = suggest_next_batch(gp, scaler, y_best, BATCH_SIZE)

        for j, point in enumerate(next_batch):
            params = dict(zip(PARAM_NAMES, point))
            params_str = ", ".join(f"{k}={v}" for k, v in params.items())
            print(f"\n  [{iteration}.{j+1}] {params_str}")
            t0 = time.time()

            try:
                freqs, s11_c, s12_c, s21_c, s22_c = run_hfss_simulation(hfss, params)
                metrics, per_freq = compute_all_metrics(freqs, s11_c, s12_c, s21_c, s22_c)

                if metrics is None:
                    df = save_aggregated_row(df, params, {k: 0.0 for k in METRIC_COLS[:-1]} | {"score": 100.0})
                    continue

                save_full_curves(params, per_freq)
                df = save_aggregated_row(df, params, metrics)

                elapsed = time.time() - t0
                marker = "  ★ NEW BEST!" if metrics["score"] < y_best else ""
                print(
                    f"    → S11={metrics['worst_s11']:.1f} dB, "
                    f"S21={metrics['worst_s21']:.1f} dB, "
                    f"ECC={metrics['worst_ecc']:.4f}, "
                    f"BW={metrics['bandwidth']:.1f} GHz, "
                    f"score={metrics['score']:.2f}  ({elapsed:.0f}s){marker}"
                )

                if metrics["score"] < y_best:
                    y_best = metrics["score"]

            except Exception as e:
                print(f"    [ERROR] {e}")
                df = save_aggregated_row(df, params, {k: 0.0 for k in METRIC_COLS[:-1]} | {"score": 100.0})
                continue

    # ----------------------------------------------------------
    # FINAL REPORT
    # ----------------------------------------------------------
    print(f"\n{'='*65}")
    print("  OPTIMIZATION COMPLETE")
    print(f"{'='*65}")
    print(f"\n  Total HFSS evaluations: {len(df)}")

    df_valid = df[df["score"] < 99.0].copy()
    df_sorted = df_valid.sort_values("score")

    print(f"\n  Top 5 geometries:")
    print("  " + "-" * 90)
    for rank, (_, row) in enumerate(df_sorted.head(5).iterrows(), 1):
        params_str = ", ".join(f"{p}={row[p]:.2f}" for p in PARAM_NAMES)
        s11_ok = "✓" if row["worst_s11"] < S11_THRESHOLD else "✗"
        ecc_ok = "✓" if row["worst_ecc"] < ECC_THRESHOLD else "✗"
        print(
            f"  #{rank} S11={row['worst_s11']:.1f}[{s11_ok}] "
            f"S21={row['worst_s21']:.1f} "
            f"ECC={row['worst_ecc']:.4f}[{ecc_ok}] "
            f"DG={row['min_dg']:.2f} "
            f"BW={row['bandwidth']:.1f} GHz"
        )
        print(f"      {params_str}")

    # Baseline comparison
    baseline_str = ", ".join(f"{k}={v}" for k, v in BASELINE.items())
    print(f"\n  Baseline: {baseline_str}")

    # Best feasible
    feasible = df_sorted[
        (df_sorted["worst_s11"] < S11_THRESHOLD) &
        (df_sorted["worst_ecc"] < ECC_THRESHOLD)
    ]
    if len(feasible) > 0:
        best = feasible.iloc[0]
        print(f"\n  ★ Best feasible design:")
        print(f"    S21 = {best['worst_s21']:.1f} dB | S11 = {best['worst_s11']:.1f} dB")
        print(f"    ECC = {best['worst_ecc']:.4f} | DG = {best['min_dg']:.2f} dB")
        print(f"    TARC = {best['worst_tarc']:.1f} dB | CCL = {best['worst_ccl']:.3f}")
        print(f"    Bandwidth = {best['bandwidth']:.1f} GHz")
        for p in PARAM_NAMES:
            diff = best[p] - BASELINE[p]
            print(f"    {p} = {best[p]:.2f} mm  (Δ = {diff:+.2f})")
    else:
        print(f"\n  [!] No fully feasible design found.")

    df_sorted.head(10).to_csv("r3_top.csv", index=False)
    print(f"\n  Saved r3_top.csv")

    print("\n  Generating plots...")
    generate_plots(df)


if __name__ == "__main__":
    main()
