"""
Final HFSS Ground-Truth Validation Script
=========================================
Applies the 9 AI-discovered optimal parameters to HFSS, runs full-wave 3D FEM solve,
extracts the exact complex S-matrix, and verifies the 7 MIMO performance metrics.

Usage:
    python Code/verify_optimal_in_hfss.py
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ansys.aedt.core import Hfss

# ============================================================
# OPTIMAL DESIGN PARAMETERS (Discovered by RL + PINN Pipeline)
# ============================================================
OPTIMAL_PARAMS = {
    "W2": 1.45,   # mm -- Stub base width
    "W3": 10.22,  # mm -- Stub flag width
    "L4": 34.87,  # mm -- Stub height
    "L6": 0.99,   # mm -- Stub flag extension
    "d":  20.00,  # mm -- Element spacing
    "q":  1.66,   # mm -- Patch-to-stub gap
    "Wf": 2.84,   # mm -- Feed line width
    "L1": 2.01,   # mm -- Feed notch height
    "r1": 8.09,   # mm -- Patch radius
}

BASELINE_PARAMS = {
    "W2": 1.5, "W3": 12.4, "L4": 32.6, "L6": 1.0,
    "d": 20.0, "q": 2.5, "Wf": 3.0, "L1": 2.5, "r1": 8.4,
}

AEDT_PATH = r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt"
FREQ_MIN = 3.1
FREQ_MAX = 10.6


# ============================================================
# MIMO METRICS COMPUTATION
# ============================================================
def compute_mimo_metrics(freqs, s11_c, s12_c, s21_c, s22_c):
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_c), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_c), 1e-15))
    
    # ECC
    num = np.abs(np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c) ** 2
    den1 = np.maximum(1.0 - np.abs(s11_c)**2 - np.abs(s21_c)**2, 1e-10)
    den2 = np.maximum(1.0 - np.abs(s22_c)**2 - np.abs(s12_c)**2, 1e-10)
    ecc = np.clip(num / (den1 * den2), 0.0, 1.0)
    
    # DG
    dg = 10.0 * np.sqrt(np.maximum(1.0 - ecc**2, 0.0))
    
    # TARC (worst case across 0, 45, 90 deg excitation)
    tarc_list = []
    for theta in [0, np.pi/4, np.pi/2]:
        tarc_num = np.abs(s11_c + s12_c * np.exp(1j * theta))**2 + np.abs(s21_c + s22_c * np.exp(1j * theta))**2
        tarc_list.append(np.sqrt(np.maximum(tarc_num / 2.0, 1e-10)))
    tarc_db = 20.0 * np.log10(np.maximum(np.max(tarc_list, axis=0), 1e-15))
    
    # CCL
    phi11 = 1.0 - (np.abs(s11_c)**2 + np.abs(s12_c)**2)
    phi22 = 1.0 - (np.abs(s22_c)**2 + np.abs(s21_c)**2)
    phi12 = -(np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c)
    phi21 = -(np.conj(s22_c) * s21_c + np.conj(s12_c) * s11_c)
    det_phi = np.maximum(phi11 * phi22 - phi12 * phi21, 1e-10)
    ccl = -np.log2(np.real(det_phi))
    
    # UWB In-band mask
    band_mask = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)
    below = s11_db[band_mask] < -10.0
    if np.any(below):
        f_sub = freqs[band_mask][below]
        bw = float(f_sub[-1] - f_sub[0])
    else:
        bw = 0.0

    return {
        "worst_s11": float(np.max(s11_db[band_mask])),
        "worst_s21": float(np.max(s21_db[band_mask])),
        "worst_ecc": float(np.max(ecc[band_mask])),
        "min_dg": float(np.min(dg[band_mask])),
        "worst_tarc": float(np.max(tarc_db[band_mask])),
        "worst_ccl": float(np.max(ccl[band_mask])),
        "bandwidth": bw,
        "s11_db": s11_db,
        "s21_db": s21_db,
        "ecc": ecc,
        "tarc_db": tarc_db,
        "ccl": ccl,
        "freqs": freqs
    }


# ============================================================
# MAIN VALIDATION EXECUTION
# ============================================================
def run_confirmation():
    print("=" * 65)
    print("  FINAL HFSS CONFIRMATION: AI-OPTIMIZED UWB MIMO ANTENNA")
    print("=" * 65)
    
    print("\n[*] Applying Optimal Parameters to HFSS Design:")
    for k, v in OPTIMAL_PARAMS.items():
        delta = v - BASELINE_PARAMS[k]
        print(f"    {k:>3s} = {v:>6.2f} mm  (baseline: {BASELINE_PARAMS[k]:>5.2f}, delta: {delta:+5.2f} mm)")

    print(f"\n[*] Connecting to HFSS project: '{AEDT_PATH}'...")
    hfss = Hfss(project=AEDT_PATH, design="HFSSDesign2", non_graphical=False)
    print("[OK] Connected to HFSS interface.")

    # Apply variables to HFSS 3D model
    for name, val in OPTIMAL_PARAMS.items():
        hfss[name] = f"{val}mm"
    print("[OK] Updated all 9 geometric parameters in 3D Modeler.")

    # Run 3D FEM solve on Setup1
    print("\n[*] Launching full-wave 3D FEM simulation (Setup1)...")
    t0 = time.time()
    try:
        hfss.analyze_setup("Setup1")
    except Exception:
        hfss.analyze()
    elapsed = time.time() - t0
    print(f"[OK] Simulation completed in {elapsed:.1f} seconds ({elapsed/60:.1f} minutes).")

    # Extract Full Complex S-Matrix
    print("[*] Extracting full 2x2 complex scattering matrix...")
    data = hfss.post.get_solution_data(
        expressions=["S(1,1)", "S(1,2)", "S(2,1)", "S(2,2)"],
        setup_sweep_name="Setup1 : Sweep"
    )
    mag, phase = data.full_matrix_mag_phase

    s11_mag = mag["S(1,1)"][:, -1]
    s12_mag = mag["S(1,2)"][:, -1]
    s21_mag = mag["S(2,1)"][:, -1]
    s22_mag = mag["S(2,2)"][:, -1]

    s11_ph = np.deg2rad(phase["S(1,1)"][:, -1])
    s12_ph = np.deg2rad(phase["S(1,2)"][:, -1])
    s21_ph = np.deg2rad(phase["S(2,1)"][:, -1])
    s22_ph = np.deg2rad(phase["S(2,2)"][:, -1])

    freqs = mag["S(1,1)"][:, -2]

    s11_c = s11_mag * np.exp(1j * s11_ph)
    s12_c = s12_mag * np.exp(1j * s12_ph)
    s21_c = s21_mag * np.exp(1j * s21_ph)
    s22_c = s22_mag * np.exp(1j * s22_ph)

    # Compute Ground Truth Metrics
    metrics = compute_mimo_metrics(freqs, s11_c, s12_c, s21_c, s22_c)

    # Display Confirmation Results
    print("\n" + "=" * 65)
    print("  CONFIRMED HFSS GROUND TRUTH MIMO PERFORMANCE")
    print("=" * 65)
    print(f"  Return Loss (worst S11)        : {metrics['worst_s11']:.2f} dB  (Target < -10 dB)")
    print(f"  Mutual Isolation (worst S21)   : {metrics['worst_s21']:.2f} dB  (Target < -20 dB)")
    print(f"  Envelope Correlation (max ECC) : {metrics['worst_ecc']:.4f}     (Target < 0.10)")
    print(f"  Diversity Gain (min DG)        : {metrics['min_dg']:.2f} dB    (Target ~ 10.0 dB)")
    print(f"  Worst TARC                     : {metrics['worst_tarc']:.2f} dB  (Target < -10 dB)")
    print(f"  Channel Capacity Loss (CCL)    : {metrics['worst_ccl']:.3f} bps/Hz (Target < 0.40)")
    print(f"  -10 dB Impedance Bandwidth     : {metrics['bandwidth']:.2f} GHz")
    print("=" * 65)

    # Save validation curves
    curve_df = pd.DataFrame({
        "freq_GHz": metrics["freqs"],
        "S11_dB": metrics["s11_db"],
        "S21_dB": metrics["s21_db"],
        "ECC": metrics["ecc"],
        "TARC_dB": metrics["tarc_db"],
        "CCL": metrics["ccl"]
    })
    curve_df.to_csv("hfss_optimal_confirmed_curves.csv", index=False)
    print("\n[OK] Saved exact validation curves to 'hfss_optimal_confirmed_curves.csv'")

    # Generate Comparison Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    f = metrics["freqs"]
    mask = (f >= FREQ_MIN) & (f <= FREQ_MAX)
    
    # 1. S11
    axes[0, 0].plot(f[mask], metrics["s11_db"][mask], "b-", linewidth=2.5, label="HFSS Confirmed Optimal")
    axes[0, 0].axhline(-10.0, color="r", linestyle="--", label="-10 dB Threshold")
    axes[0, 0].set_title("Return Loss $S_{11}$ (dB)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Frequency (GHz)")
    axes[0, 0].set_ylabel("Magnitude (dB)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # 2. S21
    axes[0, 1].plot(f[mask], metrics["s21_db"][mask], "g-", linewidth=2.5, label="HFSS Confirmed Optimal")
    axes[0, 1].axhline(-20.0, color="r", linestyle="--", label="-20 dB Threshold")
    axes[0, 1].set_title("Mutual Isolation $S_{21}$ (dB)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Frequency (GHz)")
    axes[0, 1].set_ylabel("Magnitude (dB)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 3. ECC
    axes[1, 0].plot(f[mask], metrics["ecc"][mask], "m-", linewidth=2.5, label="HFSS Confirmed Optimal")
    axes[1, 0].axhline(0.1, color="r", linestyle="--", label="ECC Standard (0.1)")
    axes[1, 0].set_title("Envelope Correlation Coefficient (ECC)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Frequency (GHz)")
    axes[1, 0].set_ylabel("ECC")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # 4. TARC
    axes[1, 1].plot(f[mask], metrics["tarc_db"][mask], "c-", linewidth=2.5, label="HFSS Confirmed Optimal")
    axes[1, 1].axhline(-10.0, color="r", linestyle="--", label="-10 dB Threshold")
    axes[1, 1].set_title("Total Active Reflection Coeff. (TARC)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Frequency (GHz)")
    axes[1, 1].set_ylabel("TARC (dB)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("hfss_confirmation_plot.png", dpi=300)
    plt.close()
    print("[OK] Saved high-resolution confirmation plot to 'hfss_confirmation_plot.png'")

    print("\n[*] You can now inspect the updated 3D antenna geometry directly inside the HFSS window.")
    hfss.release_desktop(close_desktop=False, close_projects=False)


if __name__ == "__main__":
    run_confirmation()
