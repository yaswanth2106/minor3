"""
HFSS Ground-Truth Validation & Corner Verification Script
=========================================================
Connects to the active Ansys HFSS Project2.aedt (HFSSDesign2), injects the
Robust-RL Champion geometry and +/- 2-sigma worst-case manufacturing corners
identified from the Sensitivity Tornado (L1, L6, Wf, W2), executes full-wave
3D FEM solves, extracts the complete 2x2 complex S-matrix, and verifies MIMO
metrics against Nominal RL.

Usage:
    python Code/verify_robust_hfss.py --mode nominal
    python Code/verify_robust_hfss.py --mode corners
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tolerance_engine import TOLERANCE_SIGMAS_MM, DEFAULT_QC_CRITERIA
from train_pinn import HFSS_OPTIMAL_PARAMS, BASELINE_DEFAULTS, PARAM_NAMES

AEDT_PATH = r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt"
DESIGN_NAME = "HFSSDesign2"
FREQ_MIN = 3.1
FREQ_MAX = 10.6


def load_robust_params():
    for candidate in ["robust_champion_design.json", "../robust_champion_design.json"]:
        if os.path.exists(candidate):
            with open(candidate, "r") as f:
                return json.load(f)["params"]
    return {
        "W2": 1.9233, "W3": 9.9328, "L4": 33.2904, "L6": 1.1653,
        "d": 21.7481, "q": 2.8871, "Wf": 2.9940, "L1": 2.9974, "r1": 8.1184,
    }


def apply_corner(base_params, shifts_sigma):
    """Return a parameter dict shifted by shifts_sigma[p] * sigma_mm[p]."""
    out = dict(base_params)
    for p, mult in shifts_sigma.items():
        out[p] = float(out[p] + mult * TOLERANCE_SIGMAS_MM[p])
    return out


def compute_mimo_metrics(freqs, s11_c, s12_c, s21_c, s22_c):
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_c), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_c), 1e-15))

    num = np.abs(np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c) ** 2
    den1 = np.maximum(1.0 - np.abs(s11_c) ** 2 - np.abs(s21_c) ** 2, 1e-10)
    den2 = np.maximum(1.0 - np.abs(s22_c) ** 2 - np.abs(s12_c) ** 2, 1e-10)
    ecc = np.clip(num / (den1 * den2), 0.0, 1.0)
    dg = 10.0 * np.sqrt(np.maximum(1.0 - ecc ** 2, 0.0))

    tarc_list = []
    for theta in [0.0, np.pi / 4.0, np.pi / 2.0]:
        tarc_num = np.abs(s11_c + s12_c * np.exp(1j * theta)) ** 2 + np.abs(s21_c + s22_c * np.exp(1j * theta)) ** 2
        tarc_list.append(np.sqrt(np.maximum(tarc_num / 2.0, 1e-10)))
    tarc_db = 20.0 * np.log10(np.maximum(np.max(tarc_list, axis=0), 1e-15))

    phi11 = 1.0 - (np.abs(s11_c) ** 2 + np.abs(s12_c) ** 2)
    phi22 = 1.0 - (np.abs(s22_c) ** 2 + np.abs(s21_c) ** 2)
    phi12 = -(np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c)
    phi21 = -(np.conj(s22_c) * s21_c + np.conj(s12_c) * s11_c)
    det_phi = np.maximum(np.real(phi11 * phi22 - phi12 * phi21), 1e-10)
    ccl = -np.log2(det_phi)

    band_mask = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)
    below_9 = s11_db[band_mask] < -9.0
    bw_9 = float(freqs[band_mask][below_9][-1] - freqs[band_mask][below_9][0]) if np.any(below_9) else 0.0
    below_10 = s11_db[band_mask] < -10.0
    bw_10 = float(freqs[band_mask][below_10][-1] - freqs[band_mask][below_10][0]) if np.any(below_10) else 0.0

    return {
        "worst_s11": float(np.max(s11_db[band_mask])),
        "worst_s21": float(np.max(s21_db[band_mask])),
        "worst_ecc": float(np.max(ecc[band_mask])),
        "min_dg": float(np.min(dg[band_mask])),
        "worst_tarc": float(np.max(tarc_db[band_mask])),
        "worst_ccl": float(np.max(ccl[band_mask])),
        "bw_9db": bw_9,
        "bw_10db": bw_10,
        "s11_db": s11_db,
        "s21_db": s21_db,
        "ecc": ecc,
        "tarc_db": tarc_db,
        "ccl": ccl,
        "freqs": freqs,
    }


def solve_single_case(hfss, case_name, params):
    """Apply 9 parameters to HFSS, run Setup1, and extract complex 2x2 S-matrix."""
    print(f"\n[*] Running HFSS Solve: {case_name}")
    for k in PARAM_NAMES:
        val = params[k]
        hfss[k] = f"{val:.4f}mm"
        print(f"    {k:>3s} = {val:7.4f} mm")

    t0 = time.time()
    try:
        hfss.analyze_setup("Setup1")
    except Exception:
        hfss.analyze()
    elapsed = time.time() - t0
    print(f"[+] Solved '{case_name}' in {elapsed:.1f} s")

    data = hfss.post.get_solution_data(
        expressions=["S(1,1)", "S(1,2)", "S(2,1)", "S(2,2)"],
        setup_sweep_name="Setup1 : Sweep",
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

    metrics = compute_mimo_metrics(freqs, s11_c, s12_c, s21_c, s22_c)
    metrics["solve_time_s"] = elapsed
    return metrics


def run_nominal_verification():
    from ansys.aedt.core import Hfss

    robust_params = load_robust_params()
    print("=" * 68)
    print("  STEP 2A: ROBUST-RL CHAMPION NOMINAL HFSS VERIFICATION")
    print("=" * 68)
    print(f"Connecting to '{AEDT_PATH}' ({DESIGN_NAME})...")
    hfss = Hfss(project=AEDT_PATH, design=DESIGN_NAME, non_graphical=False)
    print("[OK] Attached to active HFSS session.")

    metrics = solve_single_case(hfss, "Robust-RL Champion (Nominal)", robust_params)

    print("\n" + "=" * 68)
    print("  HFSS GROUND-TRUTH METRICS (ROBUST-RL CHAMPION, 3.1-10.6 GHz)")
    print("=" * 68)
    print(f"  Worst S11  : {metrics['worst_s11']:.2f} dB   (QC <= {DEFAULT_QC_CRITERIA['worst_s11_max']:.1f} dB)")
    print(f"  Worst S21  : {metrics['worst_s21']:.2f} dB   (QC <= {DEFAULT_QC_CRITERIA['worst_s21_max']:.1f} dB)")
    print(f"  Worst ECC  : {metrics['worst_ecc']:.4f}     (QC <= {DEFAULT_QC_CRITERIA['worst_ecc_max']:.2f})")
    print(f"  Min DG     : {metrics['min_dg']:.4f} dB")
    print(f"  Worst TARC : {metrics['worst_tarc']:.2f} dB   (QC <= {DEFAULT_QC_CRITERIA['worst_tarc_max']:.1f} dB)")
    print(f"  Worst CCL  : {metrics['worst_ccl']:.3f} bps/Hz (QC <= {DEFAULT_QC_CRITERIA['worst_ccl_max']:.2f})")
    print(f"  BW (-9 dB) : {metrics['bw_9db']:.2f} GHz  |  BW (-10 dB): {metrics['bw_10db']:.2f} GHz")
    print("=" * 68)

    df_out = pd.DataFrame({
        "freq_GHz": metrics["freqs"],
        "S11_dB": metrics["s11_db"],
        "S21_dB": metrics["s21_db"],
        "ECC": metrics["ecc"],
        "TARC_dB": metrics["tarc_db"],
        "CCL": metrics["ccl"],
    })
    df_out.to_csv("hfss_robust_champion_curves.csv", index=False)
    print("[+] Saved -> 'hfss_robust_champion_curves.csv'")

    f = metrics["freqs"]
    mask = (f >= FREQ_MIN) & (f <= FREQ_MAX)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(f[mask], metrics["s11_db"][mask], "g-", lw=2.2, label="HFSS Robust-RL S11")
    axes[0, 0].axhline(DEFAULT_QC_CRITERIA["worst_s11_max"], color="r", ls="--", label="QC (-9.0 dB)")
    axes[0, 0].set_title("Return Loss S11 (dB)", fontweight="bold")
    axes[0, 0].set_ylabel("dB"); axes[0, 0].grid(True, alpha=0.3); axes[0, 0].legend()

    axes[0, 1].plot(f[mask], metrics["s21_db"][mask], "b-", lw=2.2, label="HFSS Robust-RL S21")
    axes[0, 1].axhline(DEFAULT_QC_CRITERIA["worst_s21_max"], color="r", ls="--", label="QC (-19.0 dB)")
    axes[0, 1].set_title("Mutual Isolation S21 (dB)", fontweight="bold")
    axes[0, 1].set_ylabel("dB"); axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend()

    axes[1, 0].plot(f[mask], metrics["ecc"][mask], "m-", lw=2.2, label="HFSS Robust-RL ECC")
    axes[1, 0].axhline(DEFAULT_QC_CRITERIA["worst_ecc_max"], color="r", ls="--", label="QC (0.05)")
    axes[1, 0].set_title("Envelope Correlation Coefficient (ECC)", fontweight="bold")
    axes[1, 0].set_xlabel("Frequency (GHz)"); axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend()

    axes[1, 1].plot(f[mask], metrics["tarc_db"][mask], "c-", lw=2.2, label="HFSS Robust-RL TARC")
    axes[1, 1].axhline(DEFAULT_QC_CRITERIA["worst_tarc_max"], color="r", ls="--", label="QC (-6.0 dB)")
    axes[1, 1].set_title("Total Active Reflection Coeff. (TARC)", fontweight="bold")
    axes[1, 1].set_xlabel("Frequency (GHz)"); axes[1, 1].set_ylabel("dB"); axes[1, 1].grid(True, alpha=0.3); axes[1, 1].legend()

    fig.suptitle("HFSS Full-Wave Verification: Robust-RL Champion", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("hfss_robust_champion_plot.png", dpi=240)
    plt.close()
    print("[+] Saved -> 'hfss_robust_champion_plot.png'")

    hfss.release_desktop(close_desktop=False, close_projects=False)


def run_corner_verification():
    from ansys.aedt.core import Hfss

    robust_params = load_robust_params()
    nominal_rl_params = dict(HFSS_OPTIMAL_PARAMS)

    # Worst-case +/-2sigma corners over updated Tornado top parameters (W2, L1, r1, L6) for R2
    cases = [
        ("NominalRL_Corner_Worst1", "Nominal RL", apply_corner(nominal_rl_params, {"L1": -2, "L6": 2, "Wf": 2, "W2": 2})),
        ("NominalRL_Corner_Worst2", "Nominal RL", apply_corner(nominal_rl_params, {"L1": -2, "L6": -2, "Wf": 2, "W2": 2})),
        ("RobustRL_R2_Corner_Worst1", "Robust-RL", apply_corner(robust_params, {"W2": -2, "L1": -2, "r1": 2, "L6": -2})),
        ("RobustRL_R2_Corner_Worst2", "Robust-RL", apply_corner(robust_params, {"W2": -2, "L1": -2, "r1": 2, "L6": 2})),
    ]

    print("=" * 68)
    print("  STEP 2B: HFSS +/-2-SIGMA WORST-CASE CORNER VERIFICATION (ROUND-2)")
    print("=" * 68)

    curves_csv = "hfss_corner_verification_curves.csv"
    summary_csv = "hfss_corner_verification_summary.csv"

    # Keep NominalRL solves and any already-run R2 corner solves, drop stale R1 RobustRL corners
    valid_names = {c[0] for c in cases}
    done_names = set()
    all_curves = []
    summary_rows = []
    if os.path.exists(curves_csv) and os.path.exists(summary_csv):
        prev_c = pd.read_csv(curves_csv)
        prev_s = pd.read_csv(summary_csv)
        prev_c = prev_c[prev_c["case_name"].isin(valid_names)]
        prev_s = prev_s[prev_s["case_name"].isin(valid_names)]
        done_names = set(prev_s["case_name"].tolist())
        if len(prev_c) > 0:
            all_curves.append(prev_c)
        summary_rows = prev_s.to_dict("records")
        print(f"[*] Resuming with valid cached corners: {sorted(done_names)}")

    hfss = Hfss(project=AEDT_PATH, design=DESIGN_NAME, non_graphical=False)
    print("[OK] Attached to active HFSS session.")
    # Ensure temporary RadSweep is removed before running corners
    for sw in list(hfss.setups[0].sweeps):
        if sw.name == "RadSweep":
            sw.delete()
            print("[*] Removed temporary RadSweep before corner solves.")

    for case_name, family, params in cases:
        if case_name in done_names:
            continue
        m = solve_single_case(hfss, case_name, params)
        qc_pass = (
            m["worst_s11"] <= DEFAULT_QC_CRITERIA["worst_s11_max"]
            and m["worst_s21"] <= DEFAULT_QC_CRITERIA["worst_s21_max"]
            and m["worst_ecc"] <= DEFAULT_QC_CRITERIA["worst_ecc_max"]
            and m["worst_tarc"] <= DEFAULT_QC_CRITERIA["worst_tarc_max"]
            and m["worst_ccl"] <= DEFAULT_QC_CRITERIA["worst_ccl_max"]
        )
        summary_rows.append({
            "case_name": case_name,
            "family": family,
            "worst_s11_db": m["worst_s11"],
            "worst_s21_db": m["worst_s21"],
            "worst_ecc": m["worst_ecc"],
            "min_dg": m["min_dg"],
            "worst_tarc_db": m["worst_tarc"],
            "worst_ccl": m["worst_ccl"],
            "bw_9db": m["bw_9db"],
            "qc_pass": qc_pass,
            "solve_time_s": m["solve_time_s"],
            **{k: params[k] for k in PARAM_NAMES},
        })
        df_c = pd.DataFrame({
            "case_name": case_name,
            "family": family,
            "freq_GHz": m["freqs"],
            "S11_dB": m["s11_db"],
            "S21_dB": m["s21_db"],
            "ECC": m["ecc"],
            "TARC_dB": m["tarc_db"],
            "CCL": m["ccl"],
        })
        all_curves.append(df_c)
        pd.concat(all_curves, ignore_index=True).to_csv(curves_csv, index=False)
        pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
        print(f"    -> Saved progress ({case_name}: S11={m['worst_s11']:.2f} dB, S21={m['worst_s21']:.2f} dB, QC_PASS={qc_pass})")

    hfss.release_desktop(close_desktop=False, close_projects=False)
    plot_corner_comparison(curves_csv, summary_csv)


def plot_corner_comparison(curves_csv="hfss_corner_verification_curves.csv", summary_csv="hfss_corner_verification_summary.csv"):
    df_c = pd.read_csv(curves_csv)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Also overlay Nominal HFSS curves if available
    overlays = [
        ("hfss_optimal_confirmed_curves.csv", "Nominal RL (HFSS Nominal)", "#f0ad4e", "-"),
        ("hfss_robust_champion_curves.csv", "Robust-RL (HFSS Nominal)", "#2ca02c", "-"),
    ]
    for path, label, col, ls in overlays:
        if os.path.exists(path):
            d = pd.read_csv(path)
            m = (d["freq_GHz"] >= FREQ_MIN) & (d["freq_GHz"] <= FREQ_MAX)
            axes[0].plot(d.loc[m, "freq_GHz"], d.loc[m, "S11_dB"], color=col, ls=ls, lw=2.4, label=label)
            axes[1].plot(d.loc[m, "freq_GHz"], d.loc[m, "S21_dB"], color=col, ls=ls, lw=2.4, label=label)

    style_map = {
        "NominalRL_Corner_Worst1": ("Nominal RL (±2σ Corner 1)", "#d9534f", "--"),
        "NominalRL_Corner_Worst2": ("Nominal RL (±2σ Corner 2)", "#a94442", ":"),
        "RobustRL_R2_Corner_Worst1": ("Robust-RL R2 (±2σ Corner 1)", "#1b7837", "--"),
        "RobustRL_R2_Corner_Worst2": ("Robust-RL R2 (±2σ Corner 2)", "#00441b", "-."),
    }
    for cname, grp in df_c.groupby("case_name"):
        lbl, col, ls = style_map.get(cname, (cname, "gray", "--"))
        m = (grp["freq_GHz"] >= FREQ_MIN) & (grp["freq_GHz"] <= FREQ_MAX)
        axes[0].plot(grp.loc[m, "freq_GHz"], grp.loc[m, "S11_dB"], color=col, ls=ls, lw=2.0, label=lbl)
        axes[1].plot(grp.loc[m, "freq_GHz"], grp.loc[m, "S21_dB"], color=col, ls=ls, lw=2.0, label=lbl)

    axes[0].axhline(DEFAULT_QC_CRITERIA["worst_s11_max"], color="black", ls=":", lw=1.8, label="QC S11 (-9.0 dB)")
    axes[0].set_title("(a) Full-Wave HFSS Return Loss S11 (±2σ Corners)", fontweight="bold")
    axes[0].set_xlabel("Frequency (GHz)"); axes[0].set_ylabel("S11 (dB)")
    axes[0].set_xlim(FREQ_MIN, FREQ_MAX); axes[0].set_ylim(-35, 0); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)

    axes[1].axhline(DEFAULT_QC_CRITERIA["worst_s21_max"], color="black", ls=":", lw=1.8, label="QC S21 (-19.0 dB)")
    axes[1].set_title("(b) Full-Wave HFSS Isolation S21 (±2σ Corners)", fontweight="bold")
    axes[1].set_xlabel("Frequency (GHz)"); axes[1].set_ylabel("S21 (dB)")
    axes[1].set_xlim(FREQ_MIN, FREQ_MAX); axes[1].set_ylim(-45, -10); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)

    fig.suptitle("Ansys HFSS Ground-Truth Verification Under ±2σ Manufacturing Etching Corners", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("hfss_corner_verification_plot.png", dpi=250)
    plt.close()
    print("[+] Saved -> 'hfss_corner_verification_plot.png'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["nominal", "corners"], default="nominal")
    args = parser.parse_args()
    if args.mode == "nominal":
        run_nominal_verification()
    else:
        run_corner_verification()
