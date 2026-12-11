"""
Clean-CAD Active Learning (LHS + GP + Expected Improvement) on HFSSDesign_Clean
==============================================================================
Runs sample-efficient active learning strictly on the parametrically connected,
symmetric, substrate-bounded 'HFSSDesign_Clean' inside Project2.aedt.

Extracts the FULL complex 2x2 scattering matrix (Re/Im for S11, S12, S21, S22)
so the downstream PINN learns exact magnitude + phase for ECC, TARC, and CCL.

Outputs:
  - clean_data.csv    (1 row per geometry, 7 MIMO metrics + score)
  - clean_curves.csv  (full 550-pt complex S-matrix per geometry)
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from ansys.aedt.core import Hfss

warnings.filterwarnings("ignore", category=FutureWarning)

AEDT_PATH = r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt"
CLEAN_DESIGN = "HFSSDesign_Clean"

PARAM_NAMES = ["W2", "W3", "L4", "L6", "d", "q", "Wf", "L1", "r1"]

# Strictly substrate-bounded, non-overlapping, connected-flag bounds for HFSSDesign_Clean
# Guaranteed: L4 + L6 <= 33.4 <= 33.6 mm (Ls); d/2 + 2*r1 <= 27.7 <= 28.3 mm (Wg/2);
#             d - 2*q - 2*W2 >= 4.0 mm; X_stemL_out - (W3 - W2) >= 5.8 mm.
CLEAN_PARAM_BOUNDS = {
    "W2": (0.8, 2.2),
    "W3": (8.0, 14.0),
    "L4": (25.0, 32.1),
    "L6": (0.5, 1.3),
    "d":  (16.0, 21.0),
    "q":  (1.2, 3.8),
    "Wf": (2.2, 3.8),
    "L1": (1.5, 3.5),
    "r1": (7.2, 8.6),
}

BASELINE = {
    "W2": 1.5, "W3": 12.4, "L4": 32.6, "L6": 1.0,
    "d": 20.0, "q": 2.5, "Wf": 3.0, "L1": 2.5, "r1": 8.4,
}

INITIAL_LHS = 10
BO_ITERS = 2
BATCH_SIZE = 2
FREQ_MIN = 3.1
FREQ_MAX = 10.6

DATA_FILE = "clean_data.csv"
CURVES_FILE = "clean_curves.csv"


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
        tn = np.abs(s11_c + s12_c * np.exp(1j * theta)) ** 2 + np.abs(s21_c + s22_c * np.exp(1j * theta)) ** 2
        tarc_list.append(np.sqrt(np.maximum(tn / 2.0, 1e-10)))
    tarc_db = 20.0 * np.log10(np.maximum(np.max(tarc_list, axis=0), 1e-15))

    phi11 = 1.0 - (np.abs(s11_c) ** 2 + np.abs(s12_c) ** 2)
    phi22 = 1.0 - (np.abs(s22_c) ** 2 + np.abs(s21_c) ** 2)
    phi12 = -(np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c)
    phi21 = -(np.conj(s22_c) * s21_c + np.conj(s12_c) * s11_c)
    det_phi = np.maximum(np.real(phi11 * phi22 - phi12 * phi21), 1e-10)
    ccl = -np.log2(det_phi)

    band = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)
    below = s11_db[band] < -10.0
    bw = float(freqs[band][below][-1] - freqs[band][below][0]) if np.any(below) else 0.0

    worst_s11 = float(np.max(s11_db[band]))
    worst_s21 = float(np.max(s21_db[band]))
    worst_ecc = float(np.max(ecc[band]))
    min_dg = float(np.min(dg[band]))
    worst_tarc = float(np.max(tarc_db[band]))
    worst_ccl = float(np.max(ccl[band]))

    # Score (lower is better for GP minimization)
    s11_pen = max(0.0, worst_s11 - (-9.5))
    ecc_pen = max(0.0, worst_ecc - 0.05)
    ccl_pen = max(0.0, worst_ccl - 0.45)
    score = worst_s21 + 10.0 * s11_pen + 50.0 * ecc_pen + 5.0 * ccl_pen - 0.5 * bw

    return {
        "worst_s11": worst_s11,
        "worst_s21": worst_s21,
        "worst_ecc": worst_ecc,
        "min_dg": min_dg,
        "worst_tarc": worst_tarc,
        "worst_ccl": worst_ccl,
        "bandwidth": bw,
        "score": float(score),
        "s11_db": s11_db,
        "s21_db": s21_db,
        "ecc": ecc,
        "tarc_db": tarc_db,
        "ccl": ccl,
    }


def extract_complex_s(hfss):
    data = hfss.post.get_solution_data(
        expressions=["S(1,1)", "S(1,2)", "S(2,1)", "S(2,2)"],
        setup_sweep_name="Setup1 : Sweep",
    )
    mag, phase = data.full_matrix_mag_phase
    freqs = mag["S(1,1)"][:, -2]
    s11_c = mag["S(1,1)"][:, -1] * np.exp(1j * np.deg2rad(phase["S(1,1)"][:, -1]))
    s12_c = mag["S(1,2)"][:, -1] * np.exp(1j * np.deg2rad(phase["S(1,2)"][:, -1]))
    s21_c = mag["S(2,1)"][:, -1] * np.exp(1j * np.deg2rad(phase["S(2,1)"][:, -1]))
    s22_c = mag["S(2,2)"][:, -1] * np.exp(1j * np.deg2rad(phase["S(2,2)"][:, -1]))
    return freqs, s11_c, s12_c, s21_c, s22_c


def evaluate_hfss(hfss, sample_id, params, skip_solve=False):
    if not skip_solve:
        for k in PARAM_NAMES:
            hfss[k] = f"{params[k]:.4f}mm"
        t0 = time.time()
        hfss.analyze_setup("Setup1")
        elapsed = time.time() - t0
    else:
        elapsed = 0.0

    freqs, s11_c, s12_c, s21_c, s22_c = extract_complex_s(hfss)
    m = compute_mimo_metrics(freqs, s11_c, s12_c, s21_c, s22_c)

    row_summary = {
        "sample_id": sample_id,
        **{k: round(float(params[k]), 4) for k in PARAM_NAMES},
        "worst_s11": m["worst_s11"],
        "worst_s21": m["worst_s21"],
        "worst_ecc": m["worst_ecc"],
        "min_dg": m["min_dg"],
        "worst_tarc": m["worst_tarc"],
        "worst_ccl": m["worst_ccl"],
        "bandwidth": m["bandwidth"],
        "score": m["score"],
        "solve_time_s": elapsed,
    }

    df_curve = pd.DataFrame({
        "sample_id": sample_id,
        **{k: round(float(params[k]), 4) for k in PARAM_NAMES},
        "freq_GHz": freqs,
        "s11_real": np.real(s11_c), "s11_imag": np.imag(s11_c),
        "s12_real": np.real(s12_c), "s12_imag": np.imag(s12_c),
        "s21_real": np.real(s21_c), "s21_imag": np.imag(s21_c),
        "s22_real": np.real(s22_c), "s22_imag": np.imag(s22_c),
        "S11_dB": m["s11_db"],
        "S21_dB": m["s21_db"],
        "ECC": m["ecc"],
        "TARC_dB": m["tarc_db"],
        "CCL": m["ccl"],
    })
    return row_summary, df_curve


def append_result(row_summary, df_curve):
    if os.path.exists(DATA_FILE):
        df_d = pd.concat([pd.read_csv(DATA_FILE), pd.DataFrame([row_summary])], ignore_index=True)
    else:
        df_d = pd.DataFrame([row_summary])
    df_d.to_csv(DATA_FILE, index=False)

    if os.path.exists(CURVES_FILE):
        df_c = pd.concat([pd.read_csv(CURVES_FILE), df_curve], ignore_index=True)
    else:
        df_c = df_curve
    df_c.to_csv(CURVES_FILE, index=False)


def propose_ei_batch(df_data, batch_size=2, seed=42):
    X = df_data[PARAM_NAMES].values
    y = df_data["score"].values

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(len(PARAM_NAMES)), nu=2.5) + WhiteKernel(noise_level=1e-2)
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, random_state=seed)
    gp.fit(X_s, y)

    rng = np.random.RandomState(seed + len(df_data))
    n_cand = 15000
    cands = np.column_stack([
        rng.uniform(CLEAN_PARAM_BOUNDS[p][0], CLEAN_PARAM_BOUNDS[p][1], size=n_cand)
        for p in PARAM_NAMES
    ])
    mu, std = gp.predict(scaler.transform(cands), return_std=True)
    y_best = np.min(y)

    # Expected Improvement for minimization
    imp = y_best - mu
    z = np.where(std > 1e-9, imp / std, 0.0)
    ei = np.where(std > 1e-9, imp * norm.cdf(z) + std * norm.pdf(z), 0.0)

    # Diverse top selection (min Euclidean normalized separation)
    chosen = []
    cands_s = scaler.transform(cands)
    for idx in np.argsort(-ei):
        if not chosen:
            chosen.append(idx)
        else:
            dists = [np.linalg.norm(cands_s[idx] - cands_s[c]) for c in chosen]
            if min(dists) >= 0.8:
                chosen.append(idx)
        if len(chosen) >= batch_size:
            break
    return [{p: round(float(cands[idx, i]), 4) for i, p in enumerate(PARAM_NAMES)} for idx in chosen]


def main():
    print("=" * 68)
    print("  CLEAN-CAD ACTIVE LEARNING (LHS + GP-EI) ON HFSSDesign_Clean")
    print("=" * 68)

    done_ids = set()
    if os.path.exists(DATA_FILE):
        done_ids = set(pd.read_csv(DATA_FILE)["sample_id"].tolist())
        print(f"[*] Resuming: {len(done_ids)} samples already in {DATA_FILE}")

    hfss = Hfss(project=AEDT_PATH, design=CLEAN_DESIGN, non_graphical=False)
    print(f"[OK] Connected to {CLEAN_DESIGN}.")

    # Sample 0: Saha et al. Baseline (already solved if HFSSDesign_Clean wasn't modified)
    if 0 not in done_ids:
        print("\n[*] Sample #0: Extracting/Solving Baseline on HFSSDesign_Clean...")
        try:
            expr_l4 = str(hfss.variable_manager["L4"].expression)
            already_base = expr_l4.startswith("32.6")
            row, curve = evaluate_hfss(hfss, 0, BASELINE, skip_solve=already_base)
        except Exception:
            row, curve = evaluate_hfss(hfss, 0, BASELINE, skip_solve=False)
        append_result(row, curve)
        done_ids.add(0)
        print(f"    -> #0 Baseline: S11={row['worst_s11']:.2f} dB, S21={row['worst_s21']:.2f} dB, CCL={row['worst_ccl']:.3f}")

    # Samples 1..INITIAL_LHS: Latin Hypercube Sampling
    lhs = LatinHypercube(d=len(PARAM_NAMES), seed=2026)
    unit_pts = lhs.random(n=INITIAL_LHS)
    lhs_params = []
    for row_u in unit_pts:
        d_p = {}
        for i, p in enumerate(PARAM_NAMES):
            lo, hi = CLEAN_PARAM_BOUNDS[p]
            d_p[p] = round(float(lo + row_u[i] * (hi - lo)), 4)
        lhs_params.append(d_p)

    for idx, p_dict in enumerate(lhs_params, start=1):
        if idx in done_ids:
            continue
        print(f"\n[*] LHS Sample #{idx}/{INITIAL_LHS}: {p_dict}")
        row, curve = evaluate_hfss(hfss, idx, p_dict)
        append_result(row, curve)
        done_ids.add(idx)
        print(f"    -> #{idx}: S11={row['worst_s11']:.2f} dB, S21={row['worst_s21']:.2f} dB, CCL={row['worst_ccl']:.3f} ({row['solve_time_s']:.1f}s)")

    # Active GP-EI Iterations
    next_id = INITIAL_LHS + 1
    for it in range(1, BO_ITERS + 1):
        df_cur = pd.read_csv(DATA_FILE)
        batch = propose_ei_batch(df_cur, batch_size=BATCH_SIZE, seed=100 + it)
        for p_dict in batch:
            if next_id in done_ids:
                next_id += 1
                continue
            print(f"\n[*] GP-EI Iter {it} Sample #{next_id}: {p_dict}")
            row, curve = evaluate_hfss(hfss, next_id, p_dict)
            append_result(row, curve)
            done_ids.add(next_id)
            print(f"    -> #{next_id}: S11={row['worst_s11']:.2f} dB, S21={row['worst_s21']:.2f} dB, CCL={row['worst_ccl']:.3f} ({row['solve_time_s']:.1f}s)")
            next_id += 1

    hfss.save_project()
    hfss.release_desktop(close_desktop=False, close_projects=False)
    print("\n[+] Clean-CAD Active Learning Complete!")


if __name__ == "__main__":
    main()
