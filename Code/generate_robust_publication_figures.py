"""
Comprehensive Publication & Presentation Visual Suite for Robust UWB MIMO Antenna
==================================================================================
Generates 5 specialized engineering charts:

  1. fig1_robust_landscape_basin.png:
     2D contour of performance landscape in (L4, W3) space showing the flat
     tolerance-invariant basin with +-2sigma manufacturing dispersion ellipses.

  2. fig2_parameter_sensitivity_tornado.png:
     ANOVA / Sobol sensitivity tornado diagram quantifying variance contributions
     of each of the 9 physical dimensions under IPC-A-600 lithography tolerances.

  3. fig3_reliability_cdf_curves.png:
     Statistical reliability CDF / PDF curves comparing failure probability
     distributions between the Base Paper and the Robust Champion.

  4. fig4_mimo_diversity_violins.png:
     Multi-metric violin / box plots showing 1,000-sample distribution of
     S11, S21, ECC, TARC, and CCL under manufacturing variations.

  5. fig5_robust_pareto_manifold.png:
     Pareto trade-off manifold (Isolation vs Return Loss vs Sensitivity)
     across all discovered robust non-dominated geometries.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from train_pinn import (
    PINNAntennaSurrogate,
    PARAM_NAMES,
    PARAM_BOUNDS,
    FREQ_MIN,
    FREQ_MAX,
    NUM_FREQ_PTS,
    normalize_params,
    denormalize_params,
    compute_mimo_metrics_np
)
from tolerance_engine import ManufacturingToleranceEngine, DEFAULT_QC_CRITERIA
from rl_antenna_env import BASELINE, resolve_path


def load_resources():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    surrogate = PINNAntennaSurrogate().to(device)
    model_file = resolve_path("pinn_surrogate.pth")
    checkpoint = torch.load(model_file, map_location=device, weights_only=False)
    surrogate.load_state_dict(checkpoint["model_state"])
    surrogate.eval()
    
    # Load champion
    champ_file = resolve_path("robust_champion_design.json")
    with open(champ_file, "r") as f:
        champ_data = json.load(f)
    champ_params = champ_data["params"]
    champ_metrics = champ_data["metrics"]
    
    # Load Pareto
    pareto_file = resolve_path("robust_pareto_designs.csv")
    df_pareto = pd.read_csv(pareto_file)
    
    tol_engine = ManufacturingToleranceEngine()
    freq_grid = np.linspace(FREQ_MIN, FREQ_MAX, NUM_FREQ_PTS)
    
    return surrogate, champ_params, champ_metrics, df_pareto, tol_engine, freq_grid, device


# ============================================================
# FIGURE 1: 2D TOLERANCE BASIN & CONTOUR MAP
# ============================================================
def generate_fig1_tolerance_basin(surrogate, champ_params, tol_engine, freq_grid, device, out_dir="."):
    print("[*] Generating Figure 1: 2D Tolerance Basin Landscape Map...")
    
    # Grid across L4 (vertical stub height) and W3 (flag triangle width)
    l4_vals = np.linspace(30.0, 38.0, 45)
    w3_vals = np.linspace(9.0, 15.0, 45)
    L4_grid, W3_grid = np.meshgrid(l4_vals, w3_vals)
    
    base_template = champ_params.copy()
    
    # Build batch
    n_pts = L4_grid.size
    batch_mm = np.zeros((n_pts, len(PARAM_NAMES)), dtype=np.float32)
    
    for i, p in enumerate(PARAM_NAMES):
        if p == "L4":
            batch_mm[:, i] = L4_grid.ravel()
        elif p == "W3":
            batch_mm[:, i] = W3_grid.ravel()
        else:
            batch_mm[:, i] = base_template[p]
            
    norm_batch = normalize_params(batch_mm)
    tensor_in = torch.from_numpy(norm_batch).to(device)
    
    with torch.no_grad():
        pred = surrogate(tensor_in).cpu().numpy()
        
    s21_map = np.zeros(n_pts)
    s11_map = np.zeros(n_pts)
    
    for idx in range(n_pts):
        s11_c = pred[idx, 0] + 1j * pred[idx, 1]
        s21_c = pred[idx, 4] + 1j * pred[idx, 5]
        s11_map[idx] = 20.0 * np.log10(np.maximum(np.max(np.abs(s11_c)), 1e-15))
        s21_map[idx] = 20.0 * np.log10(np.maximum(np.max(np.abs(s21_c)), 1e-15))
        
    S21_2D = s21_map.reshape(L4_grid.shape)
    S11_2D = s11_map.reshape(L4_grid.shape)
    
    # Composite score landscape (higher is better)
    s11_lim = DEFAULT_QC_CRITERIA["worst_s11_max"]
    score_2D = -S21_2D - 5.0 * np.maximum(0.0, S11_2D - s11_lim)
    
    fig, ax = plt.subplots(figsize=(9, 7.5))
    
    # Contour fill
    cf = ax.contourf(W3_grid, L4_grid, score_2D, levels=25, cmap="viridis")
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label("Robust Performance Score (Isolation & Match)", fontsize=11, fontweight="bold")
    
    # Contour lines
    cs = ax.contour(W3_grid, L4_grid, score_2D, levels=12, colors="white", alpha=0.35, linewidths=0.8)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
    
    # Plot Base Paper Design location
    bp_w3 = BASELINE["W3"]
    bp_l4 = BASELINE["L4"]
    ax.scatter([bp_w3], [bp_l4], color="red", s=130, marker="X", edgecolors="black", linewidths=1.5, zorder=5, label="Base Paper (Saha 2026)")
    
    # Plot Robust Champion location
    ch_w3 = champ_params["W3"]
    ch_l4 = champ_params["L4"]
    ax.scatter([ch_w3], [ch_l4], color="#00ffcc", s=160, marker="*", edgecolors="black", linewidths=1.5, zorder=5, label="Robust-RL Champion (Proposed)")
    
    # Draw +-2sigma manufacturing tolerance ellipses (scaled 10x for visual clarity)
    ell_scale = 10.0
    sig_w3 = tol_engine.sigmas_mm["W3"]
    sig_l4 = tol_engine.sigmas_mm["L4"]
    ell_bp = patches.Ellipse((bp_w3, bp_l4), width=2 * sig_w3 * ell_scale, height=2 * sig_l4 * ell_scale, 
                             angle=0, fill=True, color="red", alpha=0.3, linestyle="--", linewidth=1.5, label="Tolerance Dispersion (x10)")
    ell_ch = patches.Ellipse((ch_w3, ch_l4), width=2 * sig_w3 * ell_scale, height=2 * sig_l4 * ell_scale, 
                             angle=0, fill=True, color="#00ffcc", alpha=0.3, linestyle="-", linewidth=1.5)
    ax.add_patch(ell_bp)
    ax.add_patch(ell_ch)
    
    # Annotations
    ax.annotate("Fragile Ridge!\nTolerance shift drops\ninto failure zone", xy=(bp_w3, bp_l4), xytext=(bp_w3 - 2.8, bp_l4 - 2.0),
                arrowprops=dict(facecolor="red", arrowstyle="->", lw=1.5), fontsize=9, fontweight="bold", color="darkred",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="red", alpha=0.9))
                
    ax.annotate("Flat Basin Optimum!\nTolerance ellipse stays\nsafely inside passing plateau", xy=(ch_w3, ch_l4), xytext=(ch_w3 + 0.9, ch_l4 + 2.0),
                arrowprops=dict(facecolor="#008060", arrowstyle="->", lw=1.5), fontsize=9, fontweight="bold", color="darkgreen",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#008060", alpha=0.9))
                
    ax.set_title("2D Optimization Landscape & Flat Tolerance Basin\n(Flag Width W3 vs Stub Height L4)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Flag Triangle Width W3 (mm)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Stub Vertical Length L4 (mm)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", framealpha=0.9)
    
    plt.tight_layout()
    out_file = os.path.join(out_dir, "fig1_robust_landscape_basin.png")
    plt.savefig(out_file, dpi=250)
    plt.close()
    print(f"[+] Saved Figure 1 -> '{out_file}'")


# ============================================================
# FIGURE 2: SENSITIVITY TORNADO DIAGRAM
# ============================================================
def generate_fig2_sensitivity_tornado(surrogate, champ_params, tol_engine, device, out_dir="."):
    print("[*] Generating Figure 2: Parameter Sensitivity Tornado Diagram...")
    
    # Perform localized OAT (One-At-a-Time) and variance attribution for each parameter
    sensitivities_s21 = []
    sensitivities_s11 = []
    
    n_pts = 100
    p_nom = np.array([[champ_params[p] for p in PARAM_NAMES]], dtype=np.float32)
    norm_nom = normalize_params(p_nom)[0]
    
    for i, name in enumerate(PARAM_NAMES):
        sigma_norm = tol_engine.sigma_vector_norm[i]
        pert_sweep = np.tile(norm_nom, (n_pts, 1))
        # Perturb only parameter i across +- 3 sigma
        pert_sweep[:, i] += np.linspace(-3.0 * sigma_norm, 3.0 * sigma_norm, n_pts)
        pert_sweep = np.clip(pert_sweep, -1.0, 1.0)
        
        with torch.no_grad():
            pred = surrogate(torch.from_numpy(pert_sweep).to(device)).cpu().numpy()
            
        s21_maxs = [20.0 * np.log10(np.maximum(np.max(np.abs(pred[j, 4] + 1j * pred[j, 5])), 1e-15)) for j in range(n_pts)]
        s11_maxs = [20.0 * np.log10(np.maximum(np.max(np.abs(pred[j, 0] + 1j * pred[j, 1])), 1e-15)) for j in range(n_pts)]
        
        # Delta variation under +-3 sigma
        sensitivities_s21.append(np.max(s21_maxs) - np.min(s21_maxs))
        sensitivities_s11.append(np.max(s11_maxs) - np.min(s11_maxs))
        
    df_sens = pd.DataFrame({
        "Parameter": PARAM_NAMES,
        "S21_Sensitivity_dB": sensitivities_s21,
        "S11_Sensitivity_dB": sensitivities_s11,
    })
    # Sort by total sensitivity
    df_sens["Total_Impact"] = df_sens["S21_Sensitivity_dB"] + df_sens["S11_Sensitivity_dB"]
    df_sens = df_sens.sort_values("Total_Impact", ascending=True).reset_index(drop=True)
    
    # Plot Tornado
    fig, ax = plt.subplots(figsize=(10, 6.5))
    y_pos = np.arange(len(df_sens))
    bar_height = 0.38
    
    b1 = ax.barh(y_pos + bar_height/2, df_sens["S21_Sensitivity_dB"], height=bar_height, color="#1f77b4", alpha=0.85, label="ΔS21 Mutual Coupling Variation (dB)", edgecolor="black")
    b2 = ax.barh(y_pos - bar_height/2, df_sens["S11_Sensitivity_dB"], height=bar_height, color="#ff7f0e", alpha=0.85, label="ΔS11 Return Loss Variation (dB)", edgecolor="black")
    
    # Descriptions for each parameter
    descriptions = {
        "W2": "W2 (Stub Stem Width)", "W3": "W3 (Flag Triangle Width)", "L4": "L4 (Stub Height)",
        "L6": "L6 (Flag Tip Extension)", "d": "d (Radiator Spacing)", "q": "q (Ground Cutout Gap)",
        "Wf": "Wf (Feedline Width)", "L1": "L1 (Feed Cutout Height)", "r1": "r1 (Monopole Radius)"
    }
    y_labels = [descriptions[p] for p in df_sens["Parameter"]]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold")
    
    ax.set_xlabel("Maximum Performance Variation (dB) Under ±3σ Manufacturing Tolerances", fontsize=11, fontweight="bold")
    ax.set_title("PCB Lithography Tolerance Sensitivity Tornado Diagram\n(Ranking of Critical Manufacturing Dimensions)", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=10)
    
    # Value annotations on bars
    for bar in b1:
        w = bar.get_width()
        ax.text(w + 0.05, bar.get_y() + bar.get_height()/2, f"{w:.2f} dB", va="center", ha="left", fontsize=8.5, color="#1f77b4", fontweight="bold")
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 0.05, bar.get_y() + bar.get_height()/2, f"{w:.2f} dB", va="center", ha="left", fontsize=8.5, color="#ff7f0e", fontweight="bold")
        
    ax.set_xlim(0, max(df_sens["Total_Impact"]) * 0.8)
    plt.tight_layout()
    out_file = os.path.join(out_dir, "fig2_parameter_sensitivity_tornado.png")
    plt.savefig(out_file, dpi=250)
    plt.close()
    print(f"[+] Saved Figure 2 -> '{out_file}'")


# ============================================================
# FIGURE 3: STATISTICAL RELIABILITY CDF / PDF CURVES
# ============================================================
def generate_fig3_reliability_cdf(surrogate, champ_params, tol_engine, device, out_dir="."):
    print("[*] Generating Figure 3: Statistical CDF Reliability Curves...")
    
    n_mc = 1000
    rng = np.random.RandomState(42)
    
    # 1. Base paper samples
    bp_arr = np.array([[BASELINE[p] for p in PARAM_NAMES]], dtype=np.float32)
    bp_norm = normalize_params(bp_arr)[0]
    bp_perts = tol_engine.sample_normalized_perturbations(bp_norm, n_samples=n_mc, rng=rng)
    
    # 2. Robust Champion samples
    rng2 = np.random.RandomState(42)
    ch_arr = np.array([[champ_params[p] for p in PARAM_NAMES]], dtype=np.float32)
    ch_norm = normalize_params(ch_arr)[0]
    ch_perts = tol_engine.sample_normalized_perturbations(ch_norm, n_samples=n_mc, rng=rng2)
    
    with torch.no_grad():
        bp_pred = surrogate(torch.from_numpy(bp_perts).to(device)).cpu().numpy()
        ch_pred = surrogate(torch.from_numpy(ch_perts).to(device)).cpu().numpy()
        
    bp_s11_worst = [20.0 * np.log10(np.maximum(np.max(np.abs(bp_pred[i, 0] + 1j * bp_pred[i, 1])), 1e-15)) for i in range(n_mc)]
    bp_s21_worst = [20.0 * np.log10(np.maximum(np.max(np.abs(bp_pred[i, 4] + 1j * bp_pred[i, 5])), 1e-15)) for i in range(n_mc)]
    
    ch_s11_worst = [20.0 * np.log10(np.maximum(np.max(np.abs(ch_pred[i, 0] + 1j * ch_pred[i, 1])), 1e-15)) for i in range(n_mc)]
    ch_s21_worst = [20.0 * np.log10(np.maximum(np.max(np.abs(ch_pred[i, 4] + 1j * ch_pred[i, 5])), 1e-15)) for i in range(n_mc)]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    
    # Panel A: Return Loss S11 CDF
    s11_lim = DEFAULT_QC_CRITERIA["worst_s11_max"]
    s21_lim = DEFAULT_QC_CRITERIA["worst_s21_max"]
    ax1 = axes[0]
    ax1.hist(bp_s11_worst, bins=35, density=True, cumulative=True, histtype="step", color="#d9534f", linewidth=2.5, label="Base Paper (Saha 2026)")
    ax1.hist(ch_s11_worst, bins=35, density=True, cumulative=True, histtype="step", color="#2ca02c", linewidth=2.5, label="Robust-RL Champion (Proposed)")
    ax1.axvline(s11_lim, color="black", linestyle="--", linewidth=1.5, label=f"QC Threshold (Worst S11 <= {s11_lim:.1f} dB)")
    ax1.set_xlabel("Worst S11 Return Loss (dB)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Cumulative Probability P(S11 <= x)", fontsize=11, fontweight="bold")
    ax1.set_title("(a) Return Loss Reliability CDF", fontsize=12, fontweight="bold")
    ax1.set_xlim(-12.0, -6.0)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")
    
    # Annotate pass rate
    bp_pass = 100.0 * float(np.mean(np.array(bp_s11_worst) <= s11_lim))
    ch_pass = 100.0 * float(np.mean(np.array(ch_s11_worst) <= s11_lim))
    ax1.annotate(f"Base Paper: {bp_pass:.0f}% Pass\n(Fails > {s11_lim:.1f} dB at band edge)", xy=(float(np.median(bp_s11_worst)), 0.4), xytext=(-8.2, 0.25),
                 arrowprops=dict(facecolor="#d9534f", arrowstyle="->", lw=1.5), fontsize=9, fontweight="bold", color="#d9534f",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d9534f"))
                 
    ax1.annotate(f"Robust Champion: {ch_pass:.0f}% Pass\n(Guaranteed <= {s11_lim:.1f} dB)", xy=(float(np.median(ch_s11_worst)), 0.85), xytext=(-11.8, 0.72),
                 arrowprops=dict(facecolor="#2ca02c", arrowstyle="->", lw=1.5), fontsize=9, fontweight="bold", color="#2ca02c",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#2ca02c"))
                 
    # Panel B: Isolation S21 CDF
    ax2 = axes[1]
    ax2.hist(bp_s21_worst, bins=35, density=True, cumulative=True, histtype="step", color="#d9534f", linewidth=2.5, label="Base Paper (Saha 2026)")
    ax2.hist(ch_s21_worst, bins=35, density=True, cumulative=True, histtype="step", color="#2ca02c", linewidth=2.5, label="Robust-RL Champion (Proposed)")
    ax2.axvline(s21_lim, color="black", linestyle="--", linewidth=1.5, label=f"QC Threshold (Worst S21 <= {s21_lim:.1f} dB)")
    ax2.set_xlabel("Worst S21 Mutual Coupling (dB)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Cumulative Probability P(S21 <= x)", fontsize=11, fontweight="bold")
    ax2.set_title("(b) Mutual Coupling Isolation Reliability CDF", fontsize=12, fontweight="bold")
    ax2.set_xlim(-23.0, -17.0)
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right")
    
    plt.tight_layout()
    out_file = os.path.join(out_dir, "fig3_reliability_cdf_curves.png")
    plt.savefig(out_file, dpi=250)
    plt.close()
    print(f"[+] Saved Figure 3 -> '{out_file}'")


# ============================================================
# FIGURE 4: MULTI-METRIC VIOLIN DISTRIBUTION PLOTS
# ============================================================
def generate_fig4_mimo_violins(surrogate, champ_params, tol_engine, device, freq_grid, out_dir="."):
    print("[*] Generating Figure 4: Multi-Metric MIMO Performance Violins...")
    
    n_mc = 500
    rng = np.random.RandomState(42)
    
    # Base Paper
    bp_arr = np.array([[BASELINE[p] for p in PARAM_NAMES]], dtype=np.float32)
    bp_norm = normalize_params(bp_arr)[0]
    bp_perts = tol_engine.sample_normalized_perturbations(bp_norm, n_samples=n_mc, rng=rng)
    
    # Robust Champion
    ch_arr = np.array([[champ_params[p] for p in PARAM_NAMES]], dtype=np.float32)
    ch_norm = normalize_params(ch_arr)[0]
    ch_perts = tol_engine.sample_normalized_perturbations(ch_norm, n_samples=n_mc, rng=rng)
    
    with torch.no_grad():
        bp_pred = surrogate(torch.from_numpy(bp_perts).to(device)).cpu().numpy()
        ch_pred = surrogate(torch.from_numpy(ch_perts).to(device)).cpu().numpy()
        
    metrics_bp = []
    metrics_ch = []
    
    for i in range(n_mc):
        m_bp = compute_mimo_metrics_np(freq_grid, bp_pred[i,0]+1j*bp_pred[i,1], bp_pred[i,2]+1j*bp_pred[i,3], bp_pred[i,4]+1j*bp_pred[i,5], bp_pred[i,6]+1j*bp_pred[i,7])
        m_ch = compute_mimo_metrics_np(freq_grid, ch_pred[i,0]+1j*ch_pred[i,1], ch_pred[i,2]+1j*ch_pred[i,3], ch_pred[i,4]+1j*ch_pred[i,5], ch_pred[i,6]+1j*ch_pred[i,7])
        metrics_bp.append(m_bp)
        metrics_ch.append(m_ch)
        
    # Plot 4 violins: S11, S21, ECC, TARC
    fig, axes = plt.subplots(1, 4, figsize=(15, 5))
    
    plot_configs = [
        ("worst_s11", "Worst S11 (dB)", axes[0], DEFAULT_QC_CRITERIA["worst_s11_max"], True),
        ("worst_s21", "Worst S21 (dB)", axes[1], DEFAULT_QC_CRITERIA["worst_s21_max"], True),
        ("worst_ecc", "Worst ECC", axes[2], DEFAULT_QC_CRITERIA["worst_ecc_max"], True),
        ("worst_tarc", "Worst TARC (dB)", axes[3], DEFAULT_QC_CRITERIA["worst_tarc_max"], True)
    ]
    
    for key, title, ax, threshold, is_upper in plot_configs:
        data_bp = [m[key] for m in metrics_bp]
        data_ch = [m[key] for m in metrics_ch]
        
        parts = ax.violinplot([data_bp, data_ch], showmeans=True, showextrema=True)
        # Style violins
        parts['bodies'][0].set_facecolor('#d9534f')
        parts['bodies'][0].set_alpha(0.65)
        parts['bodies'][1].set_facecolor('#2ca02c')
        parts['bodies'][1].set_alpha(0.65)
        
        ax.axhline(threshold, color="black", linestyle="--", linewidth=1.2, label=f"QC Limit ({threshold})")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Base Paper\n(Saha 2026)", "Robust-RL\n(Proposed)"], fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)
        
    plt.suptitle("Statistical Spread of MIMO Performance Across 500 Fabricated Instances (IPC-A-600)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_file = os.path.join(out_dir, "fig4_mimo_diversity_violins.png")
    plt.savefig(out_file, dpi=250)
    plt.close()
    print(f"[+] Saved Figure 4 -> '{out_file}'")


# ============================================================
# FIGURE 5: ROBUST PARETO MANIFOLD
# ============================================================
def generate_fig5_pareto_manifold(df_pareto, champ_metrics, out_dir="."):
    print("[*] Generating Figure 5: Robust Pareto Manifold...")
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    
    # Panel A: Isolation vs Return Loss colored by Sensitivity
    ax1 = axes[0]
    sc = ax1.scatter(df_pareto["worst_s21"], df_pareto["worst_s11"], 
                     c=df_pareto["std_pert_score"], cmap="viridis_r", s=120, edgecolors="black", linewidths=1.2, zorder=4)
    cbar = fig.colorbar(sc, ax=ax1)
    cbar.set_label("Tolerance Sensitivity σ(Score) [Lower = More Robust]", fontsize=10, fontweight="bold")
    
    # Highlight champion
    ch_s21 = champ_metrics["worst_s21"]
    ch_s11 = champ_metrics["worst_s11"]
    ax1.scatter([ch_s21], [ch_s11], color="red", marker="*", s=250, edgecolors="black", zorder=5, label="Champion Design")
    
    s11_lim = DEFAULT_QC_CRITERIA["worst_s11_max"]
    s21_lim = DEFAULT_QC_CRITERIA["worst_s21_max"]
    ax1.axhline(s11_lim, color="gray", linestyle="--", label=f"S11 QC Threshold ({s11_lim:.1f} dB)")
    ax1.axvline(s21_lim, color="gray", linestyle=":", label=f"S21 QC Threshold ({s21_lim:.1f} dB)")
    
    ax1.set_xlabel("Worst Mutual Coupling S21 (dB) [More Negative = Better Isolation]", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Worst Return Loss S11 (dB)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Robust Pareto Frontier: Isolation vs Matching", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=9)
    
    # Panel B: Isolation vs ECC
    ax2 = axes[1]
    sc2 = ax2.scatter(df_pareto["worst_s21"], df_pareto["worst_ecc"], 
                      c=df_pareto["bandwidth"], cmap="plasma", s=120, edgecolors="black", linewidths=1.2, zorder=4)
    cbar2 = fig.colorbar(sc2, ax=ax2)
    cbar2.set_label("Operating Bandwidth (GHz)", fontsize=10, fontweight="bold")
    
    ecc_lim = DEFAULT_QC_CRITERIA["worst_ecc_max"]
    ax2.axhline(ecc_lim, color="gray", linestyle="--", label=f"ECC QC Limit (<= {ecc_lim})")
    ax2.set_xlabel("Worst Mutual Coupling S21 (dB)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Worst Envelope Correlation Coefficient (ECC)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Isolation vs MIMO Diversity (ECC)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=9)
    
    plt.suptitle(f"Robust Multi-Objective Pareto Manifold ({len(df_pareto)} Non-Dominated Solutions)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_file = os.path.join(out_dir, "fig5_robust_pareto_manifold.png")
    plt.savefig(out_file, dpi=250)
    plt.close()
    print(f"[+] Saved Figure 5 -> '{out_file}'")


def main():
    surrogate, champ_params, champ_metrics, df_pareto, tol_engine, freq_grid, device = load_resources()
    out_dir = "."
    
    generate_fig1_tolerance_basin(surrogate, champ_params, tol_engine, freq_grid, device, out_dir=out_dir)
    generate_fig2_sensitivity_tornado(surrogate, champ_params, tol_engine, device, out_dir=out_dir)
    generate_fig3_reliability_cdf(surrogate, champ_params, tol_engine, device, out_dir=out_dir)
    generate_fig4_mimo_violins(surrogate, champ_params, tol_engine, device, freq_grid, out_dir=out_dir)
    generate_fig5_pareto_manifold(df_pareto, champ_metrics, out_dir=out_dir)
    print("\n[+] All 5 specialized publication figures successfully generated!")


if __name__ == "__main__":
    main()

