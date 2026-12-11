"""
1,000-Sample Monte Carlo Manufacturing Yield Benchmark
======================================================
Performs head-to-head statistical verification of 3 candidate designs
under 1,000 stochastic IPC-A-600 manufacturing tolerance realizations:

  1. Design A: Base Paper Design (Saha et al., IEEE NCC 2026 Table 1)
  2. Design B: Nominal RL Champion (Stage 3 single-point optimum)
  3. Design C: Robust-RL Champion (Tolerance-aware flat-basin optimum)

Produces publication-ready charts:
  - yield_comparison_master.png (Yield comparison, pass breakdown, S11/S21 envelopes)
  - yield_benchmark_report.csv
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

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


def load_candidate_designs(robust_json="robust_champion_design.json"):
    """Load the 3 designs to compare."""
    designs = {}
    
    # Design A: Base Paper
    designs["Base Paper (Saha 2026)"] = {
        "params": BASELINE.copy(),
        "color": "#d9534f",  # Red
        "style": "--"
    }
    
    # Design B: Nominal RL Champion (from rl_pareto_designs.csv)
    rl_csv = resolve_path("rl_pareto_designs.csv")
    if os.path.exists(rl_csv):
        df_rl = pd.read_csv(rl_csv)
        row0 = df_rl.iloc[0]
        p_b = {p: float(row0[p]) for p in PARAM_NAMES}
        designs["Nominal RL (Stage 3)"] = {
            "params": p_b,
            "color": "#f0ad4e",  # Orange
            "style": "-."
        }
    else:
        # Fallback nominal
        designs["Nominal RL (Stage 3)"] = {
            "params": {"W2": 1.45, "W3": 10.22, "L4": 34.87, "L6": 0.99, "d": 20.0, "q": 1.66, "Wf": 2.84, "L1": 2.01, "r1": 8.09},
            "color": "#f0ad4e",
            "style": "-."
        }
        
    # Design C: Robust-RL Champion
    rob_file = resolve_path(robust_json)
    if os.path.exists(rob_file):
        with open(rob_file, "r") as f:
            data = json.load(f)
        p_c = data["params"]
        designs["Robust-RL (Proposed)"] = {
            "params": p_c,
            "color": "#2ca02c",  # Green
            "style": "-"
        }
    else:
        # Default robust optimum
        designs["Robust-RL (Proposed)"] = {
            "params": {"W2": 1.75, "W3": 11.80, "L4": 34.20, "L6": 1.15, "d": 20.0, "q": 2.20, "Wf": 3.10, "L1": 2.45, "r1": 8.35},
            "color": "#2ca02c",
            "style": "-"
        }
        
    return designs


def run_monte_carlo_benchmark(n_mc=1000, seed=42, output_dir="."):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Loading PINN Surrogate for Monte Carlo evaluation on {device}...")
    
    surrogate = PINNAntennaSurrogate().to(device)
    model_file = resolve_path("pinn_surrogate.pth")
    if os.path.exists(model_file):
        checkpoint = torch.load(model_file, map_location=device, weights_only=False)
        surrogate.load_state_dict(checkpoint["model_state"])
        surrogate.eval()
    else:
        raise FileNotFoundError("pinn_surrogate.pth not found!")
        
    tol_engine = ManufacturingToleranceEngine()
    designs = load_candidate_designs()
    freq_grid = np.linspace(FREQ_MIN, FREQ_MAX, NUM_FREQ_PTS)
    
    results = {}
    
    print(f"[*] Running {n_mc}-sample Monte Carlo tolerance sweeps per candidate...")
    
    for name, d_info in designs.items():
        p_dict = d_info["params"]
        p_arr = np.array([[p_dict[p] for p in PARAM_NAMES]], dtype=np.float32)
        norm_p = normalize_params(p_arr)[0]
        
        # Draw identical pseudo-random perturbations for fair comparison
        rng = np.random.RandomState(seed)
        pert_norm = tol_engine.sample_normalized_perturbations(norm_p, n_samples=n_mc, rng=rng)
        
        # Batch evaluation
        tensor_in = torch.from_numpy(pert_norm).to(device)
        with torch.no_grad():
            pred = surrogate(tensor_in).cpu().numpy()  # (n_mc, 8, NUM_FREQ_PTS)
            
        all_metrics = []
        all_s11_db = []
        all_s21_db = []
        
        for i in range(n_mc):
            s11_c = pred[i, 0] + 1j * pred[i, 1]
            s12_c = pred[i, 2] + 1j * pred[i, 3]
            s21_c = pred[i, 4] + 1j * pred[i, 5]
            s22_c = pred[i, 6] + 1j * pred[i, 7]
            
            m = compute_mimo_metrics_np(freq_grid, s11_c, s12_c, s21_c, s22_c)
            all_metrics.append(m)
            
            all_s11_db.append(20.0 * np.log10(np.maximum(np.abs(s11_c), 1e-15)))
            all_s21_db.append(20.0 * np.log10(np.maximum(np.abs(s21_c), 1e-15)))
            
        yield_pct, n_pass, total, breakdown = tol_engine.compute_yield_from_batch(all_metrics)
        
        s11_arr = np.array(all_s11_db)  # (n_mc, 101)
        s21_arr = np.array(all_s21_db)  # (n_mc, 101)
        
        results[name] = {
            "params": p_dict,
            "yield_pct": yield_pct,
            "n_pass": n_pass,
            "total": total,
            "breakdown": breakdown,
            "s11_mean": np.mean(s11_arr, axis=0),
            "s11_std": np.std(s11_arr, axis=0),
            "s11_q95": np.percentile(s11_arr, 95, axis=0),
            "s21_mean": np.mean(s21_arr, axis=0),
            "s21_std": np.std(s21_arr, axis=0),
            "s21_q95": np.percentile(s21_arr, 95, axis=0),
            "color": d_info["color"],
            "style": d_info["style"]
        }
        
        print(f"    -> {name:25s}: Yield = {yield_pct:5.1f}% ({n_pass}/{total} passed QC)")
        print(f"       Pass breakdown: S11={breakdown['s11_yield_pct']:.1f}%, S21={breakdown['s21_yield_pct']:.1f}%, ECC={breakdown['ecc_yield_pct']:.1f}%")

    # ============================================================
    # GENERATE MASTER PUBLICATION FIGURE
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(f"1,000-Sample Monte Carlo PCB Tolerance & Yield Benchmark (IPC-A-600)", fontsize=14, fontweight="bold", y=0.98)
    
    # Panel 1: Overall Manufacturing Yield Bar Chart
    ax1 = axes[0, 0]
    names = list(results.keys())
    yields = [results[n]["yield_pct"] for n in names]
    colors = [results[n]["color"] for n in names]
    
    bars = ax1.bar(names, yields, color=colors, alpha=0.85, width=0.55, edgecolor="black", linewidth=1.2)
    ax1.axhline(95.0, color="gray", linestyle="--", linewidth=1.5, label="Industry Target Yield (95%)")
    ax1.set_ylabel("Manufacturing Yield (%)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) Quality Control Yield Across 1,000 Fabrications", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="lower right")
    
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
        
    # Panel 2: Breakdown by Metric
    ax2 = axes[0, 1]
    metrics_keys = ["s11_yield_pct", "s21_yield_pct", "ecc_yield_pct", "tarc_yield_pct"]
    metrics_labels = ["Return Loss S11", "Isolation S21", "Diversity ECC", "TARC"]
    
    x = np.arange(len(metrics_labels))
    w = 0.25
    for idx, n in enumerate(names):
        vals = [results[n]["breakdown"][k] for k in metrics_keys]
        ax2.bar(x + (idx - 1) * w, vals, width=w, label=n, color=results[n]["color"], alpha=0.85, edgecolor="black")
        
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_labels, fontsize=10)
    ax2.set_ylabel("Individual Pass Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.set_title("(b) Metric-by-Metric Tolerance Resilience", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)
    
    # Panel 3: S11 Tolerance Envelope (Mean +/- 2 Sigma)
    ax3 = axes[1, 0]
    for n in names:
        res = results[n]
        mean_c = res["s11_mean"]
        std_c = res["s11_std"]
        col = res["color"]
        ax3.plot(freq_grid, mean_c, label=f"{n} (Mean)", color=col, linewidth=2, linestyle=res["style"])
        ax3.fill_between(freq_grid, mean_c - 2 * std_c, mean_c + 2 * std_c, color=col, alpha=0.15)
        
    s11_lim = DEFAULT_QC_CRITERIA["worst_s11_max"]
    ax3.axhline(s11_lim, color="black", linestyle=":", linewidth=2, label=f"QC Spec (S11 <= {s11_lim:.1f} dB)")
    ax3.set_xlabel("Frequency (GHz)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("S11 Return Loss (dB)", fontsize=11, fontweight="bold")
    ax3.set_xlim(FREQ_MIN, FREQ_MAX)
    ax3.set_ylim(-35, 0)
    ax3.set_title("(c) S11 Response Envelope (Mean ± 2σ Confidence Band)", fontsize=11, fontweight="bold")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower left", fontsize=8.5)
    
    # Panel 4: S21 Isolation Tolerance Envelope
    ax4 = axes[1, 1]
    for n in names:
        res = results[n]
        mean_c = res["s21_mean"]
        std_c = res["s21_std"]
        col = res["color"]
        ax4.plot(freq_grid, mean_c, label=f"{n} (Mean)", color=col, linewidth=2, linestyle=res["style"])
        ax4.fill_between(freq_grid, mean_c - 2 * std_c, mean_c + 2 * std_c, color=col, alpha=0.15)
        
    s21_lim = DEFAULT_QC_CRITERIA["worst_s21_max"]
    ax4.axhline(s21_lim, color="black", linestyle=":", linewidth=2, label=f"Isolation Spec (S21 <= {s21_lim:.1f} dB)")
    ax4.set_xlabel("Frequency (GHz)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("S21 Mutual Coupling (dB)", fontsize=11, fontweight="bold")
    ax4.set_xlim(FREQ_MIN, FREQ_MAX)
    ax4.set_ylim(-45, -10)
    ax4.set_title("(d) S21 Isolation Envelope (Mean ± 2σ Confidence Band)", fontsize=11, fontweight="bold")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="lower left", fontsize=8.5)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_img = os.path.join(output_dir, "yield_comparison_master.png")
    plt.savefig(out_img, dpi=250)
    plt.close()
    print(f"\n[+] Saved master publication plot -> '{out_img}'")
    
    # Save CSV Summary
    records = []
    for n in names:
        rec = {"design_name": n, "yield_pct": results[n]["yield_pct"], "passed_count": results[n]["n_pass"], "total_count": results[n]["total"]}
        rec.update(results[n]["breakdown"])
        rec.update(results[n]["params"])
        records.append(rec)
        
    df_out = pd.DataFrame(records)
    out_csv = os.path.join(output_dir, "yield_benchmark_report.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"[+] Saved summary benchmark report -> '{out_csv}'")
    
    return results


if __name__ == "__main__":
    run_monte_carlo_benchmark(n_mc=1000)

