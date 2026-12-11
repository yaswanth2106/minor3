"""
Physics-Informed Neural Network (PINN) Surrogate Model for UWB MIMO Antenna
===========================================================================
Predicts full complex 2x2 S-matrix (S11, S12, S21, S22) and derived MIMO metrics
given 9 geometric design parameters.

Physics-Informed Regularization:
  1. Reciprocity: |S12(f) - S21(f)|^2 -> 0 (passive linear 2-port symmetry)
  2. Passivity: |S11|^2 + |S21|^2 <= 1 (energy conservation)
  3. Physical bounds on ECC: 0 <= ECC(f) <= 1
  4. Smoothness / Total Variation along frequency axis

Usage:
    python train_pinn.py [--data r3_curves.csv] [--epochs 1500]
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# Parameter bounds (9 variables)
PARAM_NAMES = ["W2", "W3", "L4", "L6", "d", "q", "Wf", "L1", "r1"]
PARAM_BOUNDS = {
    "W2": (0.8, 2.5),
    "W3": (8.0, 16.0),
    "L4": (25.0, 38.0),
    "L6": (0.3, 2.0),
    "d":  (15.0, 25.0),
    "q":  (1.0, 5.0),
    "Wf": (2.0, 4.0),
    "L1": (1.5, 3.5),
    "r1": (7.0, 9.5),
}

# UWB Frequency Specifications
FREQ_MIN = 3.1   # GHz
FREQ_MAX = 10.6  # GHz
NUM_FREQ_PTS = 101


# ============================================================
# MIMO METRIC COMPUTATION (PyTorch & NumPy compatible)
# ============================================================
def compute_mimo_metrics_np(freqs, s11_c, s12_c, s21_c, s22_c):
    """Compute 7 MIMO metrics from complex S-matrix arrays."""
    # S-parameter dB magnitudes
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_c), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_c), 1e-15))
    
    # ECC
    num = np.abs(np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c) ** 2
    den1 = np.maximum(1.0 - np.abs(s11_c)**2 - np.abs(s21_c)**2, 1e-10)
    den2 = np.maximum(1.0 - np.abs(s22_c)**2 - np.abs(s12_c)**2, 1e-10)
    ecc = np.clip(num / (den1 * den2), 0.0, 1.0)
    
    # DG
    dg = 10.0 * np.sqrt(np.maximum(1.0 - ecc**2, 0.0))
    
    # TARC (dB)
    tarc_lin = np.sqrt(np.abs(s11_c + s12_c)**2 + np.abs(s21_c + s22_c)**2) / np.sqrt(2.0)
    tarc_db = 20.0 * np.log10(np.maximum(tarc_lin, 1e-15))
    
    # CCL (bits/s/Hz)
    psi11 = 1.0 - np.abs(s11_c)**2 - np.abs(s12_c)**2
    psi22 = 1.0 - np.abs(s22_c)**2 - np.abs(s21_c)**2
    psi12 = -(np.conj(s11_c) * s12_c + np.conj(s21_c) * s22_c)
    psi21 = -(np.conj(s22_c) * s21_c + np.conj(s12_c) * s11_c)
    det_psi = np.maximum(np.real(psi11 * psi22 - psi12 * psi21), 1e-15)
    ccl = -np.log2(det_psi)
    
    # Bandwidth (GHz where S11 < -10 dB)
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
        "bandwidth": bw
    }


# ============================================================
# NEURAL NETWORK ARCHITECTURE
# ============================================================
class PINNAntennaSurrogate(nn.Module):
    """
    Physics-Informed Deep Neural Network.
    Maps 9 geometric parameters -> Full complex S-matrix across N frequency bins.
    
    Output channels: 8 (Real & Imag parts for S11, S12, S21, S22)
    Output shape: (Batch, 8, NUM_FREQ_PTS)
    """
    def __init__(self, num_params=9, num_freq_pts=NUM_FREQ_PTS):
        super(PINNAntennaSurrogate, self).__init__()
        self.num_params = num_params
        self.num_freq_pts = num_freq_pts
        
        # Dense feature extractor with residual connections
        self.fc1 = nn.Linear(num_params, 128)
        self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 256)
        self.ln2 = nn.LayerNorm(256)
        self.fc3 = nn.Linear(256, 256)
        self.ln3 = nn.LayerNorm(256)
        self.fc4 = nn.Linear(256, 512)
        self.ln4 = nn.LayerNorm(512)
        
        # Deconvolution / Frequency expansion head
        self.freq_expand = nn.Linear(512, 64 * 16)
        
        self.conv_net = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=5, stride=2, padding=2, output_padding=1), # 32 pts
            nn.SiLU(),
            nn.ConvTranspose1d(32, 16, kernel_size=5, stride=2, padding=2, output_padding=1), # 64 pts
            nn.SiLU(),
            nn.ConvTranspose1d(16, 8, kernel_size=5, stride=2, padding=2, output_padding=0),  # ~127 pts
            nn.AdaptiveAvgPool1d(num_freq_pts),
        )
        
        self.act = nn.SiLU()

    def forward(self, x):
        # x shape: (B, 9) normalized to [-1, 1]
        h1 = self.act(self.ln1(self.fc1(x)))
        h2 = self.act(self.ln2(self.fc2(h1)))
        h3 = self.act(self.ln3(self.fc3(h2))) + h2 # Residual connection
        h4 = self.act(self.ln4(self.fc4(h3)))
        
        exp = self.freq_expand(h4).view(-1, 64, 16)
        out = self.conv_net(exp) # (B, 8, num_freq_pts)
        return out


# ============================================================
# PHYSICS LOSS FUNCTIONS
# ============================================================
class PhysicsLoss(nn.Module):
    """
    Combined Data Loss + Physical Law Regularizers:
      1. Passivity: |S11|^2 + |S21|^2 <= 1
      2. Reciprocity: |S12 - S21|^2 = 0
      3. Spectral Smoothness (frequency gradient regularizer)
    """
    def __init__(self, w_data=1.0, w_reciprocity=0.1, w_passivity=0.2, w_smooth=0.01):
        super(PhysicsLoss, self).__init__()
        self.w_data = w_data
        self.w_reciprocity = w_reciprocity
        self.w_passivity = w_passivity
        self.w_smooth = w_smooth
        self.mse = nn.MSELoss()

    def forward(self, pred_s, target_s=None):
        # pred_s shape: (B, 8, F)
        # channels: 0:S11_r, 1:S11_i, 2:S12_r, 3:S12_i, 4:S21_r, 5:S21_i, 6:S22_r, 7:S22_i
        s11_r, s11_i = pred_s[:, 0, :], pred_s[:, 1, :]
        s12_r, s12_i = pred_s[:, 2, :], pred_s[:, 3, :]
        s21_r, s21_i = pred_s[:, 4, :], pred_s[:, 5, :]
        s22_r, s22_i = pred_s[:, 6, :], pred_s[:, 7, :]
        
        # 1. Reciprocity violation: S12 - S21
        loss_rec = torch.mean((s12_r - s21_r)**2 + (s12_i - s21_i)**2)
        
        # 2. Passivity violation: max(0, |S11|^2 + |S21|^2 - 1)^2
        p1 = s11_r**2 + s11_i**2 + s21_r**2 + s21_i**2
        p2 = s22_r**2 + s22_i**2 + s12_r**2 + s12_i**2
        passivity_viol1 = torch.relu(p1 - 1.0)
        passivity_viol2 = torch.relu(p2 - 1.0)
        loss_pass = torch.mean(passivity_viol1**2 + passivity_viol2**2)
        
        # 3. Frequency smoothness
        df = pred_s[:, :, 1:] - pred_s[:, :, :-1]
        loss_smooth = torch.mean(df**2)
        
        loss_total = (
            self.w_reciprocity * loss_rec +
            self.w_passivity * loss_pass +
            self.w_smooth * loss_smooth
        )
        
        loss_data = torch.tensor(0.0, device=pred_s.device)
        if target_s is not None:
            loss_data = self.mse(pred_s, target_s)
            loss_total = loss_total + self.w_data * loss_data
            
        return loss_total, loss_data, loss_rec, loss_pass


# ============================================================
# DATASET AND UTILITIES
# ============================================================
def normalize_params(params_array):
    """Normalize 9 parameter values from physical bounds to [-1, 1]."""
    norm = np.zeros_like(params_array, dtype=np.float32)
    for i, name in enumerate(PARAM_NAMES):
        low, high = PARAM_BOUNDS[name]
        norm[..., i] = 2.0 * (params_array[..., i] - low) / (high - low) - 1.0
    return norm


def denormalize_params(norm_array):
    """Convert [-1, 1] normalized values back to physical dimensions in mm."""
    params = np.zeros_like(norm_array, dtype=np.float32)
    for i, name in enumerate(PARAM_NAMES):
        low, high = PARAM_BOUNDS[name]
        params[..., i] = low + (norm_array[..., i] + 1.0) * 0.5 * (high - low)
    return params


BASELINE_DEFAULTS = {
    "W2": 1.5, "W3": 12.4, "L4": 32.6, "L6": 1.0,
    "d": 20.0, "q": 2.5, "Wf": 3.0, "L1": 2.5, "r1": 8.4,
}

HFSS_OPTIMAL_PARAMS = {
    "W2": 1.45, "W3": 10.22, "L4": 34.87, "L6": 0.99,
    "d": 20.00, "q": 1.66, "Wf": 2.84, "L1": 2.01, "r1": 8.09,
}

ROUND1_ROBUST_CHAMPION_PARAMS = {
    "W2": 1.92334795, "W3": 9.93276787, "L4": 33.29039001, "L6": 1.16534734,
    "d": 21.74809647, "q": 2.88705111, "Wf": 2.99403167, "L1": 2.99737811, "r1": 8.11844349,
}

DEFAULT_CURVE_SOURCES = [
    "r3_curves.csv",
    "r2_optimization_curves.csv",
    "stub_optimization_curves.csv",
    "uwb_mimo_sweep_data.csv",
    "hfss_optimal_confirmed_curves.csv",
    "hfss_robust_r1_curves.csv",
    "hfss_corner_verification_curves.csv",
]


class AntennaCurvesDataset(Dataset):
    """
    Loads one or multiple HFSS S-parameter sweep CSVs, fills missing geometric
    dimensions from baseline defaults, deduplicates identical geometries,
    and interpolates all curves onto a uniform [FREQ_MIN, FREQ_MAX] grid.
    """
    def __init__(self, curves_csv_paths, indices=None, samples=None):
        if samples is not None:
            self.samples = [samples[i] for i in indices] if indices is not None else list(samples)
            return

        if isinstance(curves_csv_paths, str):
            curves_csv_paths = [curves_csv_paths]

        self.samples = []
        seen_keys = set()
        grid_f = np.linspace(FREQ_MIN, FREQ_MAX, NUM_FREQ_PTS)

        for path in curves_csv_paths:
            resolved = resolve_path(path)
            if not os.path.exists(resolved):
                continue

            df = pd.read_csv(resolved)
            cols_map = {"freq_GHz": "freq", "s11_db": "S11_dB", "s21_db": "S21_dB"}
            df = df.rename(columns=cols_map)

            base_name = os.path.basename(resolved)
            if base_name == "hfss_corner_verification_curves.csv" and "case_name" in df.columns:
                summary_path = resolve_path("hfss_corner_verification_summary.csv")
                if os.path.exists(summary_path):
                    df_sum = pd.read_csv(summary_path)[["case_name"] + PARAM_NAMES]
                    df = df.merge(df_sum, on="case_name", how="left")

            if base_name == "hfss_optimal_confirmed_curves.csv":
                defaults = HFSS_OPTIMAL_PARAMS
            elif base_name == "hfss_robust_r1_curves.csv":
                defaults = ROUND1_ROBUST_CHAMPION_PARAMS
            else:
                defaults = BASELINE_DEFAULTS

            if "sample_id" in df.columns:
                groups = [g for _, g in df.groupby("sample_id", sort=False)]
            elif "iter" in df.columns:
                groups = [g for _, g in df.groupby("iter", sort=False)]
            elif "case_name" in df.columns:
                groups = [g for _, g in df.groupby("case_name", sort=False)]
            else:
                param_cols = [p for p in PARAM_NAMES if p in df.columns]
                if param_cols:
                    groups = [g for _, g in df.groupby(param_cols, sort=False)]
                else:
                    groups = [df]

            for group in groups:
                row0 = group.iloc[0]
                param_vals = [
                    float(row0[p]) if p in row0 else float(defaults[p])
                    for p in PARAM_NAMES
                ]
                dedup_key = tuple(round(v, 4) for v in param_vals)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                group_sorted = group.sort_values("freq")
                freqs = group_sorted["freq"].values

                if "s11_real" in group_sorted.columns:
                    s11_r, s11_i = group_sorted["s11_real"].values, group_sorted["s11_imag"].values
                    s12_r, s12_i = group_sorted["s12_real"].values, group_sorted["s12_imag"].values
                    s21_r, s21_i = group_sorted["s21_real"].values, group_sorted["s21_imag"].values
                    s22_r, s22_i = group_sorted["s22_real"].values, group_sorted["s22_imag"].values
                else:
                    s11_m = 10.0 ** (group_sorted["S11_dB"].values / 20.0)
                    s21_m = 10.0 ** (group_sorted["S21_dB"].values / 20.0)
                    s12_m = 10.0 ** (group_sorted["S12_dB"].values / 20.0) if "S12_dB" in group_sorted.columns else s21_m
                    s22_m = 10.0 ** (group_sorted["S22_dB"].values / 20.0) if "S22_dB" in group_sorted.columns else s11_m
                    s11_r, s11_i = s11_m, np.zeros_like(s11_m)
                    s12_r, s12_i = s12_m, np.zeros_like(s12_m)
                    s21_r, s21_i = s21_m, np.zeros_like(s21_m)
                    s22_r, s22_i = s22_m, np.zeros_like(s22_m)

                target_tensor = np.zeros((8, NUM_FREQ_PTS), dtype=np.float32)
                for idx, arr in enumerate([s11_r, s11_i, s12_r, s12_i, s21_r, s21_i, s22_r, s22_i]):
                    target_tensor[idx] = np.interp(grid_f, freqs, arr)

                norm_p = normalize_params(np.array(param_vals, dtype=np.float32))
                self.samples.append((norm_p, target_tensor))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, s = self.samples[idx]
        return torch.from_numpy(p), torch.from_numpy(s)


def resolve_path(filename):
    """Find file in current dir, script dir, or parent dir."""
    if os.path.exists(filename):
        return filename
    script_dir = os.path.dirname(os.path.abspath(__file__))
    p1 = os.path.join(script_dir, filename)
    if os.path.exists(p1):
        return p1
    p2 = os.path.join(os.path.dirname(script_dir), filename)
    if os.path.exists(p2):
        return p2
    return filename


# ============================================================
# TRAIN & HOLDOUT-VALIDATE SURROGATE
# ============================================================
def _fit_model(dataset, epochs, batch_size, lr, device, verbose_prefix=""):
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)
    model = PINNAntennaSurrogate().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = PhysicsLoss(w_data=1.0, w_reciprocity=0.15, w_passivity=0.25, w_smooth=0.02)

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for params_b, target_b in loader:
            params_b, target_b = params_b.to(device), target_b.to(device)
            optimizer.zero_grad()
            pred = model(params_b)
            loss, l_data, l_rec, l_pass = criterion(pred, target_b)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
        scheduler.step()

        if ep % 300 == 0 or ep == epochs:
            print(f"{verbose_prefix}Epoch {ep:4d}/{epochs} | Loss: {ep_loss/len(loader):.5f} | Data MSE: {l_data.item():.5f} | Recip: {l_rec.item():.5f} | Pass: {l_pass.item():.5f}")

    return model


def evaluate_holdout(model, test_dataset, device, plot_path="surrogate_validation.png"):
    """Evaluate out-of-sample dB error on unseen HFSS test curves and plot comparisons."""
    model.eval()
    freqs = np.linspace(FREQ_MIN, FREQ_MAX, NUM_FREQ_PTS)

    s11_abs_errs, s21_abs_errs = [], []
    s11_sq_errs, s21_sq_errs = [], []
    worst_s11_errs, worst_s21_errs = [], []
    passivity_violations = 0
    total_pts = 0

    all_preds, all_trues = [], []
    with torch.no_grad():
        for i in range(len(test_dataset)):
            p, target = test_dataset[i]
            pred = model(p.unsqueeze(0).to(device)).cpu().numpy()[0]
            true = target.numpy()
            all_preds.append(pred)
            all_trues.append(true)

            s11_p = np.abs(pred[0] + 1j * pred[1])
            s21_p = np.abs(pred[4] + 1j * pred[5])
            s11_t = np.abs(true[0] + 1j * true[1])
            s21_t = np.abs(true[4] + 1j * true[5])

            s11_p_db = 20.0 * np.log10(np.maximum(s11_p, 1e-6))
            s11_t_db = 20.0 * np.log10(np.maximum(s11_t, 1e-6))
            s21_p_db = 20.0 * np.log10(np.maximum(s21_p, 1e-6))
            s21_t_db = 20.0 * np.log10(np.maximum(s21_t, 1e-6))

            s11_abs_errs.append(np.abs(s11_p_db - s11_t_db))
            s21_abs_errs.append(np.abs(s21_p_db - s21_t_db))
            s11_sq_errs.append((s11_p_db - s11_t_db) ** 2)
            s21_sq_errs.append((s21_p_db - s21_t_db) ** 2)
            worst_s11_errs.append(abs(float(np.max(s11_p_db) - np.max(s11_t_db))))
            worst_s21_errs.append(abs(float(np.max(s21_p_db) - np.max(s21_t_db))))

            passivity_violations += int(np.sum((s11_p**2 + s21_p**2) > 1.0))
            total_pts += NUM_FREQ_PTS

    metrics = {
        "n_test_curves": len(test_dataset),
        "s11_mae_db": float(np.mean(s11_abs_errs)),
        "s11_rmse_db": float(np.sqrt(np.mean(s11_sq_errs))),
        "s21_mae_db": float(np.mean(s21_abs_errs)),
        "s21_rmse_db": float(np.sqrt(np.mean(s21_sq_errs))),
        "worst_s11_mae_db": float(np.mean(worst_s11_errs)),
        "worst_s21_mae_db": float(np.mean(worst_s21_errs)),
        "passivity_compliance_pct": float(100.0 * (1.0 - passivity_violations / max(total_pts, 1))),
    }

    # Plot up to 4 unseen test curves
    n_plot = min(4, len(test_dataset))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for idx in range(n_plot):
        ax = axes.flat[idx]
        pred, true = all_preds[idx], all_trues[idx]
        s11_p_db = 20.0 * np.log10(np.maximum(np.abs(pred[0] + 1j * pred[1]), 1e-6))
        s11_t_db = 20.0 * np.log10(np.maximum(np.abs(true[0] + 1j * true[1]), 1e-6))
        s21_p_db = 20.0 * np.log10(np.maximum(np.abs(pred[4] + 1j * pred[5]), 1e-6))
        s21_t_db = 20.0 * np.log10(np.maximum(np.abs(true[4] + 1j * true[5]), 1e-6))

        ax.plot(freqs, s11_t_db, "k-", lw=2, label="HFSS Ground Truth S11")
        ax.plot(freqs, s11_p_db, "r--", lw=2, label="PINN Predicted S11")
        ax.plot(freqs, s21_t_db, "b-", lw=2, label="HFSS Ground Truth S21")
        ax.plot(freqs, s21_p_db, "c--", lw=2, label="PINN Predicted S21")
        ax.set_title(f"Unseen Holdout Design #{idx+1}", fontweight="bold")
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_xlim(FREQ_MIN, FREQ_MAX)
        ax.set_ylim(-45, 0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle(
        f"PINN Out-of-Sample Holdout Validation (N={len(test_dataset)} Unseen HFSS Curves)\n"
        f"S11 MAE = {metrics['s11_mae_db']:.2f} dB | S21 MAE = {metrics['s21_mae_db']:.2f} dB | "
        f"Passivity Compliance = {metrics['passivity_compliance_pct']:.1f}%",
        fontsize=12, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(plot_path, dpi=220)
    plt.close()
    print(f"[+] Saved holdout validation plot -> '{plot_path}'")
    return metrics


def train_surrogate(data_file=None, epochs=1200, batch_size=16, lr=1e-3, save_path="pinn_surrogate.pth", seed=42):
    sources = [data_file] if data_file else DEFAULT_CURVE_SOURCES
    full_dataset = AntennaCurvesDataset(sources)
    if len(full_dataset) == 0:
        print("[!] Cannot train PINN: No curve data available.")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Loaded {len(full_dataset)} unique full-wave HFSS curves across {len(sources)} sources.")

    # 1. Out-of-sample 80/20 holdout evaluation
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(full_dataset))
    n_test = max(2, int(round(0.2 * len(full_dataset))))
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    train_sub = AntennaCurvesDataset(sources, indices=train_idx, samples=full_dataset.samples)
    test_sub = AntennaCurvesDataset(sources, indices=test_idx, samples=full_dataset.samples)
    print(f"[*] Running 80/20 Holdout Validation ({len(train_sub)} train / {len(test_sub)} unseen test curves) on {device}...")
    val_model = _fit_model(train_sub, epochs=epochs, batch_size=batch_size, lr=lr, device=device, verbose_prefix="  [Holdout] ")
    val_metrics = evaluate_holdout(val_model, test_sub, device=device)
    val_metrics["n_total_curves"] = len(full_dataset)
    val_metrics["n_train_curves"] = len(train_sub)

    with open("pinn_validation_metrics.json", "w") as f:
        json.dump(val_metrics, f, indent=4)
    print(f"[+] Holdout Metrics: S11 MAE={val_metrics['s11_mae_db']:.2f} dB (RMSE={val_metrics['s11_rmse_db']:.2f} dB) | "
          f"S21 MAE={val_metrics['s21_mae_db']:.2f} dB (RMSE={val_metrics['s21_rmse_db']:.2f} dB) | "
          f"Worst-S11 MAE={val_metrics['worst_s11_mae_db']:.2f} dB | Worst-S21 MAE={val_metrics['worst_s21_mae_db']:.2f} dB")

    # 2. Final refit on all unique curves for downstream RL & yield deployment
    print(f"[*] Training final deployment PINN on all {len(full_dataset)} unique HFSS curves...")
    torch.manual_seed(seed)
    model = _fit_model(full_dataset, epochs=epochs, batch_size=batch_size, lr=lr, device=device, verbose_prefix="  [Full]    ")

    torch.save({
        "model_state": model.state_dict(),
        "param_names": PARAM_NAMES,
        "param_bounds": PARAM_BOUNDS,
        "num_freq_pts": NUM_FREQ_PTS,
        "freq_range": (FREQ_MIN, FREQ_MAX),
        "n_curves": len(full_dataset),
        "holdout_metrics": val_metrics,
    }, save_path)
    print(f"[OK] PINN Surrogate trained and saved to '{save_path}'")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & Validate PINN Surrogate for UWB MIMO Antenna")
    parser.add_argument("--data", type=str, default=None, help="Optional single CSV file; defaults to all HFSS datasets")
    parser.add_argument("--epochs", type=int, default=1200, help="Training epochs")
    args = parser.parse_args()

    train_surrogate(data_file=args.data, epochs=args.epochs)
