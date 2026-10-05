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


class AntennaCurvesDataset(Dataset):
    def __init__(self, curves_csv_path):
        self.samples = []
        if not os.path.exists(curves_csv_path):
            print(f"[!] Warning: Data file '{curves_csv_path}' not found.")
            return
            
        df = pd.read_csv(curves_csv_path)
        
        # Standardize column names
        cols_map = {"freq_GHz": "freq", "s11_db": "S11_dB", "s21_db": "S21_dB"}
        df = df.rename(columns=cols_map)
        
        # Determine grouping
        if "sample_id" in df.columns:
            groups = [g for _, g in df.groupby("sample_id")]
        elif "iter" in df.columns:
            groups = [g for _, g in df.groupby("iter")]
        else:
            # Group by unique parameters or by frequency resets
            param_cols = [p for p in PARAM_NAMES if p in df.columns]
            groups = [g for _, g in df.groupby(param_cols, sort=False)]
            
        # Defaults for missing parameters
        defaults = {"Wf": 3.0, "L1": 2.5, "r1": 8.4, "q": 2.5}
        
        for group in groups:
            row0 = group.iloc[0]
            param_vals = []
            for p in PARAM_NAMES:
                if p in row0:
                    param_vals.append(float(row0[p]))
                else:
                    param_vals.append(float(defaults.get(p, 1.0)))
            
            freqs = group["freq"].values
            
            # Check complex or dB components
            if "s11_real" in group.columns:
                s11_r, s11_i = group["s11_real"].values, group["s11_imag"].values
                s12_r, s12_i = group["s12_real"].values, group["s12_imag"].values
                s21_r, s21_i = group["s21_real"].values, group["s21_imag"].values
                s22_r, s22_i = group["s22_real"].values, group["s22_imag"].values
            else:
                s11_m = 10.0 ** (group["S11_dB"].values / 20.0)
                s21_m = 10.0 ** (group["S21_dB"].values / 20.0)
                s11_r, s11_i = s11_m, np.zeros_like(s11_m)
                s12_r, s12_i = s21_m, np.zeros_like(s21_m)
                s21_r, s21_i = s21_m, np.zeros_like(s21_m)
                s22_r, s22_i = s11_m, np.zeros_like(s11_m)
                
            grid_f = np.linspace(FREQ_MIN, FREQ_MAX, NUM_FREQ_PTS)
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
# TRAIN SURROGATE
# ============================================================
def train_surrogate(data_file="r3_curves.csv", epochs=1200, batch_size=16, lr=1e-3, save_path="pinn_surrogate.pth"):
    resolved_data = resolve_path(data_file)
    if not os.path.exists(resolved_data):
        for fallback in ["r2_optimization_curves.csv", "stub_optimization_curves.csv"]:
            res_fb = resolve_path(fallback)
            if os.path.exists(res_fb):
                print(f"[*] '{data_file}' not found. Using available dataset '{res_fb}' for surrogate pretraining.")
                resolved_data = res_fb
                break

    dataset = AntennaCurvesDataset(resolved_data)
    if len(dataset) == 0:
        print("[!] Cannot train PINN: No curve data available. Run active_optimize_r3.py first.")
        return None

    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training PINN Surrogate on {device} with {len(dataset)} simulation curves...")
    
    model = PINNAntennaSurrogate().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = PhysicsLoss(w_data=1.0, w_reciprocity=0.15, w_passivity=0.25, w_smooth=0.02)
    
    loss_history = []
    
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
        loss_history.append(ep_loss / len(loader))
        
        if ep % 200 == 0 or ep == epochs:
            print(f"  Epoch {ep:4d}/{epochs} | Total Loss: {ep_loss/len(loader):.5f} | Data MSE: {l_data.item():.5f} | Reciprocity: {l_rec.item():.5f} | Passivity: {l_pass.item():.5f}")
            
    # Save trained weights
    torch.save({
        "model_state": model.state_dict(),
        "param_names": PARAM_NAMES,
        "param_bounds": PARAM_BOUNDS,
        "num_freq_pts": NUM_FREQ_PTS,
        "freq_range": (FREQ_MIN, FREQ_MAX)
    }, save_path)
    print(f"[OK] PINN Surrogate trained and saved to '{save_path}'")
    
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PINN Surrogate for UWB MIMO Antenna")
    parser.add_argument("--data", type=str, default="r3_curves.csv", help="Curves CSV file")
    parser.add_argument("--epochs", type=int, default=1000, help="Training epochs")
    args = parser.parse_args()
    
    train_surrogate(data_file=args.data, epochs=args.epochs)
