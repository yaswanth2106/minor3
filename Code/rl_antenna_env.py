"""
Surrogate-Accelerated RL Environment for UWB MIMO Antenna Design
================================================================
Wraps the PINN surrogate model as an interactive Reinforcement Learning
environment for continuous parameter exploration and multi-objective optimization.

Key Features:
  - Evaluation time: < 0.2 ms per step (enables 100,000+ episode exploration)
  - 9-dimensional continuous action & observation space
  - 7 MIMO metrics evaluated on the fly
  - Multi-objective reward balancing isolation, matching, ECC, and bandwidth
"""

import os
import numpy as np
import torch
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

# Baseline design dimensions
BASELINE = {
    "W2": 1.5, "W3": 12.4, "L4": 32.6, "L6": 1.0,
    "d": 20.0, "q": 2.5, "Wf": 3.0, "L1": 2.5, "r1": 8.4,
}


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


class AntennaDesignEnv:
    """
    Continuous Multi-Objective Antenna Design Environment.
    
    Observation space:
      - 9 normalized geometric parameters [-1, 1]
      - 7 current MIMO metric values normalized
      Total obs dim: 16
      
    Action space:
      - 9 continuous delta adjustments in [-1, 1] mapped to max step size (e.g., ±0.05 normalized)
    """
    def __init__(self, model_path="pinn_surrogate.pth", max_steps=25, step_scale=0.08, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_steps = max_steps
        self.step_scale = step_scale
        self.freq_grid = np.linspace(FREQ_MIN, FREQ_MAX, NUM_FREQ_PTS)
        
        # Load PINN surrogate model
        self.surrogate = PINNAntennaSurrogate().to(self.device)
        model_file = resolve_path(model_path)
        if os.path.exists(model_file):
            checkpoint = torch.load(model_file, map_location=self.device, weights_only=False)
            self.surrogate.load_state_dict(checkpoint["model_state"])
            self.surrogate.eval()
            print(f"[*] AntennaDesignEnv: Loaded surrogate from '{model_file}'")
        else:
            print(f"[!] Warning: '{model_path}' not found. Using initialized surrogate.")
            self.surrogate.eval()
            
        self.num_params = len(PARAM_NAMES)
        self.current_norm_params = np.zeros(self.num_params, dtype=np.float32)
        self.current_metrics = {}
        self.step_count = 0
        self.prev_score = -1e5
        
        # Baseline reference metrics
        base_arr = np.array([[BASELINE[p] for p in PARAM_NAMES]], dtype=np.float32)
        base_metrics, _, _ = self._evaluate_norm_params(normalize_params(base_arr)[0])
        self.baseline_metrics = base_metrics

    def _evaluate_norm_params(self, norm_p):
        """Predict complex S-matrix and compute all 7 metrics with surrogate."""
        p_tensor = torch.from_numpy(norm_p).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self.surrogate(p_tensor).cpu().numpy()[0] # (8, NUM_FREQ_PTS)
            
        s11_c = pred[0] + 1j * pred[1]
        s12_c = pred[2] + 1j * pred[3]
        s21_c = pred[4] + 1j * pred[5]
        s22_c = pred[6] + 1j * pred[7]
        
        metrics = compute_mimo_metrics_np(self.freq_grid, s11_c, s12_c, s21_c, s22_c)
        return metrics, s11_c, s21_c

    def _compute_reward(self, metrics, delta_action):
        """
        Multi-objective composite reward function.
        Maximizes isolation (min worst S21) while satisfying S11 < -10 dB, ECC < 0.5, TARC < -10 dB.
        """
        worst_s21 = metrics["worst_s21"]
        worst_s11 = metrics["worst_s11"]
        worst_ecc = metrics["worst_ecc"]
        worst_tarc = metrics["worst_tarc"]
        worst_ccl = metrics["worst_ccl"]
        bandwidth = metrics["bandwidth"]
        
        # Target thresholds
        s11_pen = max(0.0, worst_s11 - (-10.0))
        ecc_pen = max(0.0, worst_ecc - 0.1)
        tarc_pen = max(0.0, worst_tarc - (-10.0))
        ccl_pen = max(0.0, worst_ccl - 0.4)
        
        # Composite score (higher is better)
        # Isolation: -worst_s21 (e.g. -(-25 dB) = +25)
        score = (
            -1.0 * worst_s21
            - 8.0 * s11_pen
            - 50.0 * ecc_pen
            - 3.0 * tarc_pen
            - 5.0 * ccl_pen
            + 0.6 * bandwidth
        )
        
        # Action magnitude penalty for smooth convergence
        act_reg = -0.01 * np.sum(np.square(delta_action))
        
        reward = score + act_reg
        return reward, score

    def _get_obs(self):
        """Construct state observation vector."""
        m = self.current_metrics
        # Normalize metrics to reasonable numerical ranges for RL stability
        m_vec = np.array([
            (m.get("worst_s11", -10.0) + 10.0) / 10.0,
            (m.get("worst_s21", -20.0) + 20.0) / 10.0,
            m.get("worst_ecc", 0.05) / 0.5,
            (m.get("min_dg", 9.9) - 9.0),
            (m.get("worst_tarc", -10.0) + 10.0) / 10.0,
            m.get("worst_ccl", 0.2) / 0.4,
            m.get("bandwidth", 7.5) / 7.5
        ], dtype=np.float32)
        
        obs = np.concatenate([self.current_norm_params, m_vec])
        return obs

    def reset(self, random_init=True):
        """Reset environment to baseline or random valid geometry."""
        self.step_count = 0
        if random_init:
            # Sample around baseline with noise
            noise = np.random.uniform(-0.3, 0.3, size=self.num_params).astype(np.float32)
            base_norm = normalize_params(np.array([[BASELINE[p] for p in PARAM_NAMES]]))[0]
            self.current_norm_params = np.clip(base_norm + noise, -1.0, 1.0)
        else:
            base_norm = normalize_params(np.array([[BASELINE[p] for p in PARAM_NAMES]]))[0]
            self.current_norm_params = base_norm.copy()
            
        self.current_metrics, _, _ = self._evaluate_norm_params(self.current_norm_params)
        _, self.prev_score = self._compute_reward(self.current_metrics, np.zeros(self.num_params))
        
        return self._get_obs()

    def step(self, action):
        """
        Execute one action step in the design parameter space.
        action: np.ndarray in [-1, 1] of shape (9,)
        """
        self.step_count += 1
        
        # Apply scaled continuous delta
        delta = np.clip(action, -1.0, 1.0) * self.step_scale
        self.current_norm_params = np.clip(self.current_norm_params + delta, -1.0, 1.0)
        
        # Evaluate design
        self.current_metrics, _, _ = self._evaluate_norm_params(self.current_norm_params)
        reward, score = self._compute_reward(self.current_metrics, delta)
        
        done = self.step_count >= self.max_steps
        
        # Info dictionary
        physical_params = denormalize_params(self.current_norm_params)
        info = {
            "score": score,
            "metrics": self.current_metrics,
            "params": {PARAM_NAMES[i]: float(physical_params[i]) for i in range(self.num_params)},
            "norm_params": self.current_norm_params.copy()
        }
        
        return self._get_obs(), reward, done, info
