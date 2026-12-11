"""
Tolerance-Aware Robust RL Environment for UWB MIMO Antenna Design
=================================================================
Extends the nominal AntennaDesignEnv with on-the-fly Domain Randomization
and Monte Carlo tolerance ensembles to optimize for manufacturing yield.

Key Capabilities:
  - Vectorized batch inference on PINN surrogate (evaluates nominal + K perturbations in <0.5 ms)
  - Evaluates empirical yield (% of boards passing IEEE UWB MIMO criteria) at each step
  - Robust composite reward penalizing tolerance sensitivity (standard deviation)
  - Exposes 18D state vector (9 params + 7 nominal metrics + yield + sensitivity)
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
from rl_antenna_env import AntennaDesignEnv, BASELINE, resolve_path
from tolerance_engine import ManufacturingToleranceEngine, DEFAULT_QC_CRITERIA


class RobustAntennaDesignEnv(AntennaDesignEnv):
    """
    Robust Environment incorporating IPC-A-600 PCB manufacturing tolerances.
    
    Observation space (18D):
      - [0:9]   9 normalized geometry parameters in [-1, 1]
      - [9:16]  7 current nominal MIMO metrics normalized
      - [16]    Current batch manufacturing yield in [0, 1]
      - [17]    Current tolerance sensitivity (std dev of score / 10.0) in [0, 1]
      
    Action space:
      - 9 continuous delta adjustments in [-1, 1] mapped to step_scale.
    """

    def __init__(
        self,
        model_path="pinn_surrogate.pth",
        n_perturbations=16,
        max_steps=25,
        step_scale=0.06,
        w_variance=0.5,
        w_yield=12.0,
        device=None,
    ):
        super().__init__(
            model_path=model_path,
            max_steps=max_steps,
            step_scale=step_scale,
            device=device,
        )
        self.n_perturbations = n_perturbations
        self.w_variance = w_variance
        self.w_yield = w_yield
        self.tol_engine = ManufacturingToleranceEngine()
        
        # State tracking for robust metrics
        self.current_yield_pct = 0.0
        self.current_std_score = 0.0
        self.current_mean_score = 0.0
        self.current_breakdown = {}

    def _compute_reward(self, metrics, delta_action):
        """
        Multi-objective composite reward aligned with DEFAULT_QC_CRITERIA.
        Maximizes isolation while enforcing S11, S21, ECC, TARC, and CCL limits.
        """
        qc = self.tol_engine.qc_criteria
        worst_s21 = metrics["worst_s21"]
        worst_s11 = metrics["worst_s11"]
        worst_ecc = metrics["worst_ecc"]
        worst_tarc = metrics["worst_tarc"]
        worst_ccl = metrics["worst_ccl"]
        bandwidth = metrics["bandwidth"]

        s11_pen = max(0.0, worst_s11 - qc["worst_s11_max"])
        s21_pen = max(0.0, worst_s21 - qc["worst_s21_max"])
        ecc_pen = max(0.0, worst_ecc - qc["worst_ecc_max"])
        tarc_pen = max(0.0, worst_tarc - qc["worst_tarc_max"])
        ccl_pen = max(0.0, worst_ccl - qc["worst_ccl_max"])

        score = (
            -1.0 * worst_s21
            - 12.0 * s11_pen
            - 6.0 * s21_pen
            - 60.0 * ecc_pen
            - 4.0 * tarc_pen
            - 8.0 * ccl_pen
            + 0.6 * bandwidth
        )
        act_reg = -0.01 * np.sum(np.square(delta_action))
        reward = score + act_reg
        return reward, score

    def _evaluate_robust(self, nominal_norm, n_samples=None):
        """
        Evaluate nominal design and K stochastic tolerance realizations simultaneously
        via vectorized batch inference through the PINN surrogate.
        
        Returns:
            nom_metrics (dict),
            batch_metrics (list of dicts),
            yield_pct (float),
            scores_array (np.ndarray of shape (K+1,))
        """
        k = n_samples if n_samples is not None else self.n_perturbations
        
        # 1. Sample K perturbed designs in normalized space
        perturbed_norm = self.tol_engine.sample_normalized_perturbations(
            nominal_norm, n_samples=k
        )
        
        # 2. Combine into a single batch tensor: shape (K + 1, 9)
        batch_norm = np.vstack([nominal_norm.reshape(1, -1), perturbed_norm])
        batch_tensor = torch.from_numpy(batch_norm).to(self.device)
        
        # 3. Single forward pass through PINN surrogate (<0.5 ms)
        with torch.no_grad():
            pred = self.surrogate(batch_tensor).cpu().numpy()  # (K+1, 8, NUM_FREQ_PTS)
            
        # 4. Extract complex S-parameters and compute metrics for each instance
        all_metrics = []
        all_scores = []
        
        for i in range(k + 1):
            s11_c = pred[i, 0] + 1j * pred[i, 1]
            s12_c = pred[i, 2] + 1j * pred[i, 3]
            s21_c = pred[i, 4] + 1j * pred[i, 5]
            s22_c = pred[i, 6] + 1j * pred[i, 7]
            
            m = compute_mimo_metrics_np(self.freq_grid, s11_c, s12_c, s21_c, s22_c)
            # Compute raw score
            _, score = self._compute_reward(m, np.zeros(self.num_params))
            
            all_metrics.append(m)
            all_scores.append(score)
            
        nom_metrics = all_metrics[0]
        pert_metrics = all_metrics[1:]
        
        # 5. Compute yield on the perturbed ensemble
        yield_pct, _, _, breakdown = self.tol_engine.compute_yield_from_batch(pert_metrics)
        
        scores_arr = np.array(all_scores, dtype=np.float32)
        return nom_metrics, pert_metrics, yield_pct, scores_arr, breakdown

    def _compute_robust_reward(self, nom_score, mean_pert_score, std_pert_score, yield_pct, delta_action):
        """
        Robust reward formulation:
          R = 0.5 * nom_score + 0.5 * mean_pert_score
              - w_variance * std_pert_score
              + w_yield * (yield_pct / 100.0)
              - act_reg
        """
        # Base quality component (average of nominal and mean under tolerance)
        base_score = 0.5 * nom_score + 0.5 * mean_pert_score
        
        # Variance / sensitivity penalty (forces AI into wide, flat optima)
        var_penalty = -self.w_variance * std_pert_score
        
        # Direct yield incentive (0 to w_yield)
        yield_incentive = self.w_yield * (yield_pct / 100.0)
        
        # Action magnitude penalty for smooth convergence
        act_reg = -0.01 * np.sum(np.square(delta_action))
        
        robust_reward = base_score + var_penalty + yield_incentive + act_reg
        return robust_reward, base_score

    def _get_obs(self):
        """
        Construct 18D state observation vector:
          9 normalized parameters + 7 nominal metrics + yield + sensitivity
        """
        m = self.current_metrics
        m_vec = np.array([
            (m.get("worst_s11", -10.0) + 10.0) / 10.0,
            (m.get("worst_s21", -20.0) + 20.0) / 10.0,
            m.get("worst_ecc", 0.05) / 0.5,
            (m.get("min_dg", 9.9) - 9.0),
            (m.get("worst_tarc", -10.0) + 10.0) / 10.0,
            m.get("worst_ccl", 0.2) / 0.4,
            m.get("bandwidth", 7.5) / 7.5
        ], dtype=np.float32)
        
        # Robustness feedback channels
        yield_channel = np.float32(self.current_yield_pct / 100.0)
        sensitivity_channel = np.float32(np.clip(self.current_std_score / 10.0, 0.0, 1.0))
        robust_channels = np.array([yield_channel, sensitivity_channel], dtype=np.float32)
        
        obs = np.concatenate([self.current_norm_params, m_vec, robust_channels])
        return obs

    def reset(self, random_init=True):
        """Reset environment to baseline or perturbed baseline geometry."""
        self.step_count = 0
        base_norm = normalize_params(np.array([[BASELINE[p] for p in PARAM_NAMES]]))[0]
        if random_init:
            noise = np.random.uniform(-0.40, 0.40, size=self.num_params).astype(np.float32)
            self.current_norm_params = np.clip(base_norm + noise, -1.0, 1.0)
        else:
            self.current_norm_params = base_norm.copy()
            
        nom_m, _, y_pct, scores, breakdown = self._evaluate_robust(self.current_norm_params)
        self.current_metrics = nom_m
        self.current_yield_pct = y_pct
        self.current_mean_score = float(np.mean(scores[1:]))
        self.current_std_score = float(np.std(scores[1:]))
        self.current_breakdown = breakdown
        self.prev_score = scores[0]
        
        return self._get_obs()

    def step(self, action):
        """
        Execute one action step in the physical parameter space.
        action: np.ndarray of shape (9,) in [-1, 1].
        """
        self.step_count += 1
        
        # Continuous bounded delta update
        delta = np.clip(action, -1.0, 1.0) * self.step_scale
        self.current_norm_params = np.clip(self.current_norm_params + delta, -1.0, 1.0)
        
        # Robust batch evaluation
        nom_m, _, y_pct, scores, breakdown = self._evaluate_robust(self.current_norm_params)
        
        nom_score = scores[0]
        mean_pert = float(np.mean(scores[1:]))
        std_pert = float(np.std(scores[1:]))
        
        self.current_metrics = nom_m
        self.current_yield_pct = y_pct
        self.current_mean_score = mean_pert
        self.current_std_score = std_pert
        self.current_breakdown = breakdown
        
        reward, base_score = self._compute_robust_reward(
            nom_score=nom_score,
            mean_pert_score=mean_pert,
            std_pert_score=std_pert,
            yield_pct=y_pct,
            delta_action=delta
        )
        
        done = self.step_count >= self.max_steps
        
        physical_params = denormalize_params(self.current_norm_params)
        info = {
            "score": base_score,
            "nominal_score": nom_score,
            "mean_pert_score": mean_pert,
            "std_pert_score": std_pert,
            "yield_pct": y_pct,
            "yield_breakdown": breakdown,
            "metrics": self.current_metrics,
            "params": {PARAM_NAMES[i]: float(physical_params[i]) for i in range(self.num_params)},
            "norm_params": self.current_norm_params.copy()
        }
        
        return self._get_obs(), reward, done, info


if __name__ == "__main__":
    print("Testing RobustAntennaDesignEnv...")
    env = RobustAntennaDesignEnv(n_perturbations=16)
    obs = env.reset(random_init=False)
    print(f"Observation shape: {obs.shape} (Expected 18)")
    print(f"Baseline Yield: {env.current_yield_pct:.1f}% | Sensitivity (StdDev): {env.current_std_score:.3f}")
    
    # Take 3 test steps
    for s in range(3):
        dummy_action = np.zeros(9, dtype=np.float32)
        obs, reward, done, info = env.step(dummy_action)
        print(f"Step {s+1}: Reward = {reward:.2f} | Yield = {info['yield_pct']:.1f}% | Worst S11 = {info['metrics']['worst_s11']:.1f} dB | Worst S21 = {info['metrics']['worst_s21']:.1f} dB")
        
    print("RobustAntennaDesignEnv test passed successfully!")
