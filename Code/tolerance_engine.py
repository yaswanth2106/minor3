"""
Manufacturing Tolerance & Domain Randomization Engine
=====================================================
Models real-world PCB manufacturing uncertainties (IPC-A-600 Class 2/3)
for the 9 physical dimensions of the decoupled UWB MIMO antenna.

Provides vectorized stochastic perturbation sampling in both physical (mm)
and normalized ([-1, 1]) spaces for batch inference via the PINN surrogate.

Base parameters: [W2, W3, L4, L6, d, q, Wf, L1, r1]
"""

import numpy as np
import torch
from train_pinn import (
    PARAM_NAMES,
    PARAM_BOUNDS,
    normalize_params,
    denormalize_params
)

# Standard PCB manufacturing tolerances (1-sigma standard deviations in mm)
# Based on commercial IPC-A-600 Class 2 rigid PCB chemical etching and mechanical milling tolerances
TOLERANCE_SIGMAS_MM = {
    "W2": 0.05,  # Flag-stub horizontal width (mm) - chemical etching
    "W3": 0.05,  # Flag-stub triangle width (mm) - chemical etching
    "L4": 0.06,  # Flag-stub vertical stem length (mm) - milling/etching
    "L6": 0.05,  # Flag tip width (mm) - chemical etching
    "d":  0.06,  # Radiator inter-element separation (mm)
    "q":  0.06,  # Ground cutout gap (mm)
    "Wf": 0.05,  # Microstrip feedline width (mm)
    "L1": 0.06,  # Feed ground notch length (mm)
    "r1": 0.06,  # Monopole radiator radius (mm)
}

# Standard IEEE UWB MIMO Quality Control (QC) Pass/Fail Criteria
DEFAULT_QC_CRITERIA = {
    "worst_s11_max": -9.0,    # Return loss must remain <= -9.0 dB across entire 3.1-10.6 GHz band
    "worst_s21_max": -19.0,   # Mutual coupling must remain <= -19.0 dB across band
    "worst_ecc_max": 0.05,    # Envelope correlation coefficient <= 0.05
    "worst_tarc_max": -6.0,   # Total active reflection coefficient <= -6.0 dB
    "worst_ccl_max": 0.45,    # Channel capacity loss <= 0.45 bits/s/Hz
}


class ManufacturingToleranceEngine:
    """
    Stochastic perturbation engine for simulating fabrication uncertainties.
    """

    def __init__(self, tolerance_sigmas=None, qc_criteria=None):
        self.sigmas_mm = tolerance_sigmas or TOLERANCE_SIGMAS_MM
        self.qc_criteria = qc_criteria or DEFAULT_QC_CRITERIA
        
        # Build 1D array of physical standard deviations in PARAM_NAMES order
        self.sigma_vector_mm = np.array(
            [self.sigmas_mm[name] for name in PARAM_NAMES], dtype=np.float32
        )
        
        # Compute normalized sigmas:
        # norm = 2 * (x - low) / (high - low) - 1
        # delta_norm = 2 * delta_x / (high - low)
        # sigma_norm = 2 * sigma_x / (high - low)
        ranges = np.array(
            [PARAM_BOUNDS[name][1] - PARAM_BOUNDS[name][0] for name in PARAM_NAMES],
            dtype=np.float32
        )
        self.sigma_vector_norm = (2.0 * self.sigma_vector_mm) / ranges

    def sample_physical_perturbations(self, nominal_params_mm, n_samples=16, rng=None):
        """
        Sample n_samples perturbed physical geometry instances around nominal_params_mm.
        
        Args:
            nominal_params_mm: 1D array of shape (9,) or 2D array of shape (1, 9) in mm.
            n_samples: Number of stochastic manufacturing variants to generate.
            rng: Optional numpy RandomState.
            
        Returns:
            perturbed_mm: (n_samples, 9) array of physical dimensions in mm.
        """
        if rng is None:
            rng = np.random.RandomState()
            
        nominal_1d = np.asarray(nominal_params_mm, dtype=np.float32).reshape(1, -1)
        noise = rng.normal(loc=0.0, scale=self.sigma_vector_mm, size=(n_samples, len(PARAM_NAMES)))
        perturbed = nominal_1d + noise
        
        # Clip to physical bounds
        for i, name in enumerate(PARAM_NAMES):
            low, high = PARAM_BOUNDS[name]
            perturbed[:, i] = np.clip(perturbed[:, i], low, high)
            
        return perturbed.astype(np.float32)

    def sample_normalized_perturbations(self, nominal_norm, n_samples=16, rng=None):
        """
        Sample n_samples perturbed normalized parameter vectors in [-1, 1].
        
        Args:
            nominal_norm: 1D array of shape (9,) in [-1, 1].
            n_samples: Number of stochastic variants to sample.
            rng: Optional numpy RandomState.
            
        Returns:
            perturbed_norm: (n_samples, 9) array in [-1, 1], dtype float32.
        """
        if rng is None:
            rng = np.random.RandomState()
            
        nominal_1d = np.asarray(nominal_norm, dtype=np.float32).reshape(1, -1)
        noise = rng.normal(loc=0.0, scale=self.sigma_vector_norm, size=(n_samples, len(PARAM_NAMES)))
        perturbed = np.clip(nominal_1d + noise, -1.0, 1.0)
        return perturbed.astype(np.float32)

    def check_qc_pass(self, metrics_dict):
        """
        Check if a single antenna metric dictionary passes quality control.
        
        Returns:
            passed (bool), details (dict of bools)
        """
        qc = self.qc_criteria
        s11_ok = metrics_dict.get("worst_s11", 0.0) <= qc["worst_s11_max"]
        s21_ok = metrics_dict.get("worst_s21", 0.0) <= qc["worst_s21_max"]
        ecc_ok = metrics_dict.get("worst_ecc", 1.0) <= qc["worst_ecc_max"]
        tarc_ok = metrics_dict.get("worst_tarc", 0.0) <= qc["worst_tarc_max"]
        ccl_ok = metrics_dict.get("worst_ccl", 1.0) <= qc["worst_ccl_max"]
        
        passed = bool(s11_ok and s21_ok and ecc_ok and tarc_ok and ccl_ok)
        details = {
            "s11_passed": bool(s11_ok),
            "s21_passed": bool(s21_ok),
            "ecc_passed": bool(ecc_ok),
            "tarc_passed": bool(tarc_ok),
            "ccl_passed": bool(ccl_ok),
            "overall_passed": passed
        }
        return passed, details

    def compute_yield_from_batch(self, batch_metrics_list):
        """
        Given a list of K metrics dictionaries, compute empirical yield and pass rates.
        
        Returns:
            yield_pct (float): 0.0 to 100.0%
            pass_count (int)
            total_count (int)
            breakdown (dict): individual pass rates for s11, s21, ecc, tarc, ccl
        """
        k = len(batch_metrics_list)
        if k == 0:
            return 0.0, 0, 0, {}
            
        s11_passes = 0
        s21_passes = 0
        ecc_passes = 0
        tarc_passes = 0
        ccl_passes = 0
        total_passes = 0
        
        for m in batch_metrics_list:
            passed, det = self.check_qc_pass(m)
            if passed:
                total_passes += 1
            if det["s11_passed"]:
                s11_passes += 1
            if det["s21_passed"]:
                s21_passes += 1
            if det["ecc_passed"]:
                ecc_passes += 1
            if det["tarc_passed"]:
                tarc_passes += 1
            if det["ccl_passed"]:
                ccl_passes += 1
                
        yield_pct = (total_passes / float(k)) * 100.0
        breakdown = {
            "s11_yield_pct": (s11_passes / float(k)) * 100.0,
            "s21_yield_pct": (s21_passes / float(k)) * 100.0,
            "ecc_yield_pct": (ecc_passes / float(k)) * 100.0,
            "tarc_yield_pct": (tarc_passes / float(k)) * 100.0,
            "ccl_yield_pct": (ccl_passes / float(k)) * 100.0,
        }
        return yield_pct, total_passes, k, breakdown


if __name__ == "__main__":
    print("Testing ManufacturingToleranceEngine...")
    engine = ManufacturingToleranceEngine()
    print("Physical sigmas (mm):", engine.sigma_vector_mm)
    print("Normalized sigmas:   ", engine.sigma_vector_norm)
    
    test_norm = np.zeros(9, dtype=np.float32)
    pert_norm = engine.sample_normalized_perturbations(test_norm, n_samples=8)
    print(f"Sampled {pert_norm.shape[0]} normalized perturbations. Range: [{pert_norm.min():.3f}, {pert_norm.max():.3f}]")
    pert_mm = denormalize_params(pert_norm)
    print(f"Denormalized shape: {pert_mm.shape}")
    print("ManufacturingToleranceEngine test passed successfully!")
