# End-to-End Architecture & Step-by-Step Guide: Tolerance-Aware Robust RL UWB MIMO Antenna Framework

**Base Reference:** Saha, Moyra, and Murmu, *"Isolation Improvement of an UWB MIMO Antenna"*, IEEE NCC 2026  
**Project Workspace:** `c:\Users\yaswa\d_drive\PROJECTS\minor3`  
**Scope:** Active Learning (LHS + GP/EI) $\to$ 64-Curve Physics-Informed Neural Network (PINN) $\to$ Domain-Randomized Robust Actor-Critic RL $\to$ Active Closure $\to$ Full-Wave Ansys HFSS Nominal, $\pm 2\sigma$ Corner & Far-Field Verification

---

## 1. End-to-End Architectural Flowchart

```mermaid
flowchart TD
    subgraph S0["Phase 0: Base Antenna and Parametric Formulation"]
        P0["Base Design: Saha et al. IEEE NCC 2026\nDual Circular Monopoles + Triangular Flag Stubs"]
        P1["9D Continuous Geometry Space in mm\nW2, W3, L4, L6, d, q, Wf, L1, r1"]
        P2["Ansys HFSS Full-Wave 3D FEM Model\nProject2.aedt - HFSSDesign2 - 1 to 14 GHz Sweep"]
        P0 --> P1
        P1 --> P2
    end

    subgraph S1["Phase 1: Sample-Efficient Active Learning"]
        A1["Latin Hypercube Sampling\n8 Initial Space-Filling Designs"]
        A2["Gaussian Process Surrogate\nMatern + Constant + White Kernel"]
        A3["Expected Improvement Acquisition\nSelect Batch of 2 Candidates"]
        A4["Extract 2x2 S-Matrix and 7 MIMO Metrics\nr3_curves.csv 12 + Earlier Sweeps 46 = 58 Curves"]
        A1 --> A2
        A2 --> A3
        A3 --> P2
        P2 --> A4
        A4 --> A2
    end

    subgraph S2["Phase 2: Physics-Informed Neural Network Surrogate"]
        B1["AntennaCurvesDataset Multi-Source Deduplicated\n64 Unique HFSS Curves after Active Closure"]
        B2["Residual Dense Trunk: 9-128-256-256-512\nLayerNorm + SiLU + Skip Connection"]
        B3["1D Deconvolution Head: ConvTranspose1d\nOutputs Re/Im S-Matrix across 101 pts in 3.1-10.6 GHz"]
        B4["PhysicsLoss Regularizer\nData MSE + Reciprocity + Passivity + Smoothness"]
        B5["80/20 Holdout Validation and Full Refit\npinn_surrogate.pth - sub-ms batch inference"]
        B1 --> B2
        B2 --> B3
        B3 --> B4
        B4 --> B5
    end

    subgraph S3["Phase 3: Nominal RL Baseline"]
        C1["AntennaDesignEnv - 16D State to 9D Action\nrl_antenna_env.py"]
        C2["A2C ActorCritic and ParetoArchive\ntrain_rl_agent.py"]
        C3["Nominal RL Champion: d = 20.00 mm\nHFSS: S11 = -8.80 dB, S21 = -18.44 dB - 0/2 Corners Pass"]
        C1 --> C2
        C2 --> C3
    end

    subgraph S4["Phase 4: Tolerance-Aware Robust RL and Active Closure"]
        D1["ManufacturingToleranceEngine\nIPC Class 2 Sigmas 0.05/0.06 mm + QC Limits"]
        D2["RobustAntennaDesignEnv - 18D State\nBatch Nominal + K=16 Perturbations per Step"]
        D3["Robust Reward Function\nMean Score - Variance Penalty + Yield Incentive"]
        D4["RobustActorCritic and RobustParetoArchive\n512-Sample Pareto Re-Verification"]
        D5["Round-1 HFSS + 4 Corner Solves\nCaptured 7.49 GHz S21 Peak - Fed to PINN 59 to 64 Curves"]
        D6["Round-2 Robust-RL Champion: d = 17.72 mm\nrobust_champion_design.json"]
        D1 --> D2
        D2 --> D3
        D3 --> D4
        D4 --> D5
        D5 -. "Active-Learning Closure" .-> B1
        D4 --> D6
    end

    subgraph S5["Phase 5: Full-Wave HFSS, Radiation and Monte Carlo Verification"]
        E1["verify_robust_hfss.py Nominal and 2-Sigma Corners\nS11 = -9.74 dB, S21 = -19.71 dB, 2/2 Corners Pass"]
        E2["HFSS Far-Field RadSweep on Sphere_3D 3.5-10.5 GHz\nPeak Gain: 2.94-5.91 dBi, Rad Eff: 92.4-98.1%"]
        E3["1,000-Sample Monte Carlo Yield Benchmark\nBase: 0.0%, Nominal RL: 0.0%, Robust-RL: 99.6%"]
        E4["Publication Figures and IEEE Table II Extension\nfig1..fig5 + yield_comparison_master + ieee_paper_comparison_table"]
    end

    A4 --> B1
    B5 --> C1
    B5 --> D2
    C3 --> E1
    D6 --> E1
    D6 --> E2
    D6 --> E3
    E1 --> E4
    E2 --> E4
    E3 --> E4
```

---

## 2. PINN Surrogate & Robust RL Internal Workflows

### 2.1 Physics-Informed Neural Network Architecture (`Code/train_pinn.py`)

```mermaid
flowchart LR
    P["Input Geometry p\n9D Normalized in -1 to 1"] --> F1["Linear 9 to 128\nLayerNorm + SiLU"]
    F1 --> F2["Linear 128 to 256\nLayerNorm + SiLU"]
    F2 --> F3["Linear 256 to 256\nLayerNorm + SiLU"]
    F3 --> ADD["Residual Add"]
    F2 --> ADD
    ADD --> F4["Linear 256 to 512\nLayerNorm + SiLU"]
    F4 --> EXP["Linear 512 to 1024\nReshape 64x16"]
    EXP --> CT1["ConvTranspose1d 64 to 32\nSiLU"]
    CT1 --> CT2["ConvTranspose1d 32 to 16\nSiLU"]
    CT2 --> CT3["ConvTranspose1d 16 to 8"]
    CT3 --> POOL["AdaptiveAvgPool1d 101"]
    POOL --> OUT["8 x 101 Complex S-Matrix\nRe/Im of S11, S12, S21, S22"]
```

### 2.2 Robust RL Step Evaluation (`Code/robust_antenna_env.py`)

```mermaid
sequenceDiagram
    participant Agent as RobustActorCritic (18D to 9D)
    participant Env as RobustAntennaDesignEnv
    participant Tol as ManufacturingToleranceEngine
    participant PINN as PINN Surrogate (GPU)

    Agent->>Env: Action a_t in [-1, 1]^9
    Env->>Env: Update p_nom = clip(p_t + 0.06 * a_t, -1, 1)
    Env->>Tol: sample_normalized_perturbations(p_nom, K=16)
    Tol-->>Env: 16 IPC Class-2 Perturbed Variants
    Env->>PINN: Single Batch Forward Pass (17 x 9)
    PINN-->>Env: Complex S-Matrices (17 x 8 x 101)
    Env->>Env: Compute 7 MIMO Metrics for all 17 Boards
    Env->>Tol: compute_yield_from_batch(16 perturbed boards)
    Tol-->>Env: Yield_16 (%) + Breakdown
    Env->>Env: R_robust = MeanScore - 0.6*StdScore + 15.0*(Yield/100) - act_reg
    Env-->>Agent: 18D Observation (9 Params + 7 Metrics + Yield + Sensitivity), R_robust
```

---

## 3. Step-by-Step Explanation

### Phase 0: Physical Problem & Parametrization
* **Base Paper:** [Isolation_Improvement_of_an_UWB_MIMO_Antenna (1).pdf](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Isolation_Improvement_of_an_UWB_MIMO_Antenna%20(1).pdf) (Saha et al., IEEE NCC 2026).
* **Antenna Structure:** Two circular monopole UWB radiators on $1.6\text{ mm}$ FR-4 ($\varepsilon_r = 4.4$) with partial ground and two triangular flag-shaped decoupling stubs (`W2`, `W3`, `L4`, `L6`, `d`, `q`, `Wf`, `L1`, `r1`).
* **Parameter Bounds (`PARAM_BOUNDS` in `Code/train_pinn.py`):**
  * `W2`: $[0.8, 2.5]\text{ mm}$ (stub stem width)
  * `W3`: $[8.0, 16.0]\text{ mm}$ (flag triangle width)
  * `L4`: $[25.0, 38.0]\text{ mm}$ (stub vertical length)
  * `L6`: $[0.3, 2.0]\text{ mm}$ (flag tip extension)
  * `d`: $[15.0, 25.0]\text{ mm}$ (inter-element spacing)
  * `q`: $[1.0, 5.0]\text{ mm}$ (patch-to-stub gap)
  * `Wf`: $[2.0, 4.0]\text{ mm}$ (feedline width)
  * `L1`: $[1.5, 3.5]\text{ mm}$ (feed cutout height)
  * `r1`: $[7.0, 9.5]\text{ mm}$ (monopole radius)
* **Core Engineering Gap:** The base paper notes in Section II / Fig. 6 that fabrication tolerances degraded measured return loss. Re-simulating the baseline parameters (`W2=1.5, W3=12.4, L4=32.6, L6=1.0, d=20.0, q=2.5, Wf=3.0, L1=2.5, r1=8.4 mm`) in `Project2.aedt` gives `worst S11 = -6.92 dB` and `worst S21 = -19.67 dB` over `3.1–10.6 GHz`.

---

### Phase 1: Sample-Efficient Active Learning ([active_optimize_r3.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/active_optimize_r3.py))
1. **Latin Hypercube Sampling (LHS):** Generates `INITIAL_SAMPLES = 8` space-filling geometries in the 9D design space and runs full-wave FEM solves in Ansys HFSS (`Setup1 : Sweep`, 550 frequency points over `1–14 GHz`) via PyAEDT.
2. **Gaussian Process (GP) Surrogate:** Fits a `GaussianProcessRegressor` (`Matern` + `ConstantKernel` + `WhiteKernel`) to predict both mean performance and uncertainty.
3. **Expected Improvement (EI) Acquisition:** Selects `BATCH_SIZE = 2` candidate geometries per active iteration to balance exploration and exploitation, saving [r3_data.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/r3_data.csv) and [r3_curves.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/r3_curves.csv) (12 simulations).
4. **Prior Sweep Aggregation:** Combined with earlier parametric sweeps ([stub_optimization_curves.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/stub_optimization_curves.csv), [uwb_mimo_sweep_data.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/uwb_mimo_sweep_data.csv), [r2_optimization_curves.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/r2_optimization_curves.csv)), this yields 58 unique HFSS curves before RL confirmation.

---

### Phase 2: Physics-Informed Neural Network Surrogate ([train_pinn.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_pinn.py))
1. **Multi-Source Dataset (`AntennaCurvesDataset`):** Loads, deduplicates by 9D geometry, fills baseline/optimal defaults for partial sweeps, and interpolates onto a uniform `101`-point frequency grid over `3.1–10.6 GHz`.
2. **Neural Backbone (`PINNAntennaSurrogate`):** A 4-layer residual MLP (`9 -> 128 -> 256 -> 256 -> 512` with `LayerNorm` + `SiLU`) paired with a 3-stage `ConvTranspose1d` decoder + `AdaptiveAvgPool1d(101)` producing 8 channels (`Re/Im` for $S_{11}, S_{12}, S_{21}, S_{22}$).
3. **Physics-Informed Loss (`PhysicsLoss`):**
   $$\mathcal{L} = w_{\text{data}}\mathcal{L}_{\text{MSE}} + w_{\text{rec}}\|S_{12}-S_{21}\|_2^2 + w_{\text{pass}}\mathcal{L}_{\text{passivity}} + w_{\text{smooth}}\mathcal{L}_{\text{TV}}$$
   where passivity penalizes $\text{ReLU}(|S_{11}|^2 + |S_{21}|^2 - 1)^2$ and symmetric port 2 energy violations.
4. **80/20 Holdout Validation & Refit:** On the final 64-curve pool (`51 train / 13 unseen test`), holdout validation achieved ([pinn_validation_metrics.json](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/pinn_validation_metrics.json), [surrogate_validation.png](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/surrogate_validation.png)):
   * `S11 MAE = 2.33 dB` (`RMSE = 3.80 dB`), `Worst-S11 MAE = 0.95 dB`
   * `S21 MAE = 2.48 dB` (`RMSE = 4.03 dB`), `Worst-S21 MAE = 0.88 dB`
   * `Passivity Compliance = 100.0%`
   The deployment surrogate is then refit on all 64 unique curves and saved to [pinn_surrogate.pth](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/pinn_surrogate.pth).

---

### Phase 3: Nominal RL Baseline & Fragility Finding ([rl_antenna_env.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/rl_antenna_env.py), [train_rl_agent.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_rl_agent.py), [verify_optimal_in_hfss.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/verify_optimal_in_hfss.py))
1. **Nominal Environment (`AntennaDesignEnv`):** Exposes a 16D state (9 normalized dimensions + 7 MIMO metrics) and takes 9D continuous actions without modeling manufacturing uncertainty.
2. **A2C Policy (`ActorCritic`) + `ParetoArchive`:** Discovers a single-point nominal design (`d = 20.00 mm`) saved to [rl_pareto_designs.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/rl_pareto_designs.csv).
3. **HFSS Confirmation ([hfss_optimal_confirmed_curves.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/hfss_optimal_confirmed_curves.csv)):** Live HFSS yields `worst S11 = -8.80 dB`, `worst S21 = -18.44 dB`, `worst ECC = 0.0060`, `worst TARC = -6.63 dB`, `worst CCL = 0.483 bps/Hz`. Under IPC tolerances and strict QC (`S11 <= -9.0 dB`, `S21 <= -19.0 dB`), this design has `0.0%` Monte Carlo yield and fails both HFSS $\pm 2\sigma$ corners (`0/2`).

---

### Phase 4: Tolerance-Aware Robust RL & Active Closure
1. **Manufacturing Tolerance Engine ([tolerance_engine.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/tolerance_engine.py)):**
   * Applies IPC-A-600 Class 2 Gaussian tolerances: $\sigma = 0.05\text{ mm}$ on copper widths (`W2, W3, L6, Wf`) and $\sigma = 0.06\text{ mm}$ on lengths, gaps, and radii (`L4, d, q, L1, r1`).
   * Enforces wideband QC (`DEFAULT_QC_CRITERIA`): $S_{11} \le -9.0\text{ dB}$, $S_{21} \le -19.0\text{ dB}$, $\text{ECC} \le 0.05$, $\text{TARC} \le -6.0\text{ dB}$, $\text{CCL} \le 0.45\text{ bps/Hz}$.
2. **Stochastic Robust Environment ([robust_antenna_env.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/robust_antenna_env.py)):**
   * Expands state to **18D** (9 params + 7 nominal metrics + empirical batch yield + tolerance score standard deviation).
   * At every RL step, samples $K=16$ perturbed variants and evaluates all 17 designs (nominal + 16 perturbed) in one batched GPU forward pass (`< 0.5 ms`).
   * Optimizes $R_{\text{robust}} = 0.5\,S_{\text{nom}} + 0.5\,\bar{S}_{\text{pert}} - 0.6\,\sigma_{\text{pert}} + 15.0\,(\widehat{\text{Yield}}_K/100) - 0.01\|\Delta \mathbf{a}\|^2$, steering the policy away from sharp ridges into wide, flat basins.
3. **Robust Policy & Active Closure ([train_robust_rl.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_robust_rl.py)):**
   * **Round 1 $\to$ Round 2 Feedback:** Round-1 HFSS verification exposed an unmodeled $S_{21}$ peak at `7.49 GHz` (`-18.31 dB`). Feeding the 5 new Round-1 HFSS curves (`hfss_robust_r1_curves.csv` + 4 corner curves in `hfss_corner_verification_curves.csv`) back into `train_pinn.py` (`59 -> 64` HFSS curves) eliminated the blind spot.
   * **Round-2 Convergence:** Deterministic policy yield rolled out from the Base Paper climbed from `0.0%` to `100.0%` ([robust_rl_training_curves.png](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/robust_rl_training_curves.png)). All Pareto solutions in `RobustParetoArchive` were re-verified over 512 Monte Carlo samples, yielding the compact Round-2 Champion (`W2=2.238`, `W3=10.226`, `L4=34.576`, `L6=0.539`, `d=17.724`, `q=2.883`, `Wf=2.609`, `L1=2.696`, `r1=8.127 mm`) saved in [robust_champion_design.json](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/robust_champion_design.json).

---

### Phase 5: Full-Wave HFSS, Far-Field Radiation & Statistical Verification
1. **HFSS Nominal + $\pm 2\sigma$ Corner Proof ([verify_robust_hfss.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/verify_robust_hfss.py)):**
   * **Nominal Round-2 Champion (`204.1 s`):** `S11 = -9.74 dB`, `S21 = -19.71 dB`, `ECC = 0.0022`, `DG = 10.0000 dB`, `TARC = -8.57 dB`, `CCL = 0.302 bps/Hz`, `-10 dB BW = 7.46 GHz` (**All QC Pass**).
   * **Worst-Case $\pm 2\sigma$ Corners (`W2, L1, r1, L6`):** `Corner 1` (`222.3 s`) achieved `S11 = -9.34 dB, S21 = -19.59 dB` (**Pass**); `Corner 2` (`190.3 s`) achieved `S11 = -9.36 dB, S21 = -20.34 dB` (**Pass**). Both Nominal RL corners failed QC ([hfss_corner_verification_plot.png](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/hfss_corner_verification_plot.png)).
2. **Far-Field Radiation Verification (`RadSweep` over `Sphere_3D`, `3.5–10.5 GHz`):**
   * **Peak Gain:** `2.94 dBi` to `5.91 dBi`; **Peak Realized Gain:** `2.79 dBi` to `5.89 dBi`
   * **Radiation Efficiency:** `92.4%` to `98.1%`; **Total Efficiency:** `84.4%` to `95.1%` ([hfss_robust_radiation.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/hfss_robust_radiation.csv), [hfss_robust_radiation_plot.png](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/hfss_robust_radiation_plot.png)).
3. **1,000-Sample Monte Carlo & Publication Analytics ([benchmark_yield_analysis.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/benchmark_yield_analysis.py), [generate_robust_publication_figures.py](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/generate_robust_publication_figures.py)):**
   * Manufacturing yield across 1,000 identical IPC Class-2 perturbations: **Base Paper = `0.0%`**, **Nominal RL = `0.0%`**, **Robust-RL R2 = `99.6%` (`996 / 1,000`)** ([yield_benchmark_report.csv](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/yield_benchmark_report.csv), [yield_comparison_master.png](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/yield_comparison_master.png)).
   * Generated 5 specialized publication figures (`fig1_robust_landscape_basin.png` through `fig5_robust_pareto_manifold.png`) and the unified IEEE comparison table ([ieee_paper_comparison_table.md](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/ieee_paper_comparison_table.md)).

---

## 4. Complete Module & Artifact Reference

| Phase | Script / Module | Role | Key Outputs |
| :---: | :--- | :--- | :--- |
| **Phase 1** | [`Code/active_optimize_r3.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/active_optimize_r3.py) | LHS + GP + EI active sampling in HFSS | `r3_data.csv`, `r3_curves.csv`, `r3_progress.png` |
| **Phase 2** | [`Code/train_pinn.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_pinn.py) | 64-curve PINN training + 80/20 holdout eval | `pinn_surrogate.pth`, `pinn_validation_metrics.json`, `surrogate_validation.png` |
| **Phase 3** | [`Code/rl_antenna_env.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/rl_antenna_env.py)<br>[`Code/train_rl_agent.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_rl_agent.py)<br>[`Code/verify_optimal_in_hfss.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/verify_optimal_in_hfss.py) | Nominal 16D RL baseline & HFSS verification | `rl_policy.pth`, `rl_pareto_designs.csv`, `hfss_optimal_confirmed_curves.csv` |
| **Phase 4** | [`Code/tolerance_engine.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/tolerance_engine.py)<br>[`Code/robust_antenna_env.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/robust_antenna_env.py)<br>[`Code/train_robust_rl.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_robust_rl.py) | IPC Class-2 noise engine, 18D Robust RL & 512-sample verification | `robust_rl_policy.pth`, `robust_champion_design.json`, `robust_pareto_designs.csv`, `robust_rl_training_curves.png` |
| **Phase 5** | [`Code/verify_robust_hfss.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/verify_robust_hfss.py)<br>[`Code/benchmark_yield_analysis.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/benchmark_yield_analysis.py)<br>[`Code/generate_robust_publication_figures.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/generate_robust_publication_figures.py) | Live HFSS Nominal/Corner/Radiation checks, 1,000-board MC yield & IEEE charts | `hfss_robust_champion_curves.csv`, `hfss_corner_verification_summary.csv`, `hfss_robust_radiation.csv`, `yield_comparison_master.png`, `fig1`–`fig5`, `ieee_paper_comparison_table.md` |
