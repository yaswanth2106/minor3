# Multi-Stage AI-Driven UWB MIMO Antenna Optimization Framework

This document outlines the complete architectural flowchart, mathematical workflows, and subsystem block diagrams for the 5-stage Physics-Informed Reinforcement Learning antenna design framework.

---

## 1. High-Level System Architecture Flowchart

```mermaid
graph TD
    %% Styling
    classDef stage fill:#f8f9fa,stroke:#333,stroke-width:2px;
    classDef hfss fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef ai fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef out fill:#fff3e0,stroke:#f57c00,stroke-width:2px;

    subgraph S1["<b>STAGE 1: Sample-Efficient Active Learning</b>"]
        direction TB
        A1["9D Parameter Space Bounds<br><i>(W2, W3, L4, L6, d, q, Wf, L1, r1)</i>"] --> A2["Space-Filling Latin Hypercube Sampling (LHS)<br><i>(Initial 8 samples)</i>"]
        A2 --> A3["Gaussian Process (GP) Surrogate<br><i>Matern 5/2 Kernel + Expected Improvement (EI)</i>"]
        A3 --> A4{"Convergence /<br>Sample Budget?"}
        A4 -- "No" --> A5["Select Next Batch (EI Acquisition)"]
        A5 --> H1["Ansys HFSS Full-Wave 3D FEM Solver<br><i>(Setup1: 3.1 - 10.6 GHz Sweep)</i>"]:::hfss
        H1 --> A6["Extract Full 2x2 Complex S-Matrix<br><i>(S11, S12, S21, S22 @ 550 freqs)</i>"]
        A6 --> A7["Compute 7 MIMO Metrics & Save<br><i>(r3_data.csv & r3_curves.csv)</i>"]
        A7 --> A3
        A4 -- "Yes (12 Solves)" --> B1
    end

    subgraph S2["<b>STAGE 2: Physics-Informed Neural Network (PINN) Surrogate</b>"]
        direction TB
        B1["Training Dataset<br><i>(r3_curves.csv: 12 complex curves)</i>"] --> B2["Deep Residual Deconv Network<br><i>(4 FC + LayerNorm + SiLU + 3 ConvTranspose1D)</i>"]:::ai
        B2 --> B3["Surrogate Output<br><i>8 Channels: Re/Im for (S11, S12, S21, S22)</i>"]
        
        subgraph Losses["Physics-Informed Loss Formulation"]
            L1["Data MSE Loss: ||S_pred - S_true||²"]
            L2["Reciprocity Loss: ||S12 - S21||² = 0"]
            L3["Passivity Loss: max(0, |S11|² + |S21|² - 1)"]
            L4["Smoothness: Frequency Total Variation"]
        end
        
        B3 --> Losses
        Losses --> B4["Backpropagation on CUDA<br><i>(Adam Optimizer: 1200 epochs, Loss ~ 10⁻⁵)</i>"]
        B4 --> B5["Trained Surrogate Model<br><i>(pinn_surrogate.pth: &lt;1 ms inference)</i>"]:::out
    end

    subgraph S3["<b>STAGE 3: Autonomous Reinforcement Learning Agent</b>"]
        direction TB
        C1["Gym-Like Antenna Design Environment<br><i>(AntennaDesignEnv wrapped around PINN)</i>"] --> C2["State Vector (16D)<br><i>9 Normalized Params + 7 Real-Time MIMO Metrics</i>"]
        C2 --> C3["A2C Actor-Critic Policy Network<br><i>Shared Trunk (128-dim) + Actor & Critic Heads</i>"]:::ai
        C3 --> C4["Continuous Action (9D): Δp ∈ [-1, 1]<br><i>Parametric Shift mapped to step size</i>"]
        C4 --> C1
        C1 --> C5["Composite Multi-Objective Reward R<br><i>Isolation + S11/ECC/CCL/TARC Penalties + BW</i>"]
        C5 --> C6["Policy Gradient & Value Update<br><i>(1200 episodes: 30,000 design transitions)</i>"]
        C6 --> C3
    end

    subgraph S4["<b>STAGE 4: Multi-Objective Pareto & XAI Explainability</b>"]
        direction TB
        C1 --> D1["Non-Dominated Sorting (ParetoArchive)"]
        D1 --> D2["Pareto Optimal Design Set<br><i>(rl_pareto_designs.csv)</i>"]:::out
        D2 --> D3["AI Explainability (XAI) Rule Engine<br><i>• L4 (+2.27 mm) -> Low-band surface currents<br>• q (-0.84 mm) -> Capacitive fringing match<br>• W3 (-2.18 mm) -> High-band admittance null</i>"]
    end

    subgraph S5["<b>STAGE 5: Full-Wave HFSS Ground-Truth Verification</b>"]
        direction TB
        D2 --> E1["Champion Geometry Injection<br><i>(verify_optimal_in_hfss.py)</i>"]
        E1 --> E2["HFSS 3D FEM Physical Simulation<br><i>(208 seconds solve)</i>"]:::hfss
        E2 --> E3["Confirmed Performance Verification<br><i>• S11 = -8.8 dB (-34.5 dB resonance)<br>• S21 = -18.4 dB (-48 dB notch @ 9 GHz)<br>• ECC = 0.0060, DG = 10.00 dB<br>• Bandwidth = 7.36 GHz</i>"]
        E3 --> E4["Master Publication Plots<br><i>(presentation_master_comparison.png)</i>"]:::out
    end

    B5 --> C1
```

---

## 2. Neural Architecture of the PINN Surrogate (Stage 2)

```mermaid
graph LR
    subgraph Inputs["Inputs (9D)"]
        P["Normalized Geometry Vector<br><b>p</b> ∈ [-1, 1]⁹<br>[W2, W3, L4, L6, d, q, Wf, L1, r1]"]
    end

    subgraph DenseFeature["Dense Feature Extractor"]
        F1["Linear(9 -> 128)<br>LayerNorm + SiLU"] --> F2["Linear(128 -> 256)<br>LayerNorm + SiLU"]
        F2 --> F3["Linear(256 -> 256)<br>LayerNorm + SiLU"]
        F3 --> Add["Residual Add (+)"]
        F2 -.-> Add
        Add --> F4["Linear(256 -> 512)<br>LayerNorm + SiLU"]
    end

    subgraph DeconvHead["Frequency Expansion & Deconvolution Head"]
        F4 --> EXP["Linear(512 -> 1024)<br>Reshape: (64 channels × 16 pts)"]
        EXP --> CT1["ConvTranspose1D(64 -> 32, k=5, s=2)<br>SiLU (32 freq pts)"]
        CT1 --> CT2["ConvTranspose1D(32 -> 16, k=5, s=2)<br>SiLU (64 freq pts)"]
        CT2 --> CT3["ConvTranspose1D(16 -> 8, k=5, s=2)<br>(128 freq pts)"]
        CT3 --> POOL["AdaptiveAvgPool1D(101)"]
    end

    subgraph Outputs["Outputs (8 × 101)"]
        POOL --> OUT["Full Complex S-Matrix across 101 Frequencies (3.1 - 10.6 GHz)<br><b>Re(S11), Im(S11), Re(S12), Im(S12)<br>Re(S21), Im(S21), Re(S22), Im(S22)</b>"]
    end

    P --> F1
```

---

## 3. Reinforcement Learning Interaction Loop (Stage 3)

```mermaid
sequenceDiagram
    autonumber
    actor Designer as RL Policy Agent (Actor-Critic)
    participant Env as AntennaDesignEnv
    participant Surrogate as PINN Surrogate (GPU)
    participant Archive as Pareto Archive

    loop 1200 Episodes (25 Steps / Episode = 30,000 Transitions)
        Env->>Designer: State s_t = [p_1..p_9, S11, S21, ECC, DG, CCL, TARC, BW] (16D)
        Designer->>Designer: Sample Action a_t ~ N(μ(s_t), σ) (9D continuous Δp)
        Designer->>Env: Execute action a_t
        Env->>Env: Update normalized parameters: p_{t+1} = clip(p_t + scale * a_t, -1, 1)
        Env->>Surrogate: Forward pass p_{t+1} (sub-millisecond)
        Surrogate-->>Env: Predicted Complex S-Matrix (8 × 101)
        Env->>Env: Compute 7 MIMO Metrics & Composite Reward R(s_t, a_t)
        Env->>Archive: Update Non-Dominated Solutions (rl_pareto_designs.csv)
        Env-->>Designer: Return (s_{t+1}, Reward r_t, Done)
        Designer->>Designer: Compute Advantage A_t = G_t - V(s_t) & Update Policy Weights
    end
```

---

## 4. Stage Summary & File Reference Table

| Stage # | Stage Name | Primary Script | Core Algorithms & Technologies | Primary Input | Primary Output |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | **Sample-Efficient Active Learning** | [`Code/active_optimize_r3.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/active_optimize_r3.py) | • Latin Hypercube Sampling (LHS)<br>• Gaussian Process (Matern 5/2)<br>• Expected Improvement (EI)<br>• Ansys PyAEDT | 9D parameter bounds | • `r3_data.csv`<br>• `r3_curves.csv` (12 simulations) |
| **Stage 2** | **Physics-Informed Neural Network** | [`Code/train_pinn.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_pinn.py) | • Residual Dense Layers<br>• Transposed 1D Deconvolutions<br>• Reciprocity Loss ($S_{12}=S_{21}$)<br>• Passivity Loss ($|S_{11}|^2+|S_{21}|^2 \le 1$) | `r3_curves.csv` | • `pinn_surrogate.pth`<br>• `pinn_training_loss.png` |
| **Stage 3** | **Autonomous RL Agent** | [`Code/rl_antenna_env.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/rl_antenna_env.py)<br>[`Code/train_rl_agent.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_rl_agent.py) | • Markov Decision Process (MDP)<br>• Actor-Critic (A2C) Policy Gradient<br>• Barrier Penalty Reward Function | `pinn_surrogate.pth` | • `rl_policy.pth`<br>• 30,000 design transitions |
| **Stage 4** | **Pareto Front & XAI Extraction** | [`Code/train_rl_agent.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/train_rl_agent.py)<br>[`Code/generate_presentation_assets.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/generate_presentation_assets.py) | • Non-dominated Pareto Sorting<br>• Sensitivity Gradient Matrix<br>• Feature Attribution Analysis | RL Trajectory evaluations | • `rl_pareto_designs.csv`<br>• `presentation_sensitivity_heatmap.png`<br>• `presentation_mimo_radar.png` |
| **Stage 5** | **Full-Wave HFSS 3D Verification** | [`Code/verify_optimal_in_hfss.py`](file:///c:/Users/yaswa/d_drive/PROJECTS/minor3/Code/verify_optimal_in_hfss.py) | • Full-wave 3D Finite Element Method (FEM)<br>• Complex S-Matrix Extraction<br>• Multi-Metric Validation Engine | Optimal parameter set | • `hfss_optimal_confirmed_curves.csv`<br>• `hfss_confirmation_plot.png`<br>• `presentation_master_comparison.png` |
