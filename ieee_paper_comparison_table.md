# Unified IEEE Paper Comparison Table (Extending Saha et al., NCC 2026 Table II)

**Framework:** Sample-Efficient Active Learning + 64-Curve Physics-Informed Neural Network (PINN) + Domain-Randomized Robust Actor-Critic RL  
**QC Criteria (3.1–10.6 GHz UWB Band):** $S_{11} \le -9.0\text{ dB}$, $S_{21} \le -19.0\text{ dB}$, $\text{ECC} \le 0.05$, $\text{TARC} \le -6.0\text{ dB}$, $\text{CCL} \le 0.45\text{ bps/Hz}$  
**Tolerance Model:** IPC-A-600 Class 2 ($\sigma_{\text{width}} = 0.05\text{ mm}$, $\sigma_{\text{length/radius}} = 0.06\text{ mm}$)

---

## 1. Unified Benchmark Table (Full-Wave HFSS + Radiation + Yield)

| Design / Method | Element Spacing $d$ (mm) | Worst $S_{11}$ (dB) | Worst $S_{21}$ (dB) | Worst ECC | Worst TARC (dB) | Worst CCL (bps/Hz) | Peak Gain (dBi) | Rad. Eff. (%) | 1,000-Board MC Yield | HFSS $\pm 2\sigma$ Corner QC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Paper Reported** (Saha et al., NCC 2026) | $20.00$ | $\le -10.0^*$ | $\le -25.0^*$ | $< 0.0017$ | $< -10.0$ | $< 0.35$ | — | — | — | Degraded in meas. (Fig. 6) |
| **Base Paper Re-Simulated** (HFSS `Project2`) | $20.00$ | $-6.92$ | $-19.67$ | — | — | — | — | — | $0.0\%$ ($0/1000$) | Fail |
| **Stage 1: Active GP-BO Best** (12 solves) | $22.12$ | $-8.85$ | $-19.45$ | $0.0060$ | $-6.63$ | $0.484$ | — | — | — | — |
| **Stage 3: Nominal RL** (HFSS Confirmed) | $20.00$ | $-8.80$ | $-18.44$ | $0.0060$ | $-6.63$ | $0.483$ | — | — | $0.0\%$ ($0/1000$) | **Fail** ($0/2$ corners) |
| **Nominal RL ($\pm 2\sigma$ Corner 1, HFSS)** | $20.00$ | $-8.84$ | $-18.62$ | $0.0060$ | $-6.69$ | $0.471$ | — | — | — | Fail |
| **Nominal RL ($\pm 2\sigma$ Corner 2, HFSS)** | $20.00$ | $-9.04$ | $-18.04$ | $0.0055$ | $-6.83$ | $0.458$ | — | — | — | Fail |
| **Proposed: Robust-RL R2 (Nominal, HFSS)** | **$17.72$** | **$-9.74$** | **$-19.71$** | **$0.0022$** | **$-8.57$** | **$0.302$** | **$2.94 - 5.91$** | **$92.4 - 98.1$** | **$99.6\%$** ($996/1000$) | **Pass** |
| **Proposed: Robust-RL R2 ($\pm 2\sigma$ Corner 1, HFSS)** | **$17.72$** | **$-9.34$** | **$-19.59$** | **$0.0017$** | **$-9.18$** | **$0.265$** | — | — | — | **Pass** |
| **Proposed: Robust-RL R2 ($\pm 2\sigma$ Corner 2, HFSS)** | **$17.72$** | **$-9.36$** | **$-20.34$** | **$0.0025$** | **$-8.71$** | **$0.282$** | — | — | — | **Pass** |

*\*Note: Saha et al. (NCC 2026) reported simulated specs across 1.63–13.44 GHz and noted fabrication tolerance degradation in measured $S_{11}$ (Fig. 6).*

---

## 2. Radiation & Efficiency Summary (HFSS `RadSweep`, Round-2 Champion)

| Frequency (GHz) | Peak Directivity (dBi) | Peak Gain (dBi) | Peak Realized Gain (dBi) | Radiation Efficiency (%) | Total Efficiency (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $3.5$ | $3.04$ | $2.94$ | $2.79$ | $97.68$ | $94.23$ |
| $4.5$ | $3.75$ | $3.66$ | $3.50$ | $97.92$ | $94.41$ |
| $5.5$ | $4.74$ | $4.65$ | $4.43$ | $98.06$ | $93.03$ |
| $6.5$ | $6.10$ | $5.91$ | $5.89$ | $95.55$ | $95.12$ |
| $7.5$ | $6.00$ | $5.73$ | $5.54$ | $93.85$ | $89.85$ |
| $8.5$ | $5.29$ | $5.03$ | $4.55$ | $94.22$ | $84.35$ |
| $9.5$ | $4.56$ | $4.24$ | $3.83$ | $92.86$ | $84.50$ |
| $10.5$ | $5.18$ | $4.84$ | $4.55$ | $92.40$ | $86.49$ |

---

## 3. Surrogate Fidelity Summary (64-Curve Active-Closed PINN)
- **Dataset:** 64 unique full-wave HFSS curves (51 train / 13 unseen holdout test curves).
- **Out-of-sample holdout errors:** `S11 MAE = 2.33 dB`, `S21 MAE = 2.48 dB`, `Worst-S11 MAE = 0.95 dB`, `Worst-S21 MAE = 0.88 dB`, `Passivity compliance = 100.0%`.
