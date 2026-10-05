"""
Surrogate-Accelerated RL Agent for Autonomous Antenna Design
============================================================
Trains an Actor-Critic / PPO policy agent against the PINN surrogate model
to autonomously navigate the 9-dimensional parameter space, discover Pareto-optimal
geometries, and extract human-interpretable design rules.

Usage:
    python train_rl_agent.py [--episodes 1500] [--lr 3e-4]
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt

from rl_antenna_env import AntennaDesignEnv, BASELINE
from train_pinn import PARAM_NAMES, PARAM_BOUNDS, normalize_params, denormalize_params


# ============================================================
# ACTOR-CRITIC NETWORKS
# ============================================================
class ActorCritic(nn.Module):
    def __init__(self, obs_dim=16, act_dim=9, hidden_dim=128):
        super(ActorCritic, self).__init__()
        
        # Shared feature representation
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
        # Policy head (Actor)
        self.mu_head = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim) - 0.5)
        
        # Value head (Critic)
        self.val_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs):
        feat = self.shared(obs)
        mu = torch.tanh(self.mu_head(feat))
        std = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
        val = self.val_head(feat)
        return mu, std, val

    def get_action(self, obs, device="cpu", deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            mu, std, _ = self.forward(obs_t)
            if deterministic:
                return mu.squeeze(0).cpu().numpy()
            dist = Normal(mu, std)
            action = dist.sample()
            return action.squeeze(0).cpu().numpy()


# ============================================================
# PARETO FRONT ARCHIVE
# ============================================================
class ParetoArchive:
    """
    Maintains non-dominated solutions across multiple objectives:
      - Objective 1: worst_s21 (minimize)
      - Objective 2: worst_ecc (minimize)
      - Objective 3: -bandwidth (minimize)
    Constraints:
      - worst_s11 <= -10 dB
    """
    def __init__(self):
        self.candidates = []

    def update(self, entry):
        m = entry["metrics"]
        if m["worst_s11"] > -9.5:
            return
            
        new_obj = np.array([m["worst_s21"], m["worst_ecc"], -m["bandwidth"]])
        
        is_dominated = False
        survivors = []
        
        for cand in self.candidates:
            c_m = cand["metrics"]
            c_obj = np.array([c_m["worst_s21"], c_m["worst_ecc"], -c_m["bandwidth"]])
            
            if np.all(c_obj <= new_obj) and np.any(c_obj < new_obj):
                is_dominated = True
                break
            if not (np.all(new_obj <= c_obj) and np.any(new_obj < c_obj)):
                survivors.append(cand)
                
        if not is_dominated:
            survivors.append(entry)
            self.candidates = survivors

    def to_dataframe(self):
        records = []
        for c in self.candidates:
            row = {}
            row.update(c["params"])
            row.update(c["metrics"])
            row["score"] = c["score"]
            records.append(row)
        return pd.DataFrame(records)


# ============================================================
# POLICY TRAINING
# ============================================================
def train_rl(episodes=1000, lr=3e-4, gamma=0.98, save_dir="."):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = AntennaDesignEnv(max_steps=20, step_scale=0.08, device=device)
    obs_dim = 16
    act_dim = 9
    
    agent = ActorCritic(obs_dim, act_dim, hidden_dim=128).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=lr)
    
    pareto_archive = ParetoArchive()
    episode_rewards = []
    best_score_overall = -1e5
    best_design_overall = None
    
    print(f"[*] Launching Surrogate-Accelerated RL Agent ({episodes} episodes on {device})...", flush=True)
    print(f"    Baseline: worst S21={env.baseline_metrics['worst_s21']:.1f} dB, S11={env.baseline_metrics['worst_s11']:.1f} dB, ECC={env.baseline_metrics['worst_ecc']:.4f}", flush=True)
    
    for ep in range(1, episodes + 1):
        obs = env.reset(random_init=True)
        states, actions, rewards = [], [], []
        
        done = False
        ep_reward = 0.0
        
        while not done:
            action = agent.get_action(obs, device=device)
            next_obs, reward, done, info = env.step(action)
            
            states.append(obs)
            actions.append(action)
            rewards.append(reward)
            
            # Archive design evaluation
            pareto_archive.update(info)
            if info["score"] > best_score_overall and info["metrics"]["worst_s11"] < -10.0:
                best_score_overall = info["score"]
                best_design_overall = info
                
            obs = next_obs
            ep_reward += reward
            
        episode_rewards.append(ep_reward)
        
        # Discounted returns
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
            
        states_t = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        actions_t = torch.tensor(np.array(actions), dtype=torch.float32, device=device)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
        
        # Forward pass on rollout batch
        mu, std, values = agent(states_t)
        values = values.squeeze(-1)
        dist = Normal(mu, std)
        log_probs = dist.log_prob(actions_t).sum(dim=-1)
        
        # Advantages
        advantages = returns_t - values.detach()
        if len(advantages) > 1 and advantages.std() > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
        policy_loss = -(log_probs * advantages).mean()
        value_loss = nn.MSELoss()(values, returns_t)
        entropy_loss = -dist.entropy().sum(dim=-1).mean()
        
        total_loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        optimizer.step()
        
        if ep % 100 == 0 or ep == episodes:
            avg_rew = np.mean(episode_rewards[-50:])
            num_pareto = len(pareto_archive.candidates)
            if best_design_overall:
                print(f"  Episode {ep:4d}/{episodes} | Avg Reward: {avg_rew:.2f} | Pareto Front: {num_pareto} designs | Best S21: {best_design_overall['metrics']['worst_s21']:.1f} dB", flush=True)
            else:
                print(f"  Episode {ep:4d}/{episodes} | Avg Reward: {avg_rew:.2f} | Pareto Front: {num_pareto} designs", flush=True)

    # Save outputs
    torch.save(agent.state_dict(), os.path.join(save_dir, "rl_policy.pth"))
    df_pareto = pareto_archive.to_dataframe()
    if len(df_pareto) > 0:
        df_pareto.sort_values(by="worst_s21", ascending=True, inplace=True)
        df_pareto.to_csv(os.path.join(save_dir, "rl_pareto_designs.csv"), index=False)
        print(f"\n[OK] Saved {len(df_pareto)} Pareto-optimal designs to 'rl_pareto_designs.csv'", flush=True)
        if best_design_overall is None and len(pareto_archive.candidates) > 0:
            best_design_overall = pareto_archive.candidates[0]
        
    # Extract interpretable design rules
    extract_design_rules(env, agent, best_design_overall)
    
    return agent, pareto_archive


# ============================================================
# DESIGN RULE EXTRACTION (AI Explainability & Dynamic Autograd)
# ============================================================
def extract_design_rules(env, agent, best_info):
    """
    Computes analytical sensitivity gradients (Jacobians) via PyTorch autograd
    around the optimal design using the trained PINN surrogate model.
    Dynamically ranks parameter sensitivities and generates explainable RF rules.
    """
    print("\n" + "=" * 65)
    print("  AI EXPLAINABILITY: ANALYTICAL SENSITIVITY & DESIGN RULES")
    print("=" * 65)
    
    if best_info is None:
        print("  No optimal design found.")
        return
        
    best_p = best_info["params"]
    print(f"  [*] Autonomous RL Optimum:")
    for p in PARAM_NAMES:
        diff = best_p[p] - BASELINE[p]
        print(f"    {p:3s}: {best_p[p]:6.2f} mm  (baseline {BASELINE[p]:.2f}, delta = {diff:+.2f} mm)")
        
    m = best_info["metrics"]
    print(f"\n  MIMO Performance:")
    print(f"    Isolation (worst S21): {m['worst_s21']:.1f} dB  (improvement: {env.baseline_metrics['worst_s21'] - m['worst_s21']:+.1f} dB)")
    print(f"    Return Loss (worst S11): {m['worst_s11']:.1f} dB")
    print(f"    Envelope Correlation (ECC): {m['worst_ecc']:.4f}  (target < 0.1)")
    print(f"    Diversity Gain (min DG): {m['min_dg']:.2f} dB")
    print(f"    TARC: {m['worst_tarc']:.1f} dB")
    print(f"    Channel Capacity Loss: {m['worst_ccl']:.3f} bits/s/Hz")
    print(f"    Impedance Bandwidth: {m['bandwidth']:.1f} GHz")
    
    # --- Dynamic PyTorch Autograd Sensitivity Analysis ---
    p_arr = np.array([[best_p[p] for p in PARAM_NAMES]], dtype=np.float32)
    p_norm = normalize_params(p_arr)
    p_tensor = torch.tensor(p_norm, dtype=torch.float32, device=env.device, requires_grad=True)
    
    # Forward pass through PINN surrogate
    pred = env.surrogate(p_tensor) # shape [1, 8, 101]
    
    # Differentiable S-parameter magnitudes (dB)
    s11_mag = torch.sqrt(pred[0, 0, :]**2 + pred[0, 1, :]**2 + 1e-8)
    s21_mag = torch.sqrt(pred[0, 4, :]**2 + pred[0, 5, :]**2 + 1e-8)
    
    s11_db = 20.0 * torch.log10(s11_mag)
    s21_db = 20.0 * torch.log10(s21_mag)
    
    # Target worst-case / peak metrics across frequency band
    worst_s21 = torch.max(s21_db)
    worst_s11 = torch.max(s11_db)
    
    # Autograd Jacobians with respect to normalized parameters
    grad_s21_norm = torch.autograd.grad(worst_s21, p_tensor, retain_graph=True)[0].squeeze()
    grad_s11_norm = torch.autograd.grad(worst_s11, p_tensor)[0].squeeze()
    
    # Convert gradients to physical units: dB / mm
    sens_s21 = {}
    sens_s11 = {}
    for i, name in enumerate(PARAM_NAMES):
        span = PARAM_BOUNDS[name][1] - PARAM_BOUNDS[name][0]
        scale = 2.0 / span
        sens_s21[name] = (grad_s21_norm[i] * scale).item()
        sens_s11[name] = (grad_s11_norm[i] * scale).item()
        
    print(f"\n  Dynamic Sensitivity Analysis (Computed via Differentiable PINN):")
    print(f"  {'Param':<6} | {'d(Worst S21)/dx (dB/mm)':<24} | {'d(Worst S11)/dx (dB/mm)':<24} | {'Governing Physical Effect'}")
    print("  " + "-" * 80)
    
    # Sort by absolute sensitivity on S21
    ranked_params = sorted(PARAM_NAMES, key=lambda p: abs(sens_s21[p]), reverse=True)
    
    for p in ranked_params:
        g_s21 = sens_s21[p]
        g_s11 = sens_s11[p]
        if p in ["L4", "W3", "L6"]:
            effect = "Ground Stub Current Decoupling"
        elif p in ["q", "Wf", "L1"]:
            effect = "Feedline / Patch Match Tuning"
        elif p == "d":
            effect = "Inter-Element Spatial Decoupling"
        elif p in ["r1", "W2"]:
            effect = "Radiator Resonant Aperture"
        else:
            effect = "Geometry Coupling"
            
        print(f"  {p:<6} | {g_s21:+10.4f} dB/mm            | {g_s11:+10.4f} dB/mm            | {effect}")
        
    top_s21 = ranked_params[0]
    top_s11 = sorted(PARAM_NAMES, key=lambda p: abs(sens_s11[p]), reverse=True)[0]
    print(f"\n  AI-Extracted Design Takeaways:")
    print(f"    1. Primary Isolation Driver : '{top_s21}' (|Sensitivity| = {abs(sens_s21[top_s21]):.4f} dB/mm)")
    print(f"    2. Primary Matching Driver  : '{top_s11}' (|Sensitivity| = {abs(sens_s11[top_s11]):.4f} dB/mm)")
    print(f"    3. Gradient Vector Status   : Local gradient norm ||grad|| = {np.sqrt(sum(v**2 for v in sens_s21.values())):.4f} dB/mm")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    
    train_rl(episodes=args.episodes, lr=args.lr)
