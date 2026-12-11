"""
Robust Reinforcement Learning Agent for Yield-Guaranteed Antenna Design
========================================================================
Trains an Advantage Actor-Critic (A2C) policy against the RobustAntennaDesignEnv
incorporating IPC-A-600 manufacturing tolerance domain randomization.

Optimizes for:
  1. Maximum Manufacturing Yield (%)
  2. Maximum Port Isolation (minimize S21 dB)
  3. Minimum Sensitivity to Etching & Milling Tolerances (flat basin)
  4. Reliable Impedance Match (S11 <= -10 dB) across 3.1 - 10.6 GHz

Saves:
  - robust_rl_policy.pth
  - robust_champion_design.json
  - robust_pareto_designs.csv
  - robust_rl_training_curves.png
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt

from robust_antenna_env import RobustAntennaDesignEnv
from tolerance_engine import DEFAULT_QC_CRITERIA
from train_pinn import PARAM_NAMES, PARAM_BOUNDS, denormalize_params


# ============================================================
# ROBUST ACTOR-CRITIC NETWORK
# ============================================================
class RobustActorCritic(nn.Module):
    """
    Actor-Critic architecture for 18D robust state observation:
      - 9 normalized geometric parameters
      - 7 normalized nominal MIMO metrics
      - 1 yield metric (normalized to [0, 1])
      - 1 sensitivity metric (normalized score std dev)
    """
    def __init__(self, obs_dim=18, act_dim=9, hidden_dim=128):
        super().__init__()
        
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
# ROBUST PARETO ARCHIVE
# ============================================================
class RobustParetoArchive:
    """
    Tracks non-dominated designs across 3 robust objectives:
      1. Maximize Yield (minimize -yield_pct)
      2. Maximize Isolation (minimize worst_s21)
      3. Minimize Sensitivity (minimize std_pert_score)
    Subject to nominal worst_s11 <= -10.0 dB.
    """
    def __init__(self):
        self.candidates = []

    def update(self, entry):
        m = entry["metrics"]
        # Must meet nominal matching constraint aligned with QC criteria
        if m["worst_s11"] > DEFAULT_QC_CRITERIA["worst_s11_max"]:
            return
            
        yield_val = entry["yield_pct"]
        s21_val = m["worst_s21"]
        sens_val = entry["std_pert_score"]
        
        # Minimization objectives: [-yield, s21, sensitivity]
        new_obj = np.array([-yield_val, s21_val, sens_val], dtype=np.float32)
        
        is_dominated = False
        survivors = []
        
        for cand in self.candidates:
            c_m = cand["metrics"]
            c_obj = np.array([-cand["yield_pct"], c_m["worst_s21"], cand["std_pert_score"]], dtype=np.float32)
            
            # Check if existing cand dominates new_obj
            if np.all(c_obj <= new_obj) and np.any(c_obj < new_obj):
                is_dominated = True
                break
            # Check if new_obj dominates existing cand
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
            row["yield_pct"] = c["yield_pct"]
            row["std_pert_score"] = c["std_pert_score"]
            row["nominal_score"] = c["nominal_score"]
            records.append(row)
        return pd.DataFrame(records)


# ============================================================
# TRAINING LOOP
# ============================================================
def train_robust_rl(episodes=600, lr=3e-4, gamma=0.98, save_dir="."):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Initializing Robust RL Environment on {device}...")
    env = RobustAntennaDesignEnv(
        n_perturbations=16,
        max_steps=20,
        step_scale=0.06,
        w_variance=0.6,
        w_yield=15.0,
        device=device
    )
    
    agent = RobustActorCritic(obs_dim=18, act_dim=9, hidden_dim=128).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=lr)
    
    pareto_archive = RobustParetoArchive()
    episode_rewards = []
    episode_yields = []
    episode_s21s = []
    eval_episodes = []
    eval_yields = []
    
    champion_design = None
    champion_score = -1e9
    
    print(f"[*] Starting Robust RL Policy Training ({episodes} episodes)...", flush=True)
    
    for ep in range(1, episodes + 1):
        obs = env.reset(random_init=True)
        states, actions, rewards = [], [], []
        done = False
        ep_reward = 0.0
        ep_max_yield = 0.0
        
        while not done:
            action = agent.get_action(obs, device=device)
            next_obs, reward, done, info = env.step(action)
            
            states.append(obs)
            actions.append(action)
            rewards.append(reward / 20.0)
            
            # Archive design evaluation
            pareto_archive.update(info)
            
            # Champion tracking: high yield + low S11 + high isolation
            y_pct = info["yield_pct"]
            ep_max_yield = max(ep_max_yield, y_pct)
            s11 = info["metrics"]["worst_s11"]
            s21 = info["metrics"]["worst_s21"]
            
            if s11 <= DEFAULT_QC_CRITERIA["worst_s11_max"]:
                # Composite selection metric prioritizing yield and isolation
                selection_score = y_pct * 3.0 - s21 - info["std_pert_score"] * 2.0
                if selection_score > champion_score:
                    champion_score = selection_score
                    champion_design = info.copy()
                    
            obs = next_obs
            ep_reward += reward
            
        episode_rewards.append(ep_reward)
        episode_yields.append(ep_max_yield)
        episode_s21s.append(info["metrics"]["worst_s21"])
        
        # Compute discounted returns
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
            
        states_t = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        actions_t = torch.tensor(np.array(actions), dtype=torch.float32, device=device)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
        
        mu, std, values = agent(states_t)
        values = values.squeeze(-1)
        dist = Normal(mu, std)
        log_probs = dist.log_prob(actions_t).sum(dim=-1)
        
        advantages = returns_t - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
        actor_loss = -(log_probs * advantages).mean()
        critic_loss = nn.SmoothL1Loss()(values, returns_t)
        entropy = dist.entropy().mean()
        loss = actor_loss + 0.5 * critic_loss - 0.005 * entropy
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        optimizer.step()

        # Deterministic policy rollout evaluation from Base Paper every 10 episodes
        if ep % 10 == 0 or ep == 1:
            e_obs = env.reset(random_init=False)
            best_det_y = env.current_yield_pct
            for _ in range(env.max_steps):
                e_act = agent.get_action(e_obs, device=device, deterministic=True)
                e_obs, _, _, e_info = env.step(e_act)
                best_det_y = max(best_det_y, e_info["yield_pct"])
                pareto_archive.update(e_info)
            eval_episodes.append(ep)
            eval_yields.append(best_det_y)
        
        if ep % 50 == 0 or ep == episodes:
            mean_r = np.mean(episode_rewards[-50:])
            mean_y = np.mean(episode_yields[-50:])
            mean_s21 = np.mean(episode_s21s[-50:])
            det_y = eval_yields[-1] if eval_yields else 0.0
            pareto_count = len(pareto_archive.candidates)
            champ_y = champion_design["yield_pct"] if champion_design else 0.0
            champ_s21 = champion_design["metrics"]["worst_s21"] if champion_design else 0.0
            print(f"Ep {ep:4d}/{episodes} | Rew: {mean_r:6.2f} | EpPeakY: {mean_y:5.1f}% | DetEvalY: {det_y:5.1f}% | S21: {mean_s21:5.1f} dB | Pareto: {pareto_count:3d} | Champ Yield: {champ_y:5.1f}%, S21: {champ_s21:5.1f} dB", flush=True)

    # ============================================================
    # RE-VERIFY TOP PARETO CANDIDATES WITH 512-SAMPLE PRECISION
    # ============================================================
    if pareto_archive.candidates:
        print(f"\n[*] Re-evaluating {len(pareto_archive.candidates)} Pareto candidates with 512 Monte Carlo samples...")
        verified_champion = None
        verified_score = -1e9
        for cand in pareto_archive.candidates:
            nom_m, _, y_pct_512, scores_512, bdown_512 = env._evaluate_robust(cand["norm_params"], n_samples=512)
            cand["metrics"] = nom_m
            cand["yield_pct"] = float(y_pct_512)
            cand["yield_breakdown"] = bdown_512
            cand["std_pert_score"] = float(np.std(scores_512[1:]))
            cand["nominal_score"] = float(scores_512[0])

            sel = cand["yield_pct"] * 3.0 - nom_m["worst_s21"] - cand["std_pert_score"] * 2.0
            if sel > verified_score:
                verified_score = sel
                verified_champion = cand
        if verified_champion is not None:
            champion_design = verified_champion
            print(f"[+] Verified Champion -> Yield: {champion_design['yield_pct']:.1f}% | "
                  f"S11: {champion_design['metrics']['worst_s11']:.2f} dB | "
                  f"S21: {champion_design['metrics']['worst_s21']:.2f} dB | "
                  f"StdDev: {champion_design['std_pert_score']:.3f}")

    # ============================================================
    # SAVE ARTIFACTS
    # ============================================================
    os.makedirs(save_dir, exist_ok=True)
    policy_path = os.path.join(save_dir, "robust_rl_policy.pth")
    torch.save({"model_state": agent.state_dict(), "obs_dim": 18, "act_dim": 9}, policy_path)
    print(f"\n[+] Saved trained robust policy -> '{policy_path}'")
    
    # Save Pareto candidates
    df_pareto = pareto_archive.to_dataframe()
    pareto_csv_path = os.path.join(save_dir, "robust_pareto_designs.csv")
    df_pareto.to_csv(pareto_csv_path, index=False)
    print(f"[+] Saved {len(df_pareto)} robust Pareto designs -> '{pareto_csv_path}'")
    
    # Save Champion Design
    if champion_design is None:
        # Fallback to last evaluated
        champion_design = info
        
    champion_json_path = os.path.join(save_dir, "robust_champion_design.json")
    # Clean info for JSON serialization
    champ_clean = {
        "params": champion_design["params"],
        "metrics": champion_design["metrics"],
        "yield_pct": float(champion_design["yield_pct"]),
        "yield_breakdown": champion_design["yield_breakdown"],
        "std_pert_score": float(champion_design["std_pert_score"]),
        "nominal_score": float(champion_design["nominal_score"]),
        "norm_params": champion_design["norm_params"].tolist()
    }
    with open(champion_json_path, "w") as f:
        json.dump(champ_clean, f, indent=4)
    print(f"[+] Saved robust champion design -> '{champion_json_path}'")
    
    # Plot training curves
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    # Moving average rewards
    window = 20
    r_series = pd.Series(episode_rewards).rolling(window, min_periods=1).mean()
    plt.plot(episode_rewards, alpha=0.3, color="gray", label="Raw Episode Reward")
    plt.plot(r_series, color="blue", linewidth=2, label="Moving Avg (20)")
    plt.title("Robust RL Training Reward Progression", fontweight="bold")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    y_series = pd.Series(episode_yields).rolling(window, min_periods=1).mean()
    plt.plot(episode_yields, alpha=0.22, color="orange", label="Episode Peak Yield (%)")
    plt.plot(y_series, color="green", linewidth=2, label="Exploration Moving Avg (20)")
    if eval_episodes:
        plt.plot(eval_episodes, eval_yields, color="#0d6efd", linewidth=2.2, marker="o", markersize=3, label="Deterministic Policy Yield (from Baseline)")
    plt.axhline(95.0, color="red", linestyle="--", label="Target Yield >= 95%")
    plt.title("Manufacturing Yield Convergence Under Tolerances", fontweight="bold")
    plt.xlabel("Episode")
    plt.ylabel("Yield (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    curves_path = os.path.join(save_dir, "robust_rl_training_curves.png")
    plt.savefig(curves_path, dpi=200)
    plt.close()
    print(f"[+] Saved training curves -> '{curves_path}'")
    
    return champion_design, df_pareto


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500, help="Number of training episodes")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    args = parser.parse_args()
    
    train_robust_rl(episodes=args.episodes, lr=args.lr)
