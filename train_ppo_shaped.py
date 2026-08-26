"""Offline trainer: PPO with 'God-Mode' Distance Reward Shaping.

Uses internal environment coordinates to create an inescapable gravity well 
towards the box and the boundary, forcing the 18-bit network to learn the perfect path.
"""

from __future__ import annotations
import argparse
import os
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]

class ActorCritic(nn.Module):
    def __init__(self, in_dim=18, n_actions=5):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, n_actions)
        )
        self.critic = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)

class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.values = []

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.values[:]

def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def get_dist(x1, y1, x2, y2):
    return np.hypot(x1 - x2, y1 - y2)

def get_wall_dist(x, y, w, h):
    # Shortest distance from (x,y) to any of the 4 boundaries (offset 10)
    return min(x - 10, w - 10 - x, y - 10, h - 10 - y)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="weights_ppo_shaped.pth")
    
    ap.add_argument("--max_episodes", type=int, default=2000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--update_timestep", type=int, default=2000) 
    ap.add_argument("--k_epochs", type=int, default=15) 
    ap.add_argument("--eps_clip", type=float, default=0.2) 
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=5e-4) 
    
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    OBELIX = import_obelix(args.obelix_py)
    
    policy = ActorCritic(in_dim=18, n_actions=5)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    buffer = RolloutBuffer()

    time_step = 0
    recent_rewards = deque(maxlen=50) 
    
    for ep in range(1, args.max_episodes + 1):
        env = OBELIX(
            scaling_factor=5,
            arena_size=500,
            max_steps=args.max_steps,
            wall_obstacles=args.wall_obstacles,
            difficulty=args.difficulty,
            seed=args.seed + ep,
        )
        s = env.reset(seed=args.seed + ep)
        ep_true_reward = 0 
        ep_steps = 0 

        for t in range(args.max_steps):
            time_step += 1
            ep_steps += 1
            
            # 1. Capture exact coordinates BEFORE moving
            dist_to_box_before = get_dist(env.bot_center_x, env.bot_center_y, env.box_center_x, env.box_center_y)
            dist_to_wall_before = get_wall_dist(env.box_center_x, env.box_center_y, env.frame_size[1], env.frame_size[0])
            
            s_tensor = torch.FloatTensor(s).unsqueeze(0)
            with torch.no_grad():
                action, logprob, _, value = policy.get_action_and_value(s_tensor)
            
            buffer.states.append(s_tensor)
            buffer.actions.append(action)
            buffer.logprobs.append(logprob)
            buffer.values.append(value.squeeze())

            # 2. Take the action
            s2, r, done = env.step(ACTIONS[action.item()], render=False)
            
            # 3. Capture exact coordinates AFTER moving
            dist_to_box_after = get_dist(env.bot_center_x, env.bot_center_y, env.box_center_x, env.box_center_y)
            dist_to_wall_after = get_wall_dist(env.box_center_x, env.box_center_y, env.frame_size[1], env.frame_size[0])
            
            # =========================================================
            # GOD-MODE REWARD SHAPING
            # =========================================================
            shaped_r = float(r)
            
            if not env.enable_push:
                # Phase 1: Find the Box
                # If dist decreases, positive reward. If it increases, negative penalty.
                progress = dist_to_box_before - dist_to_box_after
                shaped_r += progress * 1.5 
            else:
                # Phase 2: Push box to boundary
                # If box moves closer to outer wall, massive reward.
                progress = dist_to_wall_before - dist_to_wall_after
                shaped_r += progress * 3.0 
                
                # Bonus for keeping IR sensor locked while pushing
                if s2[16] == 1: 
                    shaped_r += 2.0

            buffer.rewards.append(shaped_r)
            buffer.is_terminals.append(done)

            s = s2
            ep_true_reward += r

            if time_step % args.update_timestep == 0:
                rewards = []
                discounted_reward = 0
                for reward, is_terminal in zip(reversed(buffer.rewards), reversed(buffer.is_terminals)):
                    if is_terminal:
                        discounted_reward = 0
                    discounted_reward = reward + (args.gamma * discounted_reward)
                    rewards.insert(0, discounted_reward)
                    
                rewards = torch.tensor(rewards, dtype=torch.float32)
                rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

                old_states = torch.squeeze(torch.stack(buffer.states, dim=0)).detach()
                old_actions = torch.squeeze(torch.stack(buffer.actions, dim=0)).detach()
                old_logprobs = torch.squeeze(torch.stack(buffer.logprobs, dim=0)).detach()

                for _ in range(args.k_epochs):
                    _, logprobs, dist_entropy, state_values = policy.get_action_and_value(old_states, old_actions)
                    state_values = torch.squeeze(state_values)
                    
                    ratios = torch.exp(logprobs - old_logprobs)
                    advantages = rewards - state_values.detach()
                    
                    surr1 = ratios * advantages
                    surr2 = torch.clamp(ratios, 1 - args.eps_clip, 1 + args.eps_clip) * advantages
                    
                    # Entropy pushes it to experiment while the distance-reward guides the experiments
                    loss = -torch.min(surr1, surr2) + 0.5 * nn.functional.mse_loss(state_values, rewards) - 0.05 * dist_entropy
                    
                    optimizer.zero_grad()
                    loss.mean().backward()
                    optimizer.step()
                    
                buffer.clear()

            if done:
                break
                
        recent_rewards.append(ep_true_reward)
        moving_avg = sum(recent_rewards) / len(recent_rewards)
        
        if ep % 1 == 0:
            print(f"Episode: {ep} | Steps: {ep_steps} | True Reward: {ep_true_reward:.1f} | Moving Avg (last 50): {moving_avg:.1f}")

    torch.save(policy.state_dict(), args.out)
    print("Training Complete! Saved weights to:", args.out)

if __name__ == "__main__":
    main()

# ---------------------------------------------------------
# EVALUATION POLICY
# ---------------------------------------------------------
_MODEL = None

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _MODEL
    if _MODEL is None:
        _MODEL = ActorCritic()
        submission_dir = os.path.dirname(__file__)
        wpath = os.path.join(submission_dir, "weights_ppo_shaped.pth")
        
        if os.path.exists(wpath):
            _MODEL.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
        else:
            print(f"WARNING: Could not find {wpath}. Using random weights.")
            
        _MODEL.eval()
        
    x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        logits = _MODEL.actor(x)
    return ACTIONS[int(np.argmax(logits.numpy()))]