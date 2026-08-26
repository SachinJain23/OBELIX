"""Offline trainer: Dueling Double DQN + Prioritized Experience Replay (SumTree) + Advanced Frame Stacking.

Run locally to create weights_per_stack_shaped.pth, then submit train_per_fs1.py + weights_per_stack_shaped_best.pth.
"""

from __future__ import annotations
import argparse
import random
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
FRAME_STACK = 32  # Deep spatial/temporal memory
OBS_DIM = 18
STATE_DIM = OBS_DIM * FRAME_STACK

# ---------------------------------------------------------
# 0. HYPER-OPTIMIZED FRAME STACK WRAPPER (Sliding Array)
# ---------------------------------------------------------
class FrameStackWrapper:
    def __init__(self, env, k=32):
        self.env = env
        self.k = k
        self.raw_frames = deque([], maxlen=k) # Lightweight queue for FSM logic
        self.state = np.zeros(STATE_DIM, dtype=np.float32) # Pre-allocated memory
        self.consecutive_stuck_turns = 0 
        
    def reset(self, seed=None):
        self.consecutive_stuck_turns = 0
        obs = self.env.reset(seed=seed)
        
        # Fill raw frames and tile the initial observation fast
        for _ in range(self.k):
            self.raw_frames.append(obs)
        self.state[:] = np.tile(obs, self.k)
        
        return self.state
        
    def step(self, action, render=False):
        was_stuck = bool(self.raw_frames[-1][17]) if len(self.raw_frames) > 0 else False
        obs, reward, done = self.env.step(action, render=render)
        is_currently_stuck = bool(obs[17])
        
        # TRANSITION REWARD SHAPING
        if was_stuck and is_currently_stuck:
            if action != "FW":
                if self.consecutive_stuck_turns < 8:
                    reward += 200.0 
                    self.consecutive_stuck_turns += 1
                else:
                    reward += 150.0 
            else:
                reward += 150.0 
                self.consecutive_stuck_turns = 0
                
        elif was_stuck and not is_currently_stuck:
            reward += 100.0 
            self.consecutive_stuck_turns = 0
        else:
            self.consecutive_stuck_turns = 0
                
        self.raw_frames.append(obs)
        
        # Fast memory slide (no concatenation)
        self.state[:-OBS_DIM] = self.state[OBS_DIM:]
        self.state[-OBS_DIM:] = obs
        
        return self.state, reward, done

# ---------------------------------------------------------
# 1. DUELING NETWORK ARCHITECTURE
# ---------------------------------------------------------
class DuelingDQN(nn.Module):
    def __init__(self, in_dim=STATE_DIM, n_actions=5):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        )

    def forward(self, x):
        features = self.feature(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        return values + (advantages - advantages.mean(dim=1, keepdim=True))

# ---------------------------------------------------------
# 2. PARALLEL SUMTREE PER (Lightning Fast Array Slicing)
# ---------------------------------------------------------
class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.n_entries = 0
        self.write = 0

    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def add(self, p):
        idx = self.write + self.capacity - 1
        self.update(idx, p)
        self.write += 1
        if self.write >= self.capacity:
            self.write = 0
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def get(self, s):
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], data_idx

    @property
    def total_p(self):
        return self.tree[0]

class PrioritizedReplay:
    def __init__(self, cap: int = 100_000, alpha: float = 0.6):
        self.cap = cap
        self.alpha = alpha
        self.tree = SumTree(cap)
        self.max_priority = 1.0
        
        # Pre-allocated parallel arrays (Removes object overhead & stacking)
        self.s_buf = np.zeros((cap, STATE_DIM), dtype=np.float32)
        self.a_buf = np.zeros(cap, dtype=np.int64)
        self.r_buf = np.zeros(cap, dtype=np.float32)
        self.s2_buf = np.zeros((cap, STATE_DIM), dtype=np.float32)
        self.d_buf = np.zeros(cap, dtype=np.float32)

    def add(self, s, a, r, s2, d):
        idx = self.tree.write
        self.s_buf[idx] = s
        self.a_buf[idx] = a
        self.r_buf[idx] = r
        self.s2_buf[idx] = s2
        self.d_buf[idx] = d
        
        p = self.max_priority ** self.alpha
        self.tree.add(p)

    def sample(self, batch: int, beta: float = 0.4):
        batch_idx = np.empty(batch, dtype=np.int32)
        data_idxs = np.empty(batch, dtype=np.int32)
        priorities = np.empty(batch, dtype=np.float32)

        segment = self.tree.total_p / batch

        # Vectorized segments 
        points = np.random.uniform(
            [segment * i for i in range(batch)], 
            [segment * (i + 1) for i in range(batch)]
        )

        for i in range(batch):
            idx, p, data_idx = self.tree.get(points[i])
            batch_idx[i] = idx
            priorities[i] = p
            data_idxs[i] = data_idx

        probs = priorities / self.tree.total_p
        total = self.tree.n_entries
        
        weights = (total * probs) ** (-beta)
        weights /= weights.max()
        batch_weights = weights.astype(np.float32)

        # Instant memory slicing (No slow np.stack loops!)
        s = self.s_buf[data_idxs]
        act = self.a_buf[data_idxs]
        r = self.r_buf[data_idxs]
        s2 = self.s2_buf[data_idxs]
        d = self.d_buf[data_idxs]

        return s, act, r, s2, d, batch_idx, batch_weights

    def update_priorities(self, batch_indices, batch_priorities):
        for idx, prio in zip(batch_indices, batch_priorities):
            self.max_priority = max(self.max_priority, prio)
            self.tree.update(idx, prio ** self.alpha)

    def __len__(self): return self.tree.n_entries

# ---------------------------------------------------------
# MAIN TRAINING LOOP
# ---------------------------------------------------------
def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="weights_per_stack_shaped.pth") 
    
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--max_steps", type=int, default=2000) 
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    ap.add_argument("--resume", action="store_true", help="Load existing weights")
    ap.add_argument("--resume_steps", type=int, default=0, help="Steps already taken")

    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--batch", type=int, default=256)
    
    ap.add_argument("--replay", type=int, default=600000) 
    ap.add_argument("--warmup", type=int, default=20000) 
    ap.add_argument("--target_sync", type=int, default=4000) 
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=1500000) 
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Training on Device: {device}")

    OBELIX = import_obelix(args.obelix_py)

    q = DuelingDQN().to(device)
    tgt = DuelingDQN().to(device)

    steps = 0
    if args.resume and os.path.exists(args.out):
        print(f"Loading existing weights from {args.out}...")
        q.load_state_dict(torch.load(args.out, map_location=device, weights_only=True))
        steps = args.resume_steps
        print(f"Resuming at step {steps}.")
    
    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    opt = optim.Adam(q.parameters(), lr=args.lr)
    replay = PrioritizedReplay(args.replay, alpha=0.6)

    def eps_by_step(t):
        if t >= args.eps_decay_steps:
            return args.eps_end
        frac = t / args.eps_decay_steps
        return args.eps_start + frac * (args.eps_end - args.eps_start)

    cumulative_total_reward = 0.0
    recent_returns = deque(maxlen=50) 
    best_avg_score = -float('inf')

    # Train every 8 steps
    TRAIN_FREQ = 8

    for ep in range(args.episodes):
        use_walls_this_episode = np.random.rand() < 0.70 

        base_env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=use_walls_this_episode,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=args.seed + ep,
        )
        env = FrameStackWrapper(base_env, k=FRAME_STACK)
        
        s = env.reset(seed=args.seed + ep)
        ep_ret = 0.0
        ep_steps = 0

        for _ in range(args.max_steps):
            eps = eps_by_step(steps)
            if np.random.rand() < eps:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    # Zero-Copy Tensor Creation!
                    s_t = torch.from_numpy(s).unsqueeze(0).to(device)
                    qs = q(s_t).squeeze(0).cpu().numpy()
                a = int(np.argmax(qs))

            s2, r, done = env.step(ACTIONS[a], render=False)
            ep_ret += float(r)
            
            # Pass individual parameters directly to the fast buffer
            replay.add(s, a, float(r), s2.copy(), float(done))
            s = s2.copy()
            
            steps += 1
            ep_steps += 1

            if steps % TRAIN_FREQ == 0 and len(replay) >= max(args.warmup, args.batch):
                beta = min(1.0, 0.4 + steps * (1.0 - 0.4) / args.eps_decay_steps)
                sb, ab, rb, s2b, db, idx_b, weights_b = replay.sample(args.batch, beta=beta)
                
                # Zero-Copy Tensor Conversions
                sb_t = torch.from_numpy(sb).to(device)
                ab_t = torch.from_numpy(ab).to(device)
                rb_t = torch.from_numpy(rb).to(device)
                s2b_t = torch.from_numpy(s2b).to(device)
                db_t = torch.from_numpy(db).to(device)
                weights_t = torch.from_numpy(weights_b).to(device)

                with torch.no_grad():
                    next_q = q(s2b_t)
                    next_a = torch.argmax(next_q, dim=1)
                    next_q_tgt = tgt(s2b_t)
                    next_val = next_q_tgt.gather(1, next_a.unsqueeze(1)).squeeze(1)
                    y = rb_t + args.gamma * (1.0 - db_t) * next_val

                pred = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                
                td_errors = torch.abs(pred - y).detach().cpu().numpy()
                replay.update_priorities(idx_b, td_errors + 1e-5)

                loss = (weights_t * nn.functional.smooth_l1_loss(pred, y, reduction="none")).mean()

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.0)
                opt.step()

                if steps % args.target_sync == 0:
                    tgt.load_state_dict(q.state_dict())

            if done:
                break

        cumulative_total_reward += ep_ret
        recent_returns.append(ep_ret)
        avg_50 = np.mean(recent_returns)

        if (ep + 1) % 1 == 0:  
            print(f"Ep {ep+1}/{args.episodes} | Ret: {ep_ret:.1f} | Avg(50): {avg_50:.1f} | Cumul: {cumulative_total_reward:.1f} | eps: {eps_by_step(steps):.3f} | EpSteps: {ep_steps}")

        if ep >= 50 and avg_50 > best_avg_score:
            best_avg_score = avg_50
            best_file_name = args.out.replace(".pth", "_best.pth")
            torch.save(q.state_dict(), best_file_name)
            print(f"   --> 🌟 NEW HIGH SCORE: {best_avg_score:.1f}! Saved to {best_file_name}")

        if (ep + 1) % 50 == 0:
            torch.save(q.state_dict(), args.out)
            print(f"   --> 💾 Saved regular checkpoint to {args.out}")

    torch.save(q.state_dict(), args.out)
    print("Training Complete! Saved final weights to:", args.out)

if __name__ == "__main__":
    main()

# ---------------------------------------------------------
# EVALUATION POLICY
# ---------------------------------------------------------
_MODEL = None
_EVAL_STATE = None 
_LAST_OBS = None 

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _MODEL, _EVAL_STATE, _LAST_OBS
    
    if _MODEL is None:
        _MODEL = DuelingDQN()
        submission_dir = os.path.dirname(__file__)
        wpath = os.path.join(submission_dir, "weights_per_stack_shaped_best.pth")
        
        if os.path.exists(wpath):
            _MODEL.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
        else:
            print(f"WARNING: Could not find {wpath}. Trying fallback...")
            fallback_wpath = os.path.join(submission_dir, "weights_per_stack_shaped.pth")
            if os.path.exists(fallback_wpath):
                _MODEL.load_state_dict(torch.load(fallback_wpath, map_location="cpu", weights_only=True))
            else:
                print("WARNING: No weights found at all.")
            
        _MODEL.eval()

    # Teleportation Heuristic
    if _LAST_OBS is not None:
        sensor_jump = np.linalg.norm(obs[:16] - _LAST_OBS[:16])
        if sensor_jump > 2.0:  
            _EVAL_STATE = None 
            
    _LAST_OBS = obs.copy()

    # Fast Sliding Window for Evaluation
    if _EVAL_STATE is None:
        _EVAL_STATE = np.tile(obs, FRAME_STACK).astype(np.float32)
    else:
        _EVAL_STATE[:-OBS_DIM] = _EVAL_STATE[OBS_DIM:]
        _EVAL_STATE[-OBS_DIM:] = obs
        
    x = torch.from_numpy(_EVAL_STATE).unsqueeze(0)
    with torch.no_grad():
        qs = _MODEL(x).squeeze(0).numpy()
    return ACTIONS[int(np.argmax(qs))]