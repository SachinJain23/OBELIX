"""Offline trainer: Dueling Double DQN + Prioritized Experience Replay (PER) + Frame Stacking for OBELIX.

Run locally to create weights_per_stack.pth, then submit train_per.py + weights_per_stack.pth.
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
FRAME_STACK = 16  # Represents memory of 360-degree sweeps + forward movements
OBS_DIM = 18

# ---------------------------------------------------------
# 0. FRAME STACK WRAPPER
# ---------------------------------------------------------
class FrameStackWrapper:
    def __init__(self, env, k=16):
        self.env = env
        self.k = k
        self.frames = deque([], maxlen=k)
        
    def reset(self, seed=None):
        obs = self.env.reset(seed=seed)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._get_obs()
        
    def step(self, action, render=False):
        obs, reward, done = self.env.step(action, render=render)
        self.frames.append(obs)
        return self._get_obs(), reward, done
        
    def _get_obs(self):
        # Flatten the k frames into a single 1D array
        return np.concatenate(self.frames)

# ---------------------------------------------------------
# 1. DUELING NETWORK ARCHITECTURE
# ---------------------------------------------------------
class DuelingDQN(nn.Module):
    # Upgraded in_dim to 288 (18 bits * 16 frames) and widened hidden layers
    def __init__(self, in_dim=(OBS_DIM * FRAME_STACK), n_actions=5):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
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

class Transition:
    def __init__(self, s: np.ndarray, a: int, r: float, s2: np.ndarray, done: bool):
        self.s = s
        self.a = a
        self.r = r
        self.s2 = s2
        self.done = done

# ---------------------------------------------------------
# 2. PRIORITIZED EXPERIENCE REPLAY (PER)
# ---------------------------------------------------------
class PrioritizedReplay:
    def __init__(self, cap: int = 100_000, alpha: float = 0.6):
        self.cap = cap
        self.alpha = alpha
        self.buf = []
        self.priorities = np.zeros((cap,), dtype=np.float32)
        self.pos = 0

    def add(self, t: Transition):
        max_prio = self.priorities.max() if self.buf else 1.0
        if len(self.buf) < self.cap:
            self.buf.append(t)
        else:
            self.buf[self.pos] = t
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.cap

    def sample(self, batch: int, beta: float = 0.4):
        if len(self.buf) == self.cap:
            prios = self.priorities
        else:
            prios = self.priorities[:len(self.buf)]
        
        probs = prios ** self.alpha
        probs /= probs.sum()

        idx = np.random.choice(len(self.buf), size=batch, replace=False, p=probs)
        
        total = len(self.buf)
        weights = (total * probs[idx]) ** (-beta)
        weights /= weights.max()
        weights = np.array(weights, dtype=np.float32)

        items = [self.buf[i] for i in idx]
        s = np.stack([it.s for it in items]).astype(np.float32)
        a = np.array([it.a for it in items], dtype=np.int64)
        r = np.array([it.r for it in items], dtype=np.float32)
        s2 = np.stack([it.s2 for it in items]).astype(np.float32)
        d = np.array([it.done for it in items], dtype=np.float32)
        
        return s, a, r, s2, d, idx, weights

    def update_priorities(self, batch_indices, batch_priorities):
        for idx, prio in zip(batch_indices, batch_priorities):
            self.priorities[idx] = prio

    def __len__(self): return len(self.buf)

def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="weights_per_stack.pth") 
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    # Resume Arguments
    ap.add_argument("--resume", action="store_true", help="Load existing weights from --out file")
    ap.add_argument("--resume_steps", type=int, default=0, help="Number of steps already taken (for epsilon decay)")

    # Tuned Hyperparameters
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--replay", type=int, default=100_000)
    ap.add_argument("--warmup", type=int, default=10000) 
    ap.add_argument("--target_sync", type=int, default=4000) 
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=500000) 
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    OBELIX = import_obelix(args.obelix_py)

    q = DuelingDQN()
    tgt = DuelingDQN()

    # --- RESUME LOGIC ---
    steps = 0
    if args.resume and os.path.exists(args.out):
        print(f"Loading existing weights from {args.out}...")
        q.load_state_dict(torch.load(args.out, map_location="cpu", weights_only=True))
        steps = args.resume_steps
        print(f"Resuming at step {steps}. Note: Replay buffer starts empty but will fill quickly.")
    
    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    opt = optim.Adam(q.parameters(), lr=args.lr)
    replay = PrioritizedReplay(args.replay, alpha=0.6)

    def eps_by_step(t):
        if t >= args.eps_decay_steps:
            return args.eps_end
        frac = t / args.eps_decay_steps
        return args.eps_start + frac * (args.eps_end - args.eps_start)

    # --- REWARD TRACKERS ---
    cumulative_total_reward = 0.0
    recent_returns = deque(maxlen=100)

    for ep in range(args.episodes):
        # Initialize and WRAP the environment
        base_env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=args.wall_obstacles,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=args.seed + ep,
        )
        env = FrameStackWrapper(base_env, k=FRAME_STACK)
        
        s = env.reset(seed=args.seed + ep)
        ep_ret = 0.0

        for _ in range(args.max_steps):
            eps = eps_by_step(steps)
            if np.random.rand() < eps:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    qs = q(torch.tensor(s, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
                a = int(np.argmax(qs))

            s2, r, done = env.step(ACTIONS[a], render=False)
            s2 = s2.copy()
            ep_ret += float(r)
            replay.add(Transition(s=s, a=a, r=float(r), s2=s2, done=bool(done)))
            s = s2
            steps += 1

            # Only train if buffer has enough, OR if we are resuming (we still want to fill a bit first)
            if len(replay) >= max(args.warmup, args.batch):
                beta = min(1.0, 0.4 + steps * (1.0 - 0.4) / args.eps_decay_steps)
                sb, ab, rb, s2b, db, idx_b, weights_b = replay.sample(args.batch, beta=beta)
                
                sb_t = torch.tensor(sb)
                ab_t = torch.tensor(ab)
                rb_t = torch.tensor(rb)
                s2b_t = torch.tensor(s2b)
                db_t = torch.tensor(db)
                weights_t = torch.tensor(weights_b)

                # Double DQN logic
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

        # --- UPDATE TRACKERS ---
        cumulative_total_reward += ep_ret
        recent_returns.append(ep_ret)
        avg_100 = np.mean(recent_returns)

        if (ep + 1) % 1 == 0:  
            print(f"Ep {ep+1}/{args.episodes} | Ret: {ep_ret:.1f} | Avg(100): {avg_100:.1f} | Cumul: {cumulative_total_reward:.1f} | eps: {eps_by_step(steps):.3f} | steps: {steps}")

        # Save weights every 100 episodes just to be safe
        if (ep + 1) % 100 == 0:
            torch.save(q.state_dict(), args.out)

    torch.save(q.state_dict(), args.out)
    print("Training Complete! Saved weights to:", args.out)

if __name__ == "__main__":
    main()

# ---------------------------------------------------------
# EVALUATION POLICY: For Codabench & evaluate.py
# ---------------------------------------------------------
_MODEL = None
_EVAL_FRAMES = None # Global evaluation frame stack memory

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _MODEL, _EVAL_FRAMES
    
    # 1. Initialize Model
    if _MODEL is None:
        _MODEL = DuelingDQN()
        submission_dir = os.path.dirname(__file__)
        wpath = os.path.join(submission_dir, "weights_per_stack.pth")
        
        if os.path.exists(wpath):
            _MODEL.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
        else:
            print(f"WARNING: Could not find {wpath}. Model will use random initialized weights!")
            
        _MODEL.eval()

    # 2. Maintain Frame Stack during Evaluation 
    if _EVAL_FRAMES is None:
        _EVAL_FRAMES = deque([obs for _ in range(FRAME_STACK)], maxlen=FRAME_STACK)
    else:
        _EVAL_FRAMES.append(obs)
        
    stacked_obs = np.concatenate(_EVAL_FRAMES)
        
    x = torch.from_numpy(stacked_obs.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        qs = _MODEL(x).squeeze(0).numpy()
    return ACTIONS[int(np.argmax(qs))]