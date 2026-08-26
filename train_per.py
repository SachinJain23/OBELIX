"""Offline trainer: Dueling Double DQN + Prioritized Experience Replay (PER) for OBELIX.

Run locally to create weights_per.pth, then submit train_per.py + weights_per.pth.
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

# ---------------------------------------------------------
# 1. DUELING NETWORK ARCHITECTURE
# ---------------------------------------------------------
class DuelingDQN(nn.Module):
    def __init__(self, in_dim=18, n_actions=5):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU()
        )
        self.value_stream = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        )

    def forward(self, x):
        features = self.feature(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        # Q(s,a) = V(s) + (A(s,a) - mean(A))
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
        # New experiences get max priority so they are guaranteed to be sampled at least once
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
        
        # Calculate probabilities P(i) = p_i^alpha / sum(p^alpha)
        probs = prios ** self.alpha
        probs /= probs.sum()

        idx = np.random.choice(len(self.buf), size=batch, replace=False, p=probs)
        
        # Calculate Importance Sampling (IS) weights
        total = len(self.buf)
        weights = (total * probs[idx]) ** (-beta)
        weights /= weights.max()  # Normalize for stability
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
    ap.add_argument("--out", type=str, default="weights_per.pth") # New weight file
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=5e-4) # Slightly lower LR for stability with PER
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--replay", type=int, default=100000)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--target_sync", type=int, default=2000)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    OBELIX = import_obelix(args.obelix_py)

    q = DuelingDQN()
    tgt = DuelingDQN()
    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    opt = optim.Adam(q.parameters(), lr=args.lr)
    replay = PrioritizedReplay(args.replay, alpha=0.6)
    steps = 0

    def eps_by_step(t):
        if t >= args.eps_decay_steps:
            return args.eps_end
        frac = t / args.eps_decay_steps
        return args.eps_start + frac * (args.eps_end - args.eps_start)

    for ep in range(args.episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=args.wall_obstacles,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=args.seed + ep,
        )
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

            if len(replay) >= max(args.warmup, args.batch):
                # Anneal beta from 0.4 to 1.0 over training
                beta = min(1.0, 0.4 + steps * (1.0 - 0.4) / args.eps_decay_steps)
                sb, ab, rb, s2b, db, idx_b, weights_b = replay.sample(args.batch, beta=beta)
                
                sb_t = torch.tensor(sb)
                ab_t = torch.tensor(ab)
                rb_t = torch.tensor(rb)
                s2b_t = torch.tensor(s2b)
                db_t = torch.tensor(db)
                weights_t = torch.tensor(weights_b)

                # Double DQN logic for Target
                with torch.no_grad():
                    next_q = q(s2b_t)
                    next_a = torch.argmax(next_q, dim=1)
                    next_q_tgt = tgt(s2b_t)
                    next_val = next_q_tgt.gather(1, next_a.unsqueeze(1)).squeeze(1)
                    y = rb_t + args.gamma * (1.0 - db_t) * next_val

                # Online Network Q-value
                pred = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                
                # Update PER priorities based on TD Error
                td_errors = torch.abs(pred - y).detach().cpu().numpy()
                replay.update_priorities(idx_b, td_errors + 1e-5) # 1e-5 prevents 0 priority

                # Calculate IS Weighted Loss
                loss = (weights_t * nn.functional.smooth_l1_loss(pred, y, reduction="none")).mean()

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.0)
                opt.step()

                if steps % args.target_sync == 0:
                    tgt.load_state_dict(q.state_dict())

            if done:
                break

        if (ep + 1) % 1 == 0:  
            print(f"Episode {ep+1}/{args.episodes} return={ep_ret:.1f} eps={eps_by_step(steps):.3f} replay={len(replay)}")

    torch.save(q.state_dict(), args.out)
    print("Training Complete! Saved weights to:", args.out)

if __name__ == "__main__":
    main()

# ---------------------------------------------------------
# EVALUATION POLICY: For Codabench & evaluate.py
# ---------------------------------------------------------
_MODEL = None

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _MODEL
    if _MODEL is None:
        _MODEL = DuelingDQN()
        submission_dir = os.path.dirname(__file__)
        wpath = os.path.join(submission_dir, "weights_per.pth")
        
        if os.path.exists(wpath):
            _MODEL.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
        else:
            print(f"WARNING: Could not find {wpath}. Model will use random initialized weights!")
            
        _MODEL.eval()
        
    x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        qs = _MODEL(x).squeeze(0).numpy()
    return ACTIONS[int(np.argmax(qs))]