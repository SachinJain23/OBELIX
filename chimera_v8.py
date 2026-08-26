"""
CHIMERA TRAINER v8.0 — THE LOG-FORENSIC REWRITE
================================================
BASE WEIGHTS : weights_lvl3_fixed_best.pth  ← USE THE V6 BASE, NOT V7 WEIGHTS
               (V7 training regressed from 90% to 63% win rate)
SAVE TO      : weights_v8.pth

RUN:
  python chimera_v8.py --obelix_py obelix.py

═══════════════════════════════════════════════════════════════════════════════
ROOT CAUSE ANALYSIS (from 1334 episodes of v7 logs)
═══════════════════════════════════════════════════════════════════════════════

OBSERVATION 1: ALL catastrophic episodes (-340k score) have Wall=ON and
               stuck% = 53-87%. Math: 85% × 2000 steps × -200 env = -340,000.
               The shaping clip [-15,+8] was IRRELEVANT — raw env -200/step is
               the killer. Shaping played zero role in catastrophic failures.

OBSERVATION 2: EVAL episodes with Wall=OFF win almost always (<300 steps, 0%
               stuck). The base policy is FINE. Wall=ON EVAL episodes fail with
               15-28% stuck, 2000 steps. This is a WALL-ONLY failure mode.

OBSERVATION 3: V7 stuck escape differential was only 7 out of 200:
               Turn: env(-200) + shaping(+3) = -197
               FW:   env(-200) + shaping(-4) = -204
               Differential = 7/200 = 3.5% signal-to-noise.
               Network cannot learn "turn when stuck" from 3.5% signal.
               Result: all stuck actions have nearly equal Q-values → random
               action selection → stays stuck → -200 × 1700 steps = -340k.

OBSERVATION 4: PER alpha=0.6 made ep 411 (-340k) get sampled 209× more than
               normal transitions. This flooded training with wall-failure
               examples, corrupting the wall-free policy too.

OBSERVATION 5: Wall prob=0.40 prevented recovery. Agent couldn't reinforce
               wall-free successes before hitting another wall episode.

═══════════════════════════════════════════════════════════════════════════════
FIXES (v8)
═══════════════════════════════════════════════════════════════════════════════

FIX 1 — STUCK ESCAPE DIFFERENTIAL: 7 → 330
  Turn L22/R22 while stuck: env(-200) + shaping(+180) = -20/step
  FW while stuck:           env(-200) + shaping(-150) = -350/step
  Differential: 330/200 = 165% signal-to-noise. Network will learn clearly.

FIX 2 — ESCAPE BONUS: +300 on first free step after stuck
  When stuck→free: env(-1) + shaping(+300) = +299. Unambiguous positive
  signal for whichever action caused the escape. Directly teaches escape.

FIX 3 — WALL CURRICULUM (most important structural change)
  Ep 0-400:   wall_prob=0.00  Rebuild core find+push on clean episodes
  Ep 400-800: wall_prob=0.15  Gentle wall introduction
  Ep 800-1500: wall_prob=0.28 Moderate wall training
  Ep 1500+:   wall_prob=0.40  Full difficulty
  Rationale: Agent needs 400 clean episodes to reinforce wall-free success
  before being exposed to walls again.

FIX 4 — PER ALPHA: 0.6 → 0.3
  Priority = td_error^0.3. For td_error=340000: priority = 340000^0.3 = 26.
  For normal td_error=50: priority = 50^0.3 = 3.7. Ratio = 7×, not 209×.
  Catastrophic episodes no longer dominate the replay buffer.

FIX 5 — LR: 3e-5 → 5e-6
  Fine-tuning a 90%-win-rate base model needs tiny updates. 3e-5 caused
  catastrophic forgetting visible in the log decline from ep 337 onward.

FIX 6 — GAMMA: 0.995 → 0.99
  With -200/step stuck and gamma=0.995, Q(stuck state) → -40,000 (200/0.005).
  With gamma=0.99, Q(stuck state) → -20,000. More stable, same relative order.

FIX 7 — TARGET SYNC: 1500 → 2000
  With LR=5e-6, parameters change slowly. Syncing every 2000 steps ensures
  the target network reflects genuinely stable parameter estimates.

FIX 8 — BOUNDARY FENCE: -1.5 → -8.0/step
  V7's -1.5 was too weak to prevent wall-hugging in find phase. Restore to
  near-v6 level (-8) but keep it sensor-conditional to avoid find-phase harm.

FIX 9 — CONSECUTIVE TURN PENALTY: REMOVED
  The -1.5 penalty after 5 turns actively discouraged spinning to escape walls.
  When stuck, spinning IS the correct behavior. Penalty removed entirely.

FIX 10 — GRAD CLIP: 5.0 → 2.0
  With LR=5e-6, smaller grad clip prevents any single batch from causing
  large parameter jumps during the scale-mismatch period after loading v6 weights.

FIX 11 — TOTAL REWARD CLIP: [-400, +350] per step
  Prevents extreme Q-targets from any individual transition. The range covers:
  - Worst case: env(-200) + shaping(-150 FW stuck) = -350 → clip at -400 ✓
  - Best case:  env(+2000) + escape(+300) = +2300 → not clipped on win
  - Step with escape: env(-1) + escape(+300) = +299 → not clipped ✓

FIX 12 — USE V6 BASE WEIGHTS
  V7 training regressed from 90% to 63% win rate. The v7 weights are WORSE.
  Loading v6 base (weights_lvl3_fixed_best.pth) restores the 90% starting point.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations
import argparse
import os
import math
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

torch.set_num_threads(os.cpu_count() or 4)

ACTIONS     = ["L45", "L22", "FW", "R22", "R45"]
FRAME_STACK = 32          # Keep 32 — MUST match base weights architecture
OBS_DIM_RAW = 18
OBS_DIM     = 20          # 18 raw + 2 augmented bits
STATE_DIM   = OBS_DIM * FRAME_STACK   # 640 — identical to v6/v7


# ═══════════════════════════════════════════════════════════════════════════════
# OBSERVATION AUGMENTATION  (identical to v6/v7 — weight-compatible)
# ═══════════════════════════════════════════════════════════════════════════════

def augment_obs(raw_obs: np.ndarray,
                push_active: bool,
                boundary_danger: bool) -> np.ndarray:
    return np.append(raw_obs.astype(np.float32),
                     [1.0 if push_active else 0.0,
                      1.0 if boundary_danger else 0.0])


class FrameStackWrapper:
    def __init__(self, env, k: int = FRAME_STACK):
        self.env   = env
        self.k     = k
        self.state = np.zeros(STATE_DIM, dtype=np.float32)

    def _aug_bits(self) -> tuple[bool, bool]:
        push_active = bool(self.env.enable_push)
        bx  = self.env.bot_center_x
        by  = self.env.bot_center_y
        fw  = self.env.frame_size[1]
        fh  = self.env.frame_size[0]
        bot_edge = min(bx - 10, fw - 10 - bx, by - 10, fh - 10 - by)
        boundary_danger = push_active and (bot_edge < self.env.bot_radius + 25)
        return push_active, boundary_danger

    def reset(self, seed=None) -> np.ndarray:
        raw_obs = self.env.reset(seed=seed)
        obs     = augment_obs(raw_obs, False, False)
        self.state[:] = np.tile(obs, self.k)
        return self.state.copy()

    def step(self, action: str, render: bool = False):
        raw_obs, reward, done = self.env.step(action, render=render)
        push_active, boundary_danger = self._aug_bits()
        obs = augment_obs(raw_obs, push_active, boundary_danger)
        self.state[:-OBS_DIM] = self.state[OBS_DIM:]
        self.state[-OBS_DIM:] = obs
        return self.state.copy(), reward, done


# ═══════════════════════════════════════════════════════════════════════════════
# DUELING DDQN — identical architecture to v6/v7 (weight-compatible)
# ═══════════════════════════════════════════════════════════════════════════════

class DuelingDDQN(nn.Module):
    def __init__(self, input_dim: int = STATE_DIM, n_actions: int = 5, hidden_dim: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
        )
        h = hidden_dim // 2
        self.value_stream     = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.advantage_stream = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.shared(x)
        v = self.value_stream(f)
        a = self.advantage_stream(f)
        return v + a - a.mean(dim=1, keepdim=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PRIORITIZED EXPERIENCE REPLAY
# ═══════════════════════════════════════════════════════════════════════════════

class SumTree:
    def __init__(self, capacity: int):
        self.capacity  = capacity
        self.tree      = np.zeros(2 * capacity - 1)
        self.n_entries = 0
        self.write     = 0

    def update(self, idx: int, p: float):
        delta = p - self.tree[idx]
        self.tree[idx] = p
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += delta

    def add(self, p: float):
        self.update(self.write + self.capacity - 1, p)
        self.write     = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def get_batch(self, s_array: np.ndarray):
        idx = np.zeros(len(s_array), dtype=np.int32)
        while True:
            active = idx < (self.capacity - 1)
            if not np.any(active):
                break
            left      = 2 * idx + 1
            right     = left + 1
            left_vals = self.tree[np.where(active, left, 0)]
            mask      = s_array > left_vals
            s_array   = np.where(active & mask, s_array - left_vals, s_array)
            idx       = np.where(active, np.where(mask, right, left), idx)
        return idx, self.tree[idx], idx - self.capacity + 1

    @property
    def total_p(self):
        return self.tree[0]


class PrioritizedReplay:
    # FIX 4: alpha=0.3 (was 0.6). Reduces bad episode dominance from 209× to 7×.
    def __init__(self, cap: int = 500_000, alpha: float = 0.3):
        self.cap          = cap
        self.alpha        = alpha
        self.tree         = SumTree(cap)
        self.max_priority = 1.0
        self.s_buf  = np.zeros((cap, STATE_DIM), dtype=np.float32)
        self.a_buf  = np.zeros(cap, dtype=np.int64)
        self.r_buf  = np.zeros(cap, dtype=np.float32)
        self.s2_buf = np.zeros((cap, STATE_DIM), dtype=np.float32)
        self.d_buf  = np.zeros(cap, dtype=np.float32)

    def add(self, s, a, r, s2, d):
        idx = self.tree.write
        self.s_buf[idx]  = s;  self.a_buf[idx]  = a
        self.r_buf[idx]  = r;  self.s2_buf[idx] = s2;  self.d_buf[idx] = d
        self.tree.add(self.max_priority ** self.alpha)

    def sample(self, batch: int, beta: float = 0.4):
        seg    = self.tree.total_p / batch
        pts    = np.random.uniform(seg * np.arange(batch), seg * (np.arange(batch) + 1))
        t_idx, priorities, d_idx = self.tree.get_batch(pts)
        probs   = priorities / self.tree.total_p
        weights = (self.tree.n_entries * probs) ** (-beta)
        weights /= weights.max()
        return (self.s_buf[d_idx],  self.a_buf[d_idx],  self.r_buf[d_idx],
                self.s2_buf[d_idx], self.d_buf[d_idx],
                t_idx, weights.astype(np.float32))

    def update_priorities(self, t_idxs, td_errors):
        for i, e in zip(t_idxs, td_errors):
            p = float(e) ** self.alpha
            self.max_priority = max(self.max_priority, float(e))
            self.tree.update(i, max(p, self.tree.tree[i] * 0.90))

    def __len__(self):
        return self.tree.n_entries


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def import_obelix(path: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX


def get_wall_prob(ep: int) -> float:
    """
    FIX 3: Wall curriculum. Agent needs wall-free episodes to recover its
    base policy before being exposed to walls again.

    Phase 1 (0-400):   0.00 — Rebuild core find+push skill cleanly
    Phase 2 (400-800): 0.15 — Gentle introduction to walls
    Phase 3 (800-1500):0.28 — Moderate wall training
    Phase 4 (1500+):   0.40 — Full difficulty
    """
    if ep < 400:
        return 0.00
    elif ep < 800:
        return 0.15
    elif ep < 1500:
        return 0.28
    else:
        return 0.40


def get_target_coords(bx, by, tx, ty, walls_on, fw=500):
    """Route bot through the wall gap when walls are present."""
    if not walls_on:
        return tx, ty
    if tx > 260 and bx < 240:
        return (200.0 if bx < 210 else 300.0), 250.0
    elif tx < 240 and bx > 260:
        return (300.0 if bx > 290 else 200.0), 250.0
    return tx, ty


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="CHIMERA v8.0 Trainer")

    # ── I/O ──
    ap.add_argument("--obelix_py",    type=str, required=True)
    ap.add_argument("--weights_file", type=str, default="weights_lvl3_fixed_best.pth",
                    help="USE V6 BASE (weights_lvl3_fixed_best.pth), not v7 weights")
    ap.add_argument("--save_file",    type=str, default="weights_v8.pth")

    # ── Environment ──
    ap.add_argument("--episodes",      type=int,   default=3000)
    ap.add_argument("--max_steps",     type=int,   default=2000)
    ap.add_argument("--difficulty",    type=int,   default=3)
    ap.add_argument("--box_speed",     type=int,   default=2)
    ap.add_argument("--scaling_factor",type=int,   default=5)
    ap.add_argument("--arena_size",    type=int,   default=500)

    # ── Training — all hyperparams with fix rationale ──
    ap.add_argument("--resume",               action="store_true", default=True)
    ap.add_argument("--gamma",                type=float, default=0.99,
                    help="FIX6: 0.995→0.99. Q(stuck)→-20k not -40k. More stable.")
    ap.add_argument("--lr",                   type=float, default=5e-6,
                    help="FIX5: 3e-5→5e-6. Prevents catastrophic forgetting.")
    ap.add_argument("--batch",                type=int,   default=512)
    ap.add_argument("--replay",               type=int,   default=500_000)
    ap.add_argument("--warmup",               type=int,   default=5000)
    ap.add_argument("--target_sync",          type=int,   default=2000,
                    help="FIX7: 1500→2000. Stable targets with tiny LR.")
    ap.add_argument("--eps_start",            type=float, default=0.15)
    ap.add_argument("--eps_end",              type=float, default=0.04)
    ap.add_argument("--eps_decay_episodes",   type=int,   default=2500)
    ap.add_argument("--seed",                 type=int,   default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    # ── Banner ───────────────────────────────────────────────────────────────
    print("=" * 72)
    print("  CHIMERA v8.0  |  LOG-FORENSIC REWRITE")
    print("=" * 72)
    print(f"  Base weights : {args.weights_file}")
    print(f"  Save to      : {args.save_file}")
    print(f"  LR={args.lr}  γ={args.gamma}  batch={args.batch}  "
          f"target_sync={args.target_sync}")
    print(f"  PER alpha=0.3  Wall curriculum: 0%→15%→28%→40%")
    print(f"  Stuck fix: turn=+180 shaping, FW=-150 shaping (diff=330)")
    print(f"  Escape bonus: +300 on stuck→free transition")
    print("=" * 72)

    # ── Networks ─────────────────────────────────────────────────────────────
    OBELIX = import_obelix(args.obelix_py)

    q   = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    tgt = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    steps          = 0
    best_raw_avg   = -float("inf")

    if args.resume and os.path.exists(args.weights_file):
        ckpt = torch.load(args.weights_file, map_location=device, weights_only=True)
        q.load_state_dict(ckpt.get("online_net", ckpt))
        print(f"  ✅ Loaded: {args.weights_file}")
    else:
        print(f"  ⚠️  No weights found — training from scratch")

    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    # FIX 4: alpha=0.3
    opt    = optim.Adam(q.parameters(), lr=args.lr)
    replay = PrioritizedReplay(args.replay, alpha=0.3)
    TRAIN_FREQ = 4

    def eps_schedule(ep: int) -> float:
        if ep >= args.eps_decay_episodes:
            return args.eps_end
        frac = ep / float(args.eps_decay_episodes)
        return args.eps_start - frac * (args.eps_start - args.eps_end)

    recent_raw_returns  = deque(maxlen=100)
    recent_successes    = deque(maxlen=100)

    print()
    print(f"  {'Ep':>5} | {'RawEnv':>9} | {'RawAvg':>9} | {'Win%':>6} | "
          f"{'Steps':>6} | {'eps':>5} | {'Stk%':>5} | {'Exp%':>5} | Wall | WallP")
    print(f"  {'-'*72}")

    # ═════════════════════════════════════════════════════════════════════════
    for ep in range(args.episodes):

        wall_prob = get_wall_prob(ep)
        use_walls = (np.random.rand() < wall_prob)
        is_eval   = (ep > 0 and ep % 25 == 0)
        cur_eps   = 0.02 if is_eval else eps_schedule(ep)

        base_env = OBELIX(
            scaling_factor = args.scaling_factor,
            arena_size     = args.arena_size,
            max_steps      = args.max_steps,
            wall_obstacles = use_walls,
            difficulty     = args.difficulty,
            box_speed      = args.box_speed,
            seed           = args.seed + ep,
        )
        env = FrameStackWrapper(base_env, k=FRAME_STACK)
        s   = env.reset(seed=args.seed + ep)

        # ── Per-episode state ─────────────────────────────────────────────
        ep_raw_ret   = 0.0
        ep_steps     = 0
        visited_grid = np.zeros((25, 25), dtype=bool)
        ir_claimed   = False
        ghost_timer  = 0
        stuck_frames = 0

        fw = base_env.frame_size[1]
        fh = base_env.frame_size[0]

        bot_x = base_env.bot_center_x
        bot_y = base_env.bot_center_y
        box_x = base_env.box_center_x
        box_y = base_env.box_center_y

        target_x, target_y  = get_target_coords(bot_x, bot_y, box_x, box_y, use_walls, fw)
        prev_dist            = math.hypot(bot_x - target_x, bot_y - target_y)
        prev_bound_dist      = None
        prev_was_stuck       = False   # FIX 2: track for escape bonus
        prev_bot_x, prev_bot_y = bot_x, bot_y
        prev_box_x, prev_box_y = box_x, box_y
        prev_action          = "FW"

        # ── Episode loop ──────────────────────────────────────────────────
        for _ in range(args.max_steps):

            # ── Action selection ─────────────────────────────────────────
            if np.random.rand() < cur_eps:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    a = q(torch.as_tensor(s, dtype=torch.float32).unsqueeze(0)) \
                          .argmax(dim=1).item()

            action_str  = ACTIONS[a]
            s2, r, done = env.step(action_str, render=False)
            raw_r       = float(r)

            # ── Read env state ───────────────────────────────────────────
            bot_x = base_env.bot_center_x;  bot_y = base_env.bot_center_y
            box_x = base_env.box_center_x;  box_y = base_env.box_center_y

            is_stuck      = bool(base_env.sensor_feedback[17] > 0)
            sensors_clear = not np.any(base_env.sensor_feedback[:17])
            cur_ir        = bool(base_env.sensor_feedback[16] > 0)
            in_push       = bool(base_env.enable_push)

            if is_stuck:
                stuck_frames += 1

            agent_moved = (abs(bot_x - prev_bot_x) > 0 or abs(bot_y - prev_bot_y) > 0)
            box_moved   = (abs(box_x - prev_box_x) > 0 or abs(box_y - prev_box_y) > 0)

            target_x, target_y = get_target_coords(
                bot_x, bot_y, box_x, box_y, use_walls, fw
            )
            cur_dist = math.hypot(bot_x - target_x, bot_y - target_y)

            # ── Reward shaping ───────────────────────────────────────────
            # DESIGN PRINCIPLE v8:
            # Stuck-related shaping must be PROPORTIONAL to the env's own
            # stuck signal (-200/step). Target differential = ~165% SNR.
            # Non-stuck shaping stays small (env gives -1 to +5, shaping ≤ 3).
            shaping_r = 0.0

            # ════════════════════════════════════════════════════════════
            # FIX 1+2: STUCK HANDLING (the core fix)
            # ════════════════════════════════════════════════════════════
            if is_stuck:
                # Override ALL other shaping with escape signals.
                # Differential = 330 (vs v7's 7). Agent WILL learn to turn.
                if action_str in ["L22", "R22"]:
                    shaping_r = 180.0     # Net: env(-200)+180 = -20/step
                elif action_str in ["L45", "R45"]:
                    shaping_r = 150.0     # Net: env(-200)+150 = -50/step
                elif action_str == "FW":
                    shaping_r = -150.0    # Net: env(-200)-150 = -350/step
                # Largest positive − most negative = 180-(-150) = 330 differential

            else:
                # FIX 2: Escape bonus — fired on FIRST FREE step after stuck
                # Env gives -1 on this step. Shaping +300. Net = +299. Unambiguous.
                if prev_was_stuck:
                    shaping_r += 300.0

                # ── FIND PHASE ───────────────────────────────────────────
                if not in_push:

                    # Grid exploration: new cell reward (decaying floor 0.2)
                    gx = min(24, int(bot_x // 20))
                    gy = min(24, int(bot_y // 20))
                    if not visited_grid[gy, gx]:
                        visited_grid[gy, gx] = True
                        decay = max(0.2, 0.7 * (1.0 - ep_steps / 1800.0))
                        shaping_r += decay

                    # FIX 8: Boundary fence -8/step (was -1.5 in v7, too weak)
                    # Only fires when sensors are clear (agent is blind, no box near)
                    bot_edge = min(bot_x - 10, fw - 10 - bot_x,
                                   bot_y - 10, fh - 10 - bot_y)
                    if bot_edge < 25.0 and sensors_clear:
                        shaping_r -= 8.0

                    # Distance progress toward box (only when blind)
                    if sensors_clear and agent_moved:
                        shaping_r += (prev_dist - cur_dist) * 0.15
                    elif sensors_clear and not agent_moved:
                        shaping_r -= 0.3

                    prev_dist = cur_dist

                # ── PUSH PHASE ───────────────────────────────────────────
                if in_push:
                    bdx = min(box_x - 10, fw - 10 - box_x)
                    bdy = min(box_y - 10, fh - 10 - box_y)
                    cur_bound_dist = min(bdx, bdy)

                    if prev_bound_dist is not None:
                        if box_moved:
                            progress  = prev_bound_dist - cur_bound_dist
                            shaping_r += progress * 0.3   # mild push progress
                        else:
                            shaping_r -= 0.2              # box not moving in push

                    prev_bound_dist = cur_bound_dist

                # ── GHOST TIMER (forward momentum after losing sensor contact) ──
                if not sensors_clear:
                    ghost_timer = 8
                elif ghost_timer > 0:
                    ghost_timer -= 1

                if action_str == "FW" and prev_action == "FW":
                    if not sensors_clear or ghost_timer > 0:
                        shaping_r += 0.2

                # ── IR attachment bonus ──────────────────────────────────
                if cur_ir and not ir_claimed:
                    shaping_r += 12.0
                    ir_claimed = True

                # FIX 9: NO consecutive turn penalty (removed entirely)
                # Spinning is correct when lost. Penalty actively harmed recovery.

            # ── TOTAL REWARD CLIP ─────────────────────────────────────────
            # FIX 11: Hard clip on TOTAL (raw + shaping) to bound Q-targets.
            # Allows strong stuck signals but prevents runaway Q-values.
            #   Worst: env(-200) + shaping(-150) = -350 → ok within [-400, +350]
            #   Escape: env(-1) + shaping(+300) = +299 → ok
            #   Win: env(+2000) → stays at +2000 (not clipped)
            total_r = float(np.clip(raw_r + shaping_r, -400.0, 350.0))

            # For success terminal step, preserve the full +2000 signal
            if done and raw_r > 1000:
                total_r = raw_r   # Don't clip the win reward

            ep_raw_ret += raw_r
            ep_steps   += 1
            prev_was_stuck = is_stuck
            prev_action    = action_str
            prev_bot_x, prev_bot_y = bot_x, bot_y
            prev_box_x, prev_box_y = box_x, box_y

            # ── Store + train ─────────────────────────────────────────────
            if not is_eval:
                replay.add(s, a, total_r, s2, float(done))
                steps += 1

                if (steps % TRAIN_FREQ == 0 and
                        len(replay) >= max(args.warmup, args.batch)):

                    beta = min(1.0, 0.4 + steps * 0.6 / 5_000_000)
                    sb, ab, rb, s2b, db, t_idx, wts = replay.sample(args.batch, beta)

                    sb_t  = torch.as_tensor(sb,  dtype=torch.float32)
                    ab_t  = torch.as_tensor(ab,  dtype=torch.int64)
                    rb_t  = torch.as_tensor(rb,  dtype=torch.float32)
                    s2b_t = torch.as_tensor(s2b, dtype=torch.float32)
                    db_t  = torch.as_tensor(db,  dtype=torch.float32)
                    wts_t = torch.as_tensor(wts, dtype=torch.float32)

                    with torch.no_grad():
                        next_a   = q(s2b_t).argmax(dim=1)
                        next_val = tgt(s2b_t).gather(1, next_a.unsqueeze(1)).squeeze(1)
                        y = rb_t + args.gamma * (1.0 - db_t) * next_val

                    pred    = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                    td_errs = torch.abs(pred - y).detach().numpy()
                    replay.update_priorities(t_idx, td_errs + 1e-5)

                    loss = (wts_t * nn.functional.smooth_l1_loss(
                        pred, y, reduction="none")).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    # FIX 10: grad clip 5→2 (fine-tuning with tiny LR)
                    nn.utils.clip_grad_norm_(q.parameters(), 2.0)
                    opt.step()

                    # FIX 7: target sync 1500→2000
                    if steps % args.target_sync == 0:
                        tgt.load_state_dict(q.state_dict())

            s = s2
            if done:
                break

        # ── End-of-episode reporting ──────────────────────────────────────
        is_win    = 1 if ep_steps < args.max_steps else 0
        stuck_pct = (stuck_frames / max(1, ep_steps)) * 100.0
        exp_pct   = (np.sum(visited_grid) / 625.0) * 100.0

        wall_label = f"ON ({wall_prob:.0%})" if use_walls else f"OFF({wall_prob:.0%})"

        if is_eval:
            print(f"  {'EVAL':>5} | {ep_raw_ret:>9.0f} | {'---':>9} | {'---':>6} | "
                  f"{ep_steps:>6} | {'---':>5} | {stuck_pct:>4.1f}% | "
                  f"{exp_pct:>4.1f}% | {wall_label}")
        else:
            recent_successes.append(is_win)
            recent_raw_returns.append(ep_raw_ret)
            raw_avg  = np.mean(recent_raw_returns)
            win_rate = (sum(recent_successes) / len(recent_successes)) * 100.0

            print(f"  {ep+1:>5} | {ep_raw_ret:>9.0f} | {raw_avg:>9.0f} | "
                  f"{win_rate:>5.1f}% | {ep_steps:>6} | {cur_eps:>5.3f} | "
                  f"{stuck_pct:>4.1f}% | {exp_pct:>4.1f}% | {wall_label}")

            # Save based on RAW env reward (what Codabench measures)
            if ep >= 100 and raw_avg > best_raw_avg:
                best_raw_avg = raw_avg
                best_name = args.save_file.replace(".pth", "_best.pth")
                torch.save(q.state_dict(), best_name)
                print(f"  ★ NEW BEST raw avg = {best_raw_avg:.0f} → {best_name}")

            if (ep + 1) % 100 == 0:
                torch.save(q.state_dict(), args.save_file)
                print(f"  ✓ Checkpoint → {args.save_file}  "
                      f"(wall_prob={wall_prob:.2f}, win={win_rate:.1f}%)")

    torch.save(q.state_dict(), args.save_file)
    print(f"\n  Training complete. → {args.save_file}")
    print(f"  Best raw-env avg: {best_raw_avg:.0f}")

    # ── Expected progression guide ────────────────────────────────────────
    print("""
  Expected training progression:
  ────────────────────────────────────────────────────────────────
  Ep 0-100   : Win rate 88-92% (loading v6 base, wall-free warmup)
  Ep 100-400 : Win rate 92-95% (mastering find+push cleanly)
  Ep 400-600 : Win rate 87-92% (wall introduction, slight dip normal)
  Ep 600-1000: Win rate 90-94% (agent learns wall navigation)
  Ep 1000+   : Win rate 93-96% (full difficulty, stable plateau)

  WHAT TO WATCH:
  - Stuck% should drop week-over-week: 20% → 10% → 5% → <3%
  - ON wall EVAL episodes should improve after ep 600
  - Best raw_avg should trend toward positive territory
  ────────────────────────────────────────────────────────────────
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# INFERENCE POLICY  (Codabench submission — put in agent.py)
# ═══════════════════════════════════════════════════════════════════════════════

_MODEL      = None
_EVAL_STATE = None
_EVAL_STEP  = 0
_PUSH_INF   = False   # Sticky push detection (FIX from v7 inference mismatch)


def _augment_obs_inference(raw_obs: np.ndarray) -> np.ndarray:
    global _PUSH_INF

    cur_ir = bool(raw_obs[16] > 0)
    stuck  = bool(raw_obs[17] > 0)

    # Sticky: set True on first IR hit, never reset within episode.
    # This mirrors training exactly (enable_push is permanent once set).
    if cur_ir:
        _PUSH_INF = True

    boundary_danger = _PUSH_INF and stuck

    return np.append(raw_obs.astype(np.float32),
                     [1.0 if _PUSH_INF else 0.0,
                      1.0 if boundary_danger else 0.0])


def policy(obs: np.ndarray, rng=None) -> str:
    """
    Called by Codabench evaluator at every step.
    Returns one of: "L45", "L22", "FW", "R22", "R45"
    """
    global _MODEL, _EVAL_STATE, _EVAL_STEP, _PUSH_INF

    if _MODEL is None:
        _MODEL = DuelingDDQN()
        base   = os.path.dirname(os.path.abspath(__file__))
        # Priority: v8 best → v8 checkpoint → v6 fallback (NOT v7 which regressed)
        for fname in [
            "weights_v8_best.pth",
            "weights_v8.pth",
            "weights_lvl3_fixed_best.pth",
        ]:
            p = os.path.join(base, fname)
            if os.path.exists(p):
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
                _MODEL.load_state_dict(ckpt.get("online_net", ckpt))
                print(f"[policy] Loaded: {fname}")
                break
        _MODEL.eval()

    # Episode reset detection (Codabench calls policy() across episodes)
    if _EVAL_STEP >= 2000:
        _EVAL_STATE = None
        _EVAL_STEP  = 0
        _PUSH_INF   = False

    _EVAL_STEP += 1

    aug = _augment_obs_inference(obs)

    if _EVAL_STATE is None:
        _EVAL_STATE = np.tile(aug, FRAME_STACK).astype(np.float32)
    else:
        _EVAL_STATE[:-OBS_DIM] = _EVAL_STATE[OBS_DIM:]
        _EVAL_STATE[-OBS_DIM:] = aug

    with torch.no_grad():
        qs = _MODEL(
            torch.from_numpy(_EVAL_STATE).unsqueeze(0)
        ).squeeze(0).numpy()

    return ACTIONS[int(np.argmax(qs))]


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
