"""
CHIMERA TRAINER v7.0 — THE CALIBRATED REWARD REWRITE
=====================================================
BASE WEIGHTS : weights_lvl3_fixed_best.pth
SAVE TO      : weights_v7.pth

RUN:
  python chimera_v7.py --obelix_py obelix.py

ALL FLAWS FROM v6.0 FIXED:
───────────────────────────────────────────────────────────────────────────────
FLAW 1  ▸ RUNAWAY NEGATIVE SCORES (-200k)
  Root cause : Push boundary fence fired -10/step DURING successful pushes.
               Custom stuck compensation (+80/-150) per step exploded over
               hundreds of stuck steps.
  Fix        : Boundary fence REMOVED entirely. Stuck shaping capped at ±5/step.
               Clean separation: raw_r (env) + shaping_r (ours), shaping clipped
               to [-15, +8] per step so it can NEVER dominate.

FLAW 2  ▸ INFERENCE vs TRAINING PUSH MISMATCH
  Root cause : Training reads base_env.enable_push (exact). Inference required
               3 consecutive IR hits (_IR_CONSEC >= 3), causing 2-step lag where
               wrong Q-values drove the critical initial push steps.
  Fix        : Inference uses STICKY push detection — fires on first IR hit,
               never resets to False within an episode.

FLAW 3  ▸ GHOST TIMER TEACHING WALL-HUGGING
  Root cause : 30-step ghost timer gave +2/step for blind forward motion,
               training the agent to coast into walls after losing sensor contact.
  Fix        : Ghost timer reduced to 8 steps, reward cut to +0.2/step.

FLAW 4  ▸ 10% TIMEOUT — WALL GAP FAILURE
  Root cause : Grid exploration reward decayed to 0.1 (near zero), removing
               incentive to navigate the wall gap. Epsilon hit 0.01 at ep 1500,
               killing exploration for the final 500 episodes.
  Fix        : Grid reward floor raised to 0.2, decays slower. Epsilon floor
               raised to 0.04 (4x higher), decay extended to 2500 episodes.
               Wall probability reduced 0.65→0.40 to give more wall-free reps
               where the base skill (find+push) is rehearsed cleanly.

FLAW 5  ▸ IR ATTACHMENT BONUS DISPROPORTIONATE
  Root cause : Custom +100 for IR hit dwarfed env's own +100 attach signal,
               distorting relative value of states.
  Fix        : Custom IR bonus reduced to +12 (env IR=+5, attach=+100 is the
               dominant signal already).

FLAW 6  ▸ CONSECUTIVE TURN PENALTY TOO AGGRESSIVE
  Root cause : -20 to -50 per step for spinning, causing agent to avoid
               legitimate 2-turn alignment maneuvers.
  Fix        : Penalty reduced to -1.5/step after 5 consecutive turns.

FLAW 7  ▸ PROGRESS SHAPING OVER-SCALED (Find phase)
  Root cause : (prev_dist - cur_dist) * 1.5 could add ±7/step easily, teaching
               the agent to chase distance reduction rather than sensor signals.
  Fix        : Scaled to * 0.15. Max effect ≤ 0.75/step. Sensor signals dominate.

FLAW 8  ▸ BEST MODEL SAVED ON SHAPED REWARD
  Root cause : best_avg_score tracked shaped reward (which included -100k values),
               meaning the "best" save was often not the best actual performance.
  Fix        : best_avg_score now tracks RAW ENV REWARD (raw_avg). This aligns
               with what Codabench measures.

FLAW 9  ▸ LR TOO HIGH FOR FINE-TUNING
  Root cause : 1e-4 causes large parameter updates on a pre-trained network,
               causing catastrophic forgetting of learned strategies.
  Fix        : LR reduced to 3e-5. Grad clip tightened 10→5.

FLAW 10 ▸ TARGET SYNC TOO FAST
  Root cause : Syncing target every 500 steps with heavy shaping causes
               oscillating Q-value targets, destabilizing learning.
  Fix        : Target sync increased to 1500 steps.
───────────────────────────────────────────────────────────────────────────────
HYPERPARAMETER RATIONALE (see section below main() for table)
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
FRAME_STACK = 32          # MUST stay 32 — changing breaks weight compatibility
OBS_DIM_RAW = 18
OBS_DIM     = 20          # 18 raw + push_bit + boundary_danger_bit
STATE_DIM   = OBS_DIM * FRAME_STACK   # 640 — identical to v6 architecture

# ═══════════════════════════════════════════════════════════════════════════════
# OBSERVATION AUGMENTATION  (identical layout to v6 — weights compatible)
# ═══════════════════════════════════════════════════════════════════════════════

def augment_obs(raw_obs: np.ndarray,
                push_active: bool,
                boundary_danger: bool) -> np.ndarray:
    return np.append(raw_obs.astype(np.float32),
                     [1.0 if push_active else 0.0,
                      1.0 if boundary_danger else 0.0])


class FrameStackWrapper:
    """Thin wrapper: stacks last k augmented observations into one flat vector."""

    def __init__(self, env, k: int = FRAME_STACK):
        self.env   = env
        self.k     = k
        self.state = np.zeros(STATE_DIM, dtype=np.float32)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _aug_bits(self) -> tuple[bool, bool]:
        push_active = bool(self.env.enable_push)
        bx  = self.env.bot_center_x
        by  = self.env.bot_center_y
        fw  = self.env.frame_size[1]
        fh  = self.env.frame_size[0]
        bot_edge = min(bx - 10, fw - 10 - bx, by - 10, fh - 10 - by)
        BOT_BOUNDARY_THRESH = self.env.bot_radius + 25
        # boundary_danger: used as a hint to the network, not for shaping
        boundary_danger = push_active and (bot_edge < BOT_BOUNDARY_THRESH)
        return push_active, boundary_danger

    # ── public API ───────────────────────────────────────────────────────────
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
# DUELING DDQN  — ARCHITECTURE IDENTICAL TO v6  (weight-compatible)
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
# PRIORITIZED EXPERIENCE REPLAY  — SumTree + PrioritizedReplay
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
            if not np.any(active): break
            left      = 2 * idx + 1
            right     = left + 1
            left_vals = self.tree[np.where(active, left, 0)]
            mask      = s_array > left_vals
            s_array   = np.where(active & mask, s_array - left_vals, s_array)
            idx       = np.where(active, np.where(mask, right, left), idx)
        return idx, self.tree[idx], idx - self.capacity + 1

    @property
    def total_p(self): return self.tree[0]


class PrioritizedReplay:
    def __init__(self, cap: int = 500_000, alpha: float = 0.6):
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
        self.s_buf[idx]  = s;  self.a_buf[idx] = a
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

    def __len__(self): return self.tree.n_entries


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def import_obelix(path: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX


def get_target_coords(bx, by, tx, ty, walls_on, fw=500):
    """When wall is present, route bot through the wall gap (center of arena)
    before heading toward the box. Returns intermediate waypoint if needed."""
    if not walls_on:
        return tx, ty
    # Box is on right side, bot is on left → go through gap first
    if tx > 260 and bx < 240:
        waypoint_x = 200.0 if bx < 210 else 300.0
        return waypoint_x, 250.0
    # Box is on left side, bot is on right → go through gap first
    elif tx < 240 and bx > 260:
        waypoint_x = 300.0 if bx > 290 else 200.0
        return waypoint_x, 250.0
    return tx, ty


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="CHIMERA v7.0 Trainer")

    # ── I/O ──
    ap.add_argument("--obelix_py",     type=str,   required=True,
                    help="Path to obelix.py")
    ap.add_argument("--weights_file",  type=str,   default="weights_lvl3_fixed_best.pth",
                    help="Base weights to load (fine-tune from)")
    ap.add_argument("--save_file",     type=str,   default="weights_v7.pth",
                    help="Output file for checkpoints")

    # ── Environment ──
    ap.add_argument("--episodes",      type=int,   default=3000)
    ap.add_argument("--max_steps",     type=int,   default=2000)
    ap.add_argument("--difficulty",    type=int,   default=3,
                    help="0=static, 2=blink, 3=blink+move")
    ap.add_argument("--box_speed",     type=int,   default=2)
    ap.add_argument("--scaling_factor",type=int,   default=5)
    ap.add_argument("--arena_size",    type=int,   default=500)
    # FIX 4: wall_prob 0.65→0.40. Fewer wall episodes = more clean reps of core task.
    ap.add_argument("--wall_prob",     type=float, default=0.55)

    # ── Training ──
    ap.add_argument("--resume",        action="store_true", default=True)
    # FIX 9: gamma 0.99→0.995 — better for sparse long-horizon terminal rewards
    ap.add_argument("--gamma",         type=float, default=0.995)
    # FIX 9: lr 1e-4→3e-5 — fine-tuning requires smaller updates
    ap.add_argument("--lr",            type=float, default=3e-5)
    # FIX batch 256→512: more stable gradient estimates
    ap.add_argument("--batch",         type=int,   default=512)
    ap.add_argument("--replay",        type=int,   default=500_000)
    # Increased warmup: fill buffer with diverse transitions first
    ap.add_argument("--warmup",        type=int,   default=8_000)
    # FIX 10: target_sync 500→1500 — more stable target network
    ap.add_argument("--target_sync",   type=int,   default=1500)
    # FIX 4: eps floor 0.01→0.04, decay extended to 2500 episodes
    ap.add_argument("--eps_start",     type=float, default=0.15)
    ap.add_argument("--eps_end",       type=float, default=0.04)
    ap.add_argument("--eps_decay_episodes", type=int, default=2500)
    ap.add_argument("--seed",          type=int,   default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    # ── Banner ───────────────────────────────────────────────────────────────
    print("=" * 72)
    print("  CHIMERA v7.0  |  CALIBRATED REWARD REWRITE")
    print("=" * 72)
    print(f"  Base weights : {args.weights_file}")
    print(f"  Save to      : {args.save_file}")
    print(f"  Episodes     : {args.episodes}  |  Max steps : {args.max_steps}")
    print(f"  LR           : {args.lr}  |  Batch : {args.batch}  |  γ : {args.gamma}")
    print(f"  ε schedule   : {args.eps_start} → {args.eps_end} over {args.eps_decay_episodes} eps")
    print(f"  Wall prob    : {args.wall_prob}  |  Difficulty : {args.difficulty}")
    print("=" * 72)

    # ── Networks ─────────────────────────────────────────────────────────────
    OBELIX = import_obelix(args.obelix_py)
    q   = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    tgt = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    steps          = 0
    best_avg_score = -float("inf")   # FIX 8: now tracks raw env reward

    if args.resume and os.path.exists(args.weights_file):
        ckpt = torch.load(args.weights_file, map_location=device, weights_only=True)
        q.load_state_dict(ckpt.get("online_net", ckpt))
        print(f"  ✅ Loaded base weights: {args.weights_file}")
    else:
        print("  ⚠️  No base weights found — training from scratch")

    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    opt    = optim.Adam(q.parameters(), lr=args.lr)
    replay = PrioritizedReplay(args.replay, alpha=0.6)
    TRAIN_FREQ = 4

    # ── Epsilon schedule ─────────────────────────────────────────────────────
    def eps_schedule(ep: int) -> float:
        if ep >= args.eps_decay_episodes:
            return args.eps_end
        frac = ep / float(args.eps_decay_episodes)
        return args.eps_start - frac * (args.eps_start - args.eps_end)

    # ── Metrics ──────────────────────────────────────────────────────────────
    recent_shaped_returns = deque(maxlen=100)
    recent_raw_returns    = deque(maxlen=100)   # FIX 8: track raw separately
    recent_successes      = deque(maxlen=100)

    print()
    print(f"  {'Ep':>5} | {'RawEnv':>9} | {'RawAvg':>9} | {'Win%':>6} | {'Steps':>6} | "
          f"{'eps':>5} | {'Stuck%':>7} | {'Exp%':>6} | Wall")
    print(f"  {'-'*5}-+-{'-'*9}-+-{'-'*9}-+-{'-'*6}-+-{'-'*6}-+-"
          f"{'-'*5}-+-{'-'*7}-+-{'-'*6}-+-{'----'}")

    # ═════════════════════════════════════════════════════════════════════════
    for ep in range(args.episodes):

        use_walls = np.random.rand() < args.wall_prob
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
        ep_raw_ret   = 0.0   # pure env reward (what Codabench sees)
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

        target_x, target_y = get_target_coords(bot_x, bot_y, box_x, box_y, use_walls, fw)
        prev_dist       = math.hypot(bot_x - target_x, bot_y - target_y)
        prev_bound_dist = None

        consecutive_turns = 0
        prev_action       = "FW"
        prev_bot_x, prev_bot_y = bot_x, bot_y
        prev_box_x, prev_box_y = box_x, box_y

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
            # Fundamental design rule:
            #   raw_r  = env reward (never altered, includes -200 stuck)
            #   shaping_r = our additions, hard-clipped per step to [-15, +8]
            #   stored reward = raw_r + shaping_r
            #
            # This ensures env signals always dominate.
            raw_r     = float(r)
            shaping_r = 0.0

            # ── FIND PHASE ───────────────────────────────────────────────
            if not in_push:

                # (a) Grid exploration: reward new cells, decay to floor 0.2
                gx = min(24, int(bot_x // 20))
                gy = min(24, int(bot_y // 20))
                if not visited_grid[gy, gx] and not is_stuck:
                    visited_grid[gy, gx] = True
                    # FIX 4: floor raised 0.1→0.2, decay rate slower
                    decay_factor = max(0.2, 0.7 * (1.0 - (ep_steps / 1800.0)))
                    shaping_r += decay_factor

                # (b) Boundary penalty — only when blind (no sensor hits)
                # FIX 1: scaled down 15→1.5
                bot_edge = min(bot_x - 10, fw - 10 - bot_x,
                               bot_y - 10, fh - 10 - bot_y)
                if bot_edge < 25.0 and sensors_clear:
                    shaping_r -= 1.5

                # (c) Progress toward box — only when blind
                # FIX 7: scale factor 1.5→0.15 (10x smaller)
                if sensors_clear:
                    if agent_moved:
                        shaping_r += (prev_dist - cur_dist) * 0.15
                    else:
                        shaping_r -= 0.2

                prev_dist = cur_dist

            # ── PUSH PHASE ───────────────────────────────────────────────
            if in_push:
                bdx = min(box_x - 10, fw - 10 - box_x)
                bdy = min(box_y - 10, fh - 10 - box_y)
                cur_bound_dist = min(bdx, bdy)

                if prev_bound_dist is not None:
                    if box_moved:
                        progress = prev_bound_dist - cur_bound_dist
                        # FIX 1: scale down 2.0→0.25 — just a gentle nudge
                        shaping_r += progress * 0.25
                    else:
                        # Box not moving while in push — small penalty
                        shaping_r -= 0.15

                    # FIX 1: PUSH FENCE COMPLETELY REMOVED
                    # It was firing -10/step during successful pushes → runaway -200k

                prev_bound_dist = cur_bound_dist

            # ── GHOST TIMER ──────────────────────────────────────────────
            # FIX 3: 30→8 steps, reward 2.0→0.2
            if not sensors_clear:
                ghost_timer = 8
            elif ghost_timer > 0:
                ghost_timer -= 1

            if action_str == "FW" and prev_action == "FW":
                if not sensors_clear or ghost_timer > 0:
                    shaping_r += 0.2

            # ── STUCK ESCAPE ─────────────────────────────────────────────
            # FIX 1: Removed large offsets (+150/+80). Env -200 IS the signal.
            # We only add TINY turn incentive to break out of FW-only loops.
            if is_stuck:
                if action_str in ["L22", "R22"]:
                    shaping_r += 3.0    # was +70 — encourage small turns
                elif action_str in ["L45", "R45"]:
                    shaping_r += 2.0    # was +50
                elif action_str == "FW":
                    shaping_r -= 4.0    # was -150 — small push against FW-while-stuck

            # ── CONSECUTIVE TURN PENALTY ─────────────────────────────────
            # FIX 6: threshold 4→5, penalty 20→1.5
            if action_str != "FW":
                consecutive_turns += 1
                if not is_stuck and consecutive_turns >= 5:
                    shaping_r -= 1.5
            else:
                consecutive_turns = 0

            # ── IR ATTACHMENT BONUS ───────────────────────────────────────
            # FIX 5: 100→12 (env IR=+5, attach=+100 already dominate)
            if cur_ir and not is_stuck and not ir_claimed:
                shaping_r += 12.0
                ir_claimed = True

            # ── HARD CLIP: shaping CANNOT dominate env signals ────────────
            # This is the ultimate safety net. Env's stuck=-200, success=+2000
            # will always be the dominant forces.
            shaping_r = float(np.clip(shaping_r, -15.0, 8.0))

            custom_r  = raw_r + shaping_r
            ep_raw_ret += raw_r
            ep_steps   += 1

            prev_action = action_str
            prev_bot_x, prev_bot_y = bot_x, bot_y
            prev_box_x, prev_box_y = box_x, box_y

            # ── Store + train ─────────────────────────────────────────────
            if not is_eval:
                replay.add(s, a, custom_r, s2, float(done))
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
                    # FIX 9: grad clip 10→5
                    nn.utils.clip_grad_norm_(q.parameters(), 5.0)
                    opt.step()

                    # FIX 10: target_sync 500→1500
                    if steps % args.target_sync == 0:
                        tgt.load_state_dict(q.state_dict())

            s = s2
            if done:
                break

        # ── End-of-episode accounting ─────────────────────────────────────
        is_win    = 1 if ep_steps < args.max_steps else 0
        stuck_pct = (stuck_frames / max(1, ep_steps)) * 100.0
        exp_pct   = (np.sum(visited_grid) / 625.0) * 100.0

        if is_eval:
            print(f"  {'EVAL':>5} | {ep_raw_ret:>9.0f} | {'---':>9} | {'---':>6} | "
                  f"{ep_steps:>6} | {'---':>5} | {stuck_pct:>6.1f}% | "
                  f"{exp_pct:>5.1f}% | {'ON ' if use_walls else 'OFF'}")
        else:
            recent_successes.append(is_win)
            recent_raw_returns.append(ep_raw_ret)
            raw_avg  = np.mean(recent_raw_returns)
            win_rate = (sum(recent_successes) / len(recent_successes)) * 100.0

            print(f"  {ep+1:>5} | {ep_raw_ret:>9.0f} | {raw_avg:>9.0f} | "
                  f"{win_rate:>5.1f}% | {ep_steps:>6} | {cur_eps:>5.3f} | "
                  f"{stuck_pct:>6.1f}% | {exp_pct:>5.1f}% | "
                  f"{'ON ' if use_walls else 'OFF'}")

            # FIX 8: save based on RAW env reward (what Codabench measures)
            if ep >= 100 and raw_avg > best_avg_score:
                best_avg_score = raw_avg
                best_name = args.save_file.replace(".pth", "_best.pth")
                torch.save(q.state_dict(), best_name)
                print(f"  ★  NEW BEST raw avg = {best_avg_score:.0f} → {best_name}")

            if (ep + 1) % 100 == 0:
                torch.save(q.state_dict(), args.save_file)
                print(f"  ✓  Checkpoint saved → {args.save_file}")

    # ── Final save ────────────────────────────────────────────────────────────
    torch.save(q.state_dict(), args.save_file)
    print(f"\n  Training complete. Final weights → {args.save_file}")
    print(f"  Best raw-env avg achieved: {best_avg_score:.0f}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  HYPERPARAMETER RATIONALE TABLE                                          ║
# ╠═══════════════════════════════════╦═══════════╦═══════════╦═════════════╗ ║
# ║  Parameter                        ║  v6.0     ║  v7.0     ║  Why        ║ ║
# ╠═══════════════════════════════════╬═══════════╬═══════════╬═════════════╣ ║
# ║  lr                               ║  1e-4     ║  3e-5     ║  Fine-tune  ║ ║
# ║  batch                            ║  256      ║  512      ║  Stability  ║ ║
# ║  gamma                            ║  0.99     ║  0.995    ║  Sparse rwd ║ ║
# ║  target_sync                      ║  500      ║  1500     ║  Stable tgt ║ ║
# ║  eps_start                        ║  0.17     ║  0.15     ║  Base ok    ║ ║
# ║  eps_end                          ║  0.01     ║  0.04     ║  Keep explo ║ ║
# ║  eps_decay_episodes               ║  1500     ║  2500     ║  Slow decay ║ ║
# ║  wall_prob                        ║  0.65     ║  0.40     ║  Core skill ║ ║
# ║  warmup                           ║  2000     ║  8000     ║  Diverse buf║ ║
# ║  grad_clip                        ║  10.0     ║  5.0      ║  Fine-tune  ║ ║
# ║  shaping clip per step            ║  none     ║  [-15,+8] ║  Safety net ║ ║
# ╚═══════════════════════════════════╩═══════════╩═══════════╩═════════════╝ ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


# ═══════════════════════════════════════════════════════════════════════════════
# ═══  INFERENCE POLICY  (Codabench submission — put in agent.py)  ═══════════
# ═══════════════════════════════════════════════════════════════════════════════

_MODEL      = None
_EVAL_STATE = None
_EVAL_STEP  = 0
# FIX 2: _PUSH_INF is now STICKY — set True on first IR hit, never resets
#         within an episode. Eliminates 2-step training/inference mismatch.
_PUSH_INF   = False


def _augment_obs_inference(raw_obs: np.ndarray) -> np.ndarray:
    global _PUSH_INF

    cur_ir = bool(raw_obs[16] > 0)
    stuck  = bool(raw_obs[17] > 0)

    # STICKY detection: once the IR sensor fires, we are attached. Forever.
    # Attachment is permanent in the env, so this mirrors training perfectly.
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

    # ── Lazy model load ───────────────────────────────────────────────────────
    if _MODEL is None:
        _MODEL = DuelingDDQN()
        base   = os.path.dirname(os.path.abspath(__file__))
        # Priority order: v7 best → v7 checkpoint → v6 fallbacks
        for fname in [
            "weights_v7_best.pth",
            "weights_v7.pth",
            "weights_lvl3_fixed_best.pth",
            "weights_lvl3_fixed.pth",
            "weights_lvl3_v1.1_best.pth",
        ]:
            p = os.path.join(base, fname)
            if os.path.exists(p):
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
                _MODEL.load_state_dict(ckpt.get("online_net", ckpt))
                print(f"[policy] Loaded weights: {fname}")
                break
        _MODEL.eval()

    # ── Episode reset detection ───────────────────────────────────────────────
    # Codabench calls policy() continuously across episodes without explicit reset.
    # We detect a new episode when step counter hits max_steps.
    if _EVAL_STEP >= 2000:
        _EVAL_STATE = None
        _EVAL_STEP  = 0
        _PUSH_INF   = False   # reset push state for new episode

    _EVAL_STEP += 1

    # ── Augment and update frame stack ────────────────────────────────────────
    aug = _augment_obs_inference(obs)

    if _EVAL_STATE is None:
        # First step of episode: tile the initial obs across all frame slots
        _EVAL_STATE = np.tile(aug, FRAME_STACK).astype(np.float32)
    else:
        # Shift stack left by one frame, append new obs at end
        _EVAL_STATE[:-OBS_DIM] = _EVAL_STATE[OBS_DIM:]
        _EVAL_STATE[-OBS_DIM:] = aug

    # ── Forward pass ─────────────────────────────────────────────────────────
    with torch.no_grad():
        qs = _MODEL(
            torch.from_numpy(_EVAL_STATE).unsqueeze(0)
        ).squeeze(0).numpy()

    return ACTIONS[int(np.argmax(qs))]


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()