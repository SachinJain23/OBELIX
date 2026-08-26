"""
CHIMERA TRAINER v9.0 — THE OSCILLATION TRAP FIX
================================================
BASE WEIGHTS : weights_lvl3_fixed_best.pth  ← V6 BASE (90% win rate)
               DO NOT USE v7 or v8 weights (both regressed)
SAVE TO      : weights_v9.pth

RUN:
  python chimera_v9.py --obelix_py obelix.py

═══════════════════════════════════════════════════════════════════════════════
ROOT CAUSE ANALYSIS (from 1455 episodes of v8 logs)
═══════════════════════════════════════════════════════════════════════════════

OBSERVATION 1 (The Smoking Gun):
  Ep 471 is Wall=OFF, stuck=55.3%, score=-223k.
  Ep 650 is Wall=ON, stuck=95.6%, score=-384k.
  BOTH are catastrophic. The failure is NOT wall-specific.
  Math: 55.3% × 2000 × -200 = -221,200 ≈ -223,200. ✓ It's OUTER BOUNDARY.

OBSERVATION 2 (Oscillation Trap):
  The +300 escape bonus in v8 made stuck→free→stuck loops rewarding:
    Step 1 (stuck, turn):  env(-200) + shaping(+180)       = -20/step
    Step 2 (free):         env(-1)   + escape_bonus(+300)  = +299/step
    Net per 2-step cycle: +279 shaped reward
  The agent discovered boundary oscillation as a LOCAL OPTIMUM that is
  MORE rewarding than exploring (which gives +0.2 per new cell).
  This is reward hacking. The agent deliberately sought the boundary to
  farm escape bonuses.

OBSERVATION 3 (Boundary Fence Silenced):
  v8's stuck logic used `shaping_r = [value]` (assignment, not +=).
  This OVERRODE the boundary fence when stuck. So once the agent entered
  the boundary oscillation loop, the -8 fence was completely silent.
  The fence only fired BEFORE getting stuck, not during.

OBSERVATION 4 (Stuck% Never Improved):
  Across all 1455 v8 episodes, stuck% in catastrophic episodes went from
  55% → 64% → 73% → 87% → 95.6%. The network was LEARNING to oscillate
  more efficiently over time. The escape bonus was the teacher.

OBSERVATION 5 (Win Rate Recovery is Fake):
  The 100-episode rolling win rate recovers during lucky streaks of clean
  wall=OFF episodes with far-from-boundary spawns. The underlying policy
  is corrupted. When the agent encounters the boundary, it farms escape
  bonuses instead of solving the task.

═══════════════════════════════════════════════════════════════════════════════
FIXES (v9) — MINIMAL, TARGETED, BASED ON PROVEN DIAGNOSIS
═══════════════════════════════════════════════════════════════════════════════

FIX 1 — REMOVE ESCAPE BONUS ENTIRELY [PRIMARY FIX]
  The +300 escape bonus was the direct cause of oscillation.
  Without it, oscillation per 2 steps:
    Stuck turn: env(-200) + shaping(+25) = -175
    Free step:  env(-1) + fence(-15) = -16 [fence still near boundary]
    Total: -191 per 2 steps = -95.5/step
  vs not oscillating: -1/step
  Oscillation is 95× worse than normal → agent will avoid it.
  (Previously WITH escape bonus: +279/2steps = +139/step → agent SOUGHT it.)

FIX 2 — BOUNDARY FENCE FIRES EVEN WHEN STUCK [STRUCTURAL FIX]
  v8: boundary fence overridden by stuck logic (assignment not +=)
  v9: boundary fence computed FIRST as base, then stuck shaping ADDS to it.
  Result: being stuck at boundary is -175/step (turn) or -240/step (FW).
  Being stuck away from boundary is -175/step (turn) or -225/step (FW).
  The boundary zone is always more costly than the center.

FIX 3 — STUCK DIFFERENTIAL CALIBRATED TO 50 (NOT 7, NOT 330)
  v7 differential: 7 (unlearnable)
  v8 differential: 330 (necessary to overcome +300 escape bonus, but created
                   oscillation via the interaction with escape bonus)
  v9: Remove escape bonus, so the differential only needs to be large enough
  to signal "turn is better than FW when stuck." 50 is sufficient.
    Turn: env(-200) + stuck_shaping(+25) + fence(-15 if boundary) = -175/-190
    FW:   env(-200) + stuck_shaping(-25) + fence(-15 if boundary) = -225/-240
    Differential: 50

FIX 4 — PER ALPHA: 0.3 → 0.1 [NEAR-UNIFORM SAMPLING]
  With alpha=0.1: priority(300k error) / priority(50 error) = 300k^0.1/50^0.1
  = 3.47 / 1.58 = 2.2× ratio. Nearly uniform.
  Previously at 0.3: ratio was 7×. Catastrophic episodes still dominated.

FIX 5 — LR: 5e-6 → 3e-6 [PREVENT CATASTROPHIC FORGETTING]
  v8 at 5e-6 went from 96% win rate to 82% win rate over 1455 episodes.
  The v6 base model is already excellent. We need microscopic updates.
  3e-6 means parameter changes are ~0.003% per update batch.

FIX 6 — WALL CURRICULUM: SLOWER [PREVENT REGRESSION]
  v8 introduced walls at ep 400 (15%) → ep 800 (28%).
  Each wall phase transition caused immediate win rate drops.
  v9: ep 0-700: 0%, ep 700-1200: 10%, ep 1200-2000: 22%, ep 2000+: 35%
  The agent needs 700 clean episodes to consolidate the oscillation fix
  before being exposed to walls again.

FIX 7 — GRAD CLIP: 2.0 → 1.0
  With LR=3e-6, grad clip 1.0 ensures no batch causes large param changes.

FIX 8 — TARGET SYNC: 2000 → 2500
  With tiny LR, parameters change very slowly. Syncing less frequently
  ensures the target network represents genuinely stable estimates.

FIX 9 — BOUNDARY FENCE: width 25px → 35px, strength -8 → -15
  Wider, stronger fence gives the agent more warning before hitting the
  boundary. Reduces the frequency of boundary contact entirely.
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations
import argparse
import os
import math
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
STATE_DIM   = OBS_DIM * FRAME_STACK   # 640 — identical to v6/v7/v8


# ═══════════════════════════════════════════════════════════════════════════════
# OBSERVATION AUGMENTATION  (identical layout — weight-compatible)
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
# DUELING DDQN — identical architecture (weight-compatible)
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
# PRIORITIZED REPLAY — FIX 4: alpha=0.1 (near-uniform)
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
    def __init__(self, cap: int = 500_000, alpha: float = 0.1):  # FIX 4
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
    FIX 6: Slower wall curriculum.
    Ep 0-700:    0.00  — Long clean phase. Oscillation fix must consolidate
                         before any wall exposure. v8 used 400 eps; not enough.
    Ep 700-1200: 0.10  — Very gentle. Only 1 in 10 episodes has a wall.
    Ep 1200-2000:0.22  — Moderate.
    Ep 2000+:    0.35  — Full difficulty.
    """
    if ep < 700:
        return 0.00
    elif ep < 1200:
        return 0.10
    elif ep < 2000:
        return 0.22
    else:
        return 0.35


def get_target_coords(bx, by, tx, ty, walls_on, fw=500):
    if not walls_on:
        return tx, ty
    if tx > 260 and bx < 240:
        return (200.0 if bx < 210 else 300.0), 250.0
    elif tx < 240 and bx > 260:
        return (300.0 if bx > 290 else 200.0), 250.0
    return tx, ty


# ═══════════════════════════════════════════════════════════════════════════════
# SHAPING LOGIC — separated into a function for clarity and testability
# ═══════════════════════════════════════════════════════════════════════════════

def compute_shaping(
    raw_r: float,
    action_str: str,
    is_stuck: bool,
    in_push: bool,
    sensors_clear: bool,
    cur_ir: bool,
    ir_claimed: bool,
    bot_x: float, bot_y: float,
    box_x: float, box_y: float,
    fw: int, fh: int,
    prev_dist: float, cur_dist: float,
    prev_bound_dist,   # None or float
    cur_bound_dist: float,
    box_moved: bool,
    agent_moved: bool,
    visited_grid,
    ep_steps: int,
    ghost_timer: int,
    prev_action: str,
) -> tuple[float, float]:
    """
    Returns (shaping_r, total_r).

    DESIGN PHILOSOPHY v9:
    ─────────────────────────────────────────────────────────────────────────
    1. Boundary fence fires FIRST, unconditionally in FIND phase.
       This means being stuck at the boundary is ALWAYS penalized,
       regardless of what action is taken. The fence cannot be silenced.

    2. Stuck shaping ADDS to (not overrides) the base shaping.
       This is the structural fix to v8's override bug.

    3. NO escape bonus. The transition stuck→free gets no reward.
       This eliminates the oscillation trap entirely.

    4. All shaping magnitudes are small relative to env signals.
       Env: -200 (stuck), +2000 (success), +100 (attach).
       Shaping: max ±40/step (normal), ±15 boundary, ±25 stuck.
       The env always dominates.
    ─────────────────────────────────────────────────────────────────────────
    """
    shaping_r = 0.0
    bot_edge = min(bot_x - 10, fw - 10 - bot_x, bot_y - 10, fh - 10 - bot_y)

    # ─── STEP 1: BOUNDARY FENCE ─────────────────────────────────────────────
    # FIX 2 & FIX 9: Fires in FIND phase ALWAYS — even when stuck.
    # This is the critical structural change from v8.
    # v8 silenced this when stuck; v9 does not.
    FENCE_WIDTH    = 35.0   # px — wider than v8's 25px
    FENCE_STRENGTH = 15.0   # reward units/step — stronger than v8's 8.0
    if not in_push and bot_edge < FENCE_WIDTH:
        shaping_r -= FENCE_STRENGTH
    # ────────────────────────────────────────────────────────────────────────

    # ─── STEP 2: STUCK-SPECIFIC SHAPING ─────────────────────────────────────
    # FIX 1 & FIX 3: NO escape bonus. Additive (not override).
    # Differential = 50 (turn vs FW). Sufficient without escape bonus.
    # 
    # Net for turn while stuck (at boundary):
    #   env(-200) + fence(-15) + stuck_turn(+25) = -190/step
    # Net for FW while stuck (at boundary):
    #   env(-200) + fence(-15) + stuck_FW(-25) = -240/step
    # Net for oscillation cycle (turn+free = 2 steps):
    #   -190 + (-1 + fence(-15)) = -190 + (-16) = -206 total = -103/step
    # Net for not oscillating: -1/step
    # → Oscillation is 103× worse. Agent will avoid it.
    if is_stuck:
        if action_str in ["L22", "R22"]:
            shaping_r += 25.0
        elif action_str in ["L45", "R45"]:
            shaping_r += 20.0
        elif action_str == "FW":
            shaping_r -= 25.0
    # ────────────────────────────────────────────────────────────────────────

    # ─── STEP 3: NON-STUCK FIND PHASE ───────────────────────────────────────
    if not is_stuck and not in_push:

        # Grid exploration (decay to floor 0.1)
        gx = min(24, int(bot_x // 20))
        gy = min(24, int(bot_y // 20))
        if not visited_grid[gy, gx]:
            visited_grid[gy, gx] = True
            decay = max(0.1, 0.5 * (1.0 - ep_steps / 2000.0))
            shaping_r += decay

        # Distance progress toward box (only when blind — sensors have no box)
        if sensors_clear:
            if agent_moved:
                shaping_r += (prev_dist - cur_dist) * 0.08
            else:
                shaping_r -= 0.3   # penalize standing still when blind

        # Forward momentum when tracking box or in ghost timer
        if action_str == "FW" and prev_action == "FW":
            if not sensors_clear or ghost_timer > 0:
                shaping_r += 0.15
    # ────────────────────────────────────────────────────────────────────────

    # ─── STEP 4: PUSH PHASE ─────────────────────────────────────────────────
    if not is_stuck and in_push:
        if prev_bound_dist is not None:
            if box_moved:
                progress  = prev_bound_dist - cur_bound_dist
                shaping_r += progress * 0.25
            else:
                shaping_r -= 0.15   # box not moving in push
    # ────────────────────────────────────────────────────────────────────────

    # ─── STEP 5: IR BONUS (one-time) ────────────────────────────────────────
    if cur_ir and not is_stuck and not ir_claimed:
        shaping_r += 12.0
    # ────────────────────────────────────────────────────────────────────────

    # ─── TOTAL CLIP ──────────────────────────────────────────────────────────
    # Range covers:
    #   Worst: env(-200) + stuck_FW(-25) + fence(-15) = -240 → clip at -250 ✓
    #   Best:  env(+2000 success) → NOT clipped (handled in caller)
    #   Normal best: shaping(+40) → well within +200 ✓
    shaping_r = float(np.clip(shaping_r, -50.0, 40.0))

    total_r = raw_r + shaping_r

    # Preserve the full +2000 terminal win signal
    if raw_r > 1000.0:
        total_r = raw_r

    return shaping_r, total_r


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="CHIMERA v9.0")

    ap.add_argument("--obelix_py",    type=str, required=True)
    ap.add_argument("--weights_file", type=str, default="weights_lvl3_fixed_best.pth",
                    help="USE V6 BASE. Do NOT use v7 or v8 weights.")
    ap.add_argument("--save_file",    type=str, default="weights_v9.pth")
    ap.add_argument("--episodes",     type=int, default=3500)
    ap.add_argument("--max_steps",    type=int, default=2000)
    ap.add_argument("--difficulty",   type=int, default=3)
    ap.add_argument("--box_speed",    type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size",   type=int, default=500)
    ap.add_argument("--resume",       action="store_true", default=True)
    ap.add_argument("--gamma",        type=float, default=0.99)
    ap.add_argument("--lr",           type=float, default=3e-6,   # FIX 5
                    help="Fine-tuning LR. v6 model is already 90%+. Tiny updates.")
    ap.add_argument("--batch",        type=int,   default=512)
    ap.add_argument("--replay",       type=int,   default=500_000)
    ap.add_argument("--warmup",       type=int,   default=5000)
    ap.add_argument("--target_sync",  type=int,   default=2500,   # FIX 8
                    help="Sync target network less frequently with tiny LR.")
    ap.add_argument("--eps_start",    type=float, default=0.12)
    ap.add_argument("--eps_end",      type=float, default=0.04)
    ap.add_argument("--eps_decay_episodes", type=int, default=3000)
    ap.add_argument("--seed",         type=int,   default=42)
    args = ap.parse_args()

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    print("=" * 72)
    print("  CHIMERA v9.0  |  OSCILLATION TRAP FIX")
    print("=" * 72)
    print(f"  Root cause fixed: escape bonus removed → no boundary oscillation")
    print(f"  Boundary fence: fires ALWAYS in find phase (even when stuck)")
    print(f"  Stuck differential: 50 (turn+25 vs FW-25) without escape bonus")
    print(f"  PER alpha: 0.1 (near-uniform sampling)")
    print(f"  LR: {args.lr}  |  target_sync: {args.target_sync}")
    print(f"  Wall curriculum: 0%→10%→22%→35% (700/1200/2000 eps)")
    print(f"  Base weights: {args.weights_file}")
    print("=" * 72)

    OBELIX = import_obelix(args.obelix_py)

    q   = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    tgt = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    steps        = 0
    best_raw_avg = -float("inf")

    if args.resume and os.path.exists(args.weights_file):
        ckpt = torch.load(args.weights_file, map_location=device, weights_only=True)
        q.load_state_dict(ckpt.get("online_net", ckpt))
        print(f"  ✅ Loaded: {args.weights_file}")
    else:
        print(f"  ⚠️  No base weights — training from scratch")

    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    opt    = optim.Adam(q.parameters(), lr=args.lr)
    replay = PrioritizedReplay(args.replay, alpha=0.1)   # FIX 4
    TRAIN_FREQ = 4

    def eps_schedule(ep: int) -> float:
        if ep >= args.eps_decay_episodes:
            return args.eps_end
        frac = ep / float(args.eps_decay_episodes)
        return args.eps_start - frac * (args.eps_start - args.eps_end)

    recent_raw_returns = deque(maxlen=100)
    recent_successes   = deque(maxlen=100)

    print()
    print(f"  {'Ep':>5} | {'RawEnv':>9} | {'RawAvg':>9} | {'Win%':>6} | "
          f"{'Steps':>6} | {'eps':>5} | {'Stk%':>5} | {'Exp%':>5} | WallCond")
    print(f"  {'-'*75}")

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

        # ── Per-episode tracking ──────────────────────────────────────────
        ep_raw_ret   = 0.0
        ep_steps     = 0
        visited_grid = np.zeros((25, 25), dtype=bool)
        ir_claimed   = False
        ghost_timer  = 0
        stuck_frames = 0

        fw = base_env.frame_size[1]
        fh = base_env.frame_size[0]

        bot_x = float(base_env.bot_center_x)
        bot_y = float(base_env.bot_center_y)
        box_x = float(base_env.box_center_x)
        box_y = float(base_env.box_center_y)

        target_x, target_y = get_target_coords(
            bot_x, bot_y, box_x, box_y, use_walls, fw
        )
        prev_dist       = math.hypot(bot_x - target_x, bot_y - target_y)
        prev_bound_dist = None
        prev_bot_x, prev_bot_y = bot_x, bot_y
        prev_box_x, prev_box_y = box_x, box_y
        prev_action     = "FW"

        # ── Episode loop ──────────────────────────────────────────────────
        for _ in range(args.max_steps):

            if np.random.rand() < cur_eps:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    a = q(torch.as_tensor(s, dtype=torch.float32).unsqueeze(0)) \
                          .argmax(dim=1).item()

            action_str  = ACTIONS[a]
            s2, r, done = env.step(action_str, render=False)
            raw_r       = float(r)

            bot_x = float(base_env.bot_center_x)
            bot_y = float(base_env.bot_center_y)
            box_x = float(base_env.box_center_x)
            box_y = float(base_env.box_center_y)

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

            # ── Ghost timer update ────────────────────────────────────────
            if not sensors_clear:
                ghost_timer = 8
            elif ghost_timer > 0:
                ghost_timer -= 1

            # ── Push bound dist update ────────────────────────────────────
            if in_push:
                bdx = min(box_x - 10, fw - 10 - box_x)
                bdy = min(box_y - 10, fh - 10 - box_y)
                cur_bound_dist = float(min(bdx, bdy))
            else:
                cur_bound_dist = 0.0

            # ── Compute shaped reward ─────────────────────────────────────
            shaping_r, total_r = compute_shaping(
                raw_r       = raw_r,
                action_str  = action_str,
                is_stuck    = is_stuck,
                in_push     = in_push,
                sensors_clear = sensors_clear,
                cur_ir      = cur_ir,
                ir_claimed  = ir_claimed,
                bot_x=bot_x, bot_y=bot_y,
                box_x=box_x, box_y=box_y,
                fw=fw, fh=fh,
                prev_dist   = prev_dist,
                cur_dist    = cur_dist,
                prev_bound_dist = prev_bound_dist,
                cur_bound_dist  = cur_bound_dist,
                box_moved   = box_moved,
                agent_moved = agent_moved,
                visited_grid = visited_grid,
                ep_steps    = ep_steps,
                ghost_timer = ghost_timer,
                prev_action = prev_action,
            )

            # ── IR claim tracking ─────────────────────────────────────────
            if cur_ir and not is_stuck and not ir_claimed:
                ir_claimed = True

            ep_raw_ret      += raw_r
            ep_steps        += 1
            prev_dist        = cur_dist if not in_push else prev_dist
            prev_bound_dist  = cur_bound_dist if in_push else prev_bound_dist
            prev_action      = action_str
            prev_bot_x, prev_bot_y = bot_x, bot_y
            prev_box_x, prev_box_y = box_x, box_y

            # ── Store & train ─────────────────────────────────────────────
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
                        y        = rb_t + args.gamma * (1.0 - db_t) * next_val

                    pred    = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                    td_errs = torch.abs(pred - y).detach().numpy()
                    replay.update_priorities(t_idx, td_errs + 1e-5)

                    loss = (wts_t * nn.functional.smooth_l1_loss(
                        pred, y, reduction="none")).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(q.parameters(), 1.0)   # FIX 7
                    opt.step()

                    if steps % args.target_sync == 0:               # FIX 8
                        tgt.load_state_dict(q.state_dict())

            s = s2
            if done:
                break

        # ── End-of-episode reporting ──────────────────────────────────────
        is_win    = 1 if ep_steps < args.max_steps else 0
        stuck_pct = (stuck_frames / max(1, ep_steps)) * 100.0
        exp_pct   = (np.sum(visited_grid) / 625.0) * 100.0
        wall_cond = f"{'ON ' if use_walls else 'OFF'}({wall_prob:.0%})"

        if is_eval:
            print(f"  {'EVAL':>5} | {ep_raw_ret:>9.0f} | {'---':>9} | {'---':>6} | "
                  f"{ep_steps:>6} | {'---':>5} | {stuck_pct:>4.1f}% | "
                  f"{exp_pct:>4.1f}% | {wall_cond}")
        else:
            recent_successes.append(is_win)
            recent_raw_returns.append(ep_raw_ret)
            raw_avg  = np.mean(recent_raw_returns)
            win_rate = (sum(recent_successes) / len(recent_successes)) * 100.0

            print(f"  {ep+1:>5} | {ep_raw_ret:>9.0f} | {raw_avg:>9.0f} | "
                  f"{win_rate:>5.1f}% | {ep_steps:>6} | {cur_eps:>5.3f} | "
                  f"{stuck_pct:>4.1f}% | {exp_pct:>4.1f}% | {wall_cond}")

            if ep >= 100 and raw_avg > best_raw_avg:
                best_raw_avg = raw_avg
                best_name = args.save_file.replace(".pth", "_best.pth")
                torch.save(q.state_dict(), best_name)
                print(f"  ★ NEW BEST raw avg = {best_raw_avg:.0f} → {best_name}")

            if (ep + 1) % 100 == 0:
                torch.save(q.state_dict(), args.save_file)
                print(f"  ✓ Checkpoint → {args.save_file} "
                      f"(wall={wall_prob:.0%}, win={win_rate:.1f}%, "
                      f"best_avg={best_raw_avg:.0f})")

    torch.save(q.state_dict(), args.save_file)
    print(f"\n  Training complete. → {args.save_file}")
    print(f"  Best raw-env avg: {best_raw_avg:.0f}")
    print()
    print("  WHAT TO WATCH IN THE LOGS:")
    print("  ─────────────────────────────────────────────────────────────")
    print("  1. Stuck% on Wall=OFF episodes should drop to <5% by ep 200.")
    print("     If stuck% on Wall=OFF remains >20%, the oscillation is NOT")
    print("     fixed and you should report back.")
    print("  2. Win rate should hold 90-95% through ep 700 (wall-free phase).")
    print("  3. On the first Wall=ON episodes (ep 700+), stuck% may rise to")
    print("     15-30% temporarily. This is normal wall learning.")
    print("  4. EVAL episodes with Wall=OFF should have <5% stuck.")
    print("  5. Catastrophic episodes (-200k+) should be ABSENT after ep 50.")
    print("  ─────────────────────────────────────────────────────────────")


# ═══════════════════════════════════════════════════════════════════════════════
# INFERENCE POLICY  (Codabench submission)
# ═══════════════════════════════════════════════════════════════════════════════

_MODEL      = None
_EVAL_STATE = None
_EVAL_STEP  = 0
_PUSH_INF   = False


def _augment_obs_inference(raw_obs: np.ndarray) -> np.ndarray:
    global _PUSH_INF
    cur_ir = bool(raw_obs[16] > 0)
    stuck  = bool(raw_obs[17] > 0)
    if cur_ir:
        _PUSH_INF = True   # sticky detection
    boundary_danger = _PUSH_INF and stuck
    return np.append(raw_obs.astype(np.float32),
                     [1.0 if _PUSH_INF else 0.0,
                      1.0 if boundary_danger else 0.0])


def policy(obs: np.ndarray, rng=None) -> str:
    """Codabench entry point. Returns action string."""
    global _MODEL, _EVAL_STATE, _EVAL_STEP, _PUSH_INF

    if _MODEL is None:
        _MODEL = DuelingDDQN()
        base   = os.path.dirname(os.path.abspath(__file__))
        for fname in [
            "weights_v9_best.pth",
            "weights_v9.pth",
            "weights_lvl3_fixed_best.pth",  # v6 fallback (NOT v7/v8)
        ]:
            p = os.path.join(base, fname)
            if os.path.exists(p):
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
                _MODEL.load_state_dict(ckpt.get("online_net", ckpt))
                print(f"[policy] Loaded: {fname}")
                break
        _MODEL.eval()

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


if __name__ == "__main__":
    main()
