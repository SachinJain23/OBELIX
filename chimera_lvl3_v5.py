"""
CHIMERA TRAINER v5.0 — BOUNDARY INTELLIGENCE UPDATE
=====================================================
ROOT CAUSE FIXES over v4.3:

SCENARIO 1 — Corner Entrapment:
  Bot pushes box diagonally into a corner → box jams → bot's OWN body
  hits arena boundary before box touches it → stuck_flag loops at -200/step.
  FIX: Corner danger zone detection (box_dist_x < 80 AND box_dist_y < 80),
       heavy FW penalty inside zone, turn reward, corner-escape reward.

SCENARIO 2 — Boundary Wall Pinning:
  Bot body hits arena boundary during push phase → spins uselessly.
  FIX: Bot-boundary proximity graduated penalty + STRONG turn incentives
       when stuck+push+near_boundary (replaces useless forward hammering).

OBSERVATION CHANGES (OBS_DIM stays 20 → weights load fine):
  Bit 18: push_active     — 1 if enable_push (exact during training)
  Bit 19: boundary_danger — 1 if push + bot within ~55px of arena edge
  (Replaces: was_stuck (redundant with obs[17]) and was_ir_hit (in frame stack))

OTHER FIXES:
  • Stuck recovery phase-split: push stuck → heavy turn reward + heavy FW penalty
  • Consecutive-turn penalty disabled when stuck+push (turns = escape, not loops)
  • Anti-wiggle reduced from -15 to -5 in push mode (turns needed to escape corners)

BASE WEIGHTS:  weights_lvl3_v1.1_best.pth  (avg50=-4608.7, best finding behaviour)
SAVE TO:       weights_lvl3_v2.pth

RECOMMENDED LAUNCH:
  python chimera_lvl3_v5.py --obelix_py obelix.py --resume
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
FRAME_STACK = 32
OBS_DIM_RAW = 18
OBS_DIM     = 20                            # 18 raw + push_active + boundary_danger
STATE_DIM   = OBS_DIM * FRAME_STACK    # 640 — unchanged, old weights load fine

# ═══════════════════════════════════════════════════════════════════════════════
# OBSERVATION AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

def augment_obs(raw_obs: np.ndarray,
                push_active: bool,
                boundary_danger: bool) -> np.ndarray:
    """
    Appends two context bits to the raw 18-bit observation.

    push_active    : 1 if enable_push is True (robot has attached to box).
                     Gives the network explicit phase awareness — the policy
                     for find vs push is completely different, and without this
                     bit the network must guess which phase it is in.

    boundary_danger: 1 if in push mode AND bot center is within ~55px of any
                     arena edge. Directly signals the dangerous push-near-wall
                     condition that caused the corner entrapment catastrophes.
    """
    return np.append(raw_obs.astype(np.float32),
                     [1.0 if push_active else 0.0,
                      1.0 if boundary_danger else 0.0])


# ═══════════════════════════════════════════════════════════════════════════════
# FRAME-STACK WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════

class FrameStackWrapper:
    """
    Wraps OBELIX env.  Maintains a 32-frame stacked observation and computes
    the two augmented bits from exact env state (only available during training).
    """

    def __init__(self, env, k: int = FRAME_STACK):
        self.env   = env
        self.k     = k
        self.state = np.zeros(STATE_DIM, dtype=np.float32)

    def _aug_bits(self) -> tuple[bool, bool]:
        """Compute push_active and boundary_danger from live env state."""
        push_active = bool(self.env.enable_push)

        bx  = self.env.bot_center_x
        by  = self.env.bot_center_y
        fw  = self.env.frame_size[1]
        fh  = self.env.frame_size[0]
        bot_edge = min(bx - 10, fw - 10 - bx, by - 10, fh - 10 - by)

        # ~55 px at scaling_factor=5 (bot_radius=30 + 25 clearance)
        BOT_BOUNDARY_THRESH = self.env.bot_radius + 25
        boundary_danger     = push_active and (bot_edge < BOT_BOUNDARY_THRESH)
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
# DUELING DDQN  (architecture unchanged — weights compatible)
# ═══════════════════════════════════════════════════════════════════════════════

class DuelingDDQN(nn.Module):
    def __init__(self, input_dim: int = STATE_DIM,
                 n_actions: int = 5, hidden_dim: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
        )
        h = hidden_dim // 2
        self.value_stream     = nn.Sequential(
            nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.advantage_stream = nn.Sequential(
            nn.Linear(h, h), nn.ReLU(), nn.Linear(h, n_actions))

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
        self.write = (self.write + 1) % self.capacity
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
        self.s_buf        = np.zeros((cap, STATE_DIM), dtype=np.float32)
        self.a_buf        = np.zeros(cap, dtype=np.int64)
        self.r_buf        = np.zeros(cap, dtype=np.float32)
        self.s2_buf       = np.zeros((cap, STATE_DIM), dtype=np.float32)
        self.d_buf        = np.zeros(cap, dtype=np.float32)

    def add(self, s, a, r, s2, d):
        idx = self.tree.write
        self.s_buf[idx] = s; self.a_buf[idx] = a
        self.r_buf[idx] = r; self.s2_buf[idx] = s2; self.d_buf[idx] = d
        self.tree.add(self.max_priority ** self.alpha)

    def sample(self, batch: int, beta: float = 0.4):
        seg    = self.tree.total_p / batch
        pts    = np.random.uniform(seg * np.arange(batch),
                                   seg * (np.arange(batch) + 1))
        t_idx, priorities, d_idx = self.tree.get_batch(pts)
        probs   = priorities / self.tree.total_p
        weights = (self.tree.n_entries * probs) ** (-beta)
        weights /= weights.max()
        return (self.s_buf[d_idx], self.a_buf[d_idx], self.r_buf[d_idx],
                self.s2_buf[d_idx], self.d_buf[d_idx],
                t_idx, weights.astype(np.float32))

    def update_priorities(self, t_idxs, td_errors):
        for i, e in zip(t_idxs, td_errors):
            p = float(e) ** self.alpha
            self.max_priority = max(self.max_priority, float(e))
            # Soft max: never let priority fall more than 10% per update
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
    """Wall-aware find-phase target — guides bot to correct side of wall gap."""
    if not walls_on: return tx, ty
    if tx > 260 and bx < 240:
        return (200.0 if bx < 210 else 300.0), 250.0
    elif tx < 240 and bx > 260:
        return (300.0 if bx > 290 else 200.0), 250.0
    return tx, ty


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="CHIMERA v5.0 — Boundary Intelligence")
    ap.add_argument("--obelix_py",           type=str,   required=True)
    ap.add_argument("--weights_file",        type=str,   default="weights_lvl3_v1.1_best.pth",
                    help="Load weights FROM this file (base checkpoint)")
    ap.add_argument("--save_file",           type=str,   default="weights_lvl3_v2.pth",
                    help="Save weights TO this file")
    ap.add_argument("--episodes",            type=int,   default=2000)
    ap.add_argument("--max_steps",           type=int,   default=2000)
    ap.add_argument("--difficulty",          type=int,   default=3)
    ap.add_argument("--box_speed",           type=int,   default=2)
    ap.add_argument("--scaling_factor",      type=int,   default=5)
    ap.add_argument("--arena_size",          type=int,   default=500)
    # 0.65 (vs 0.70): slightly more wall-free episodes to expose
    # boundary-corner bug which occurs even without the center wall
    ap.add_argument("--wall_prob",           type=float, default=0.65)
    ap.add_argument("--resume",              action="store_true")
    ap.add_argument("--gamma",               type=float, default=0.99)
    # 7e-5: conservative enough to preserve good finding behaviour,
    # high enough to learn new push corrections within 2000 episodes
    ap.add_argument("--lr",                  type=float, default=7e-5)
    # 256: larger batch gives more stable gradient on the new reward signal
    ap.add_argument("--batch",               type=int,   default=256)
    ap.add_argument("--replay",              type=int,   default=500_000)
    # 2000: lower warmup — resuming, buffer fills fast
    ap.add_argument("--warmup",              type=int,   default=2000)
    # 500: faster target sync for more responsive learning on new rewards
    ap.add_argument("--target_sync",         type=int,   default=500)
    # 0.10 eps_start: agent already good at finding; low exploration is fine.
    # Still enough to encounter diverse boundary/corner situations.
    ap.add_argument("--eps_start",           type=float, default=0.10)
    ap.add_argument("--eps_end",             type=float, default=0.01)
    # 1000: slower decay so agent keeps exploring corner scenarios throughout
    ap.add_argument("--eps_decay_episodes",  type=int,   default=1000)
    ap.add_argument("--seed",                type=int,   default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cpu")

    print("=" * 70)
    print("  CHIMERA v5.0  |  Boundary Intelligence Update")
    print("=" * 70)
    print(f"  Base weights : {args.weights_file}")
    print(f"  Save to      : {args.save_file}")
    print(f"  lr={args.lr}  batch={args.batch}  eps_start={args.eps_start}"
          f"  wall_prob={args.wall_prob}")
    print(f"  Key fixes    : corner-trap + boundary-pin + phase-split stuck")
    print("=" * 70)

    OBELIX = import_obelix(args.obelix_py)

    q   = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    tgt = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    steps          = 0
    best_avg_score = -float("inf")

    if args.resume and os.path.exists(args.weights_file):
        ckpt = torch.load(args.weights_file, map_location=device, weights_only=True)
        q.load_state_dict(ckpt.get("online_net", ckpt))
        print(f"  ✅ Loaded weights from {args.weights_file}")
    tgt.load_state_dict(q.state_dict()); tgt.eval()

    opt    = optim.Adam(q.parameters(), lr=args.lr)
    replay = PrioritizedReplay(args.replay, alpha=0.6)
    TRAIN_FREQ = 4

    def eps_schedule(ep: int) -> float:
        if ep >= args.eps_decay_episodes: return args.eps_end
        frac = ep / float(args.eps_decay_episodes)
        return args.eps_start + frac * (args.eps_end - args.eps_start)

    # Push-phase geometry constants (at scaling_factor=5)
    CORNER_THRESH      = 80   # px: corner zone if box within this of BOTH boundaries
    BOT_WALL_THRESH    = 55   # px: bot near boundary in push mode (bot_radius+25)

    recent_returns   = deque(maxlen=50)
    recent_successes = deque(maxlen=50)

    for ep in range(args.episodes):
        use_walls = np.random.rand() < args.wall_prob
        is_eval   = (ep > 0 and ep % 20 == 0)
        cur_eps   = 0.02 if is_eval else eps_schedule(ep)

        base_env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=use_walls,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=args.seed + ep,
        )
        env = FrameStackWrapper(base_env, k=FRAME_STACK)
        s   = env.reset(seed=args.seed + ep)

        # ── Episode-level state ───────────────────────────────────────────
        ep_ret   = 0.0
        ep_steps = 0

        visited_grid = np.zeros((25, 25), dtype=bool)
        ir_claimed   = False
        ghost_timer  = 0
        hist_macro   = np.zeros((120, 2), dtype=np.float32)
        macro_cnt    = 0

        # Telemetry
        stuck_frames = 0
        wall_time    = 0
        ghost_active_frames = 0  # <--- RESTORED: Ghost frame counter

        bot_x = base_env.bot_center_x;  bot_y = base_env.bot_center_y
        box_x = base_env.box_center_x;  box_y = base_env.box_center_y
        fw    = base_env.frame_size[1];  fh    = base_env.frame_size[0]

        start_bot_x    = bot_x
        started_opp    = ((start_bot_x < 250 and box_x > 250) or
                          (start_bot_x > 250 and box_x < 250))
        crossed_wall   = False
        steps_to_cross = -1

        target_x, target_y = get_target_coords(bot_x, bot_y, box_x, box_y, use_walls, fw)
        prev_dist      = math.hypot(bot_x - target_x, bot_y - target_y)
        prev_bound_dist = None   # None until push mode begins

        consecutive_turns  = 0
        prev_action        = "FW"
        prev_bot_x, prev_bot_y = bot_x, bot_y
        prev_box_x, prev_box_y = box_x, box_y

        # ── Step loop ─────────────────────────────────────────────────────
        for _ in range(args.max_steps):

            if np.random.rand() < cur_eps:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    a = q(torch.as_tensor(s, dtype=torch.float32
                                         ).unsqueeze(0)).argmax(dim=1).item()

            action_str  = ACTIONS[a]
            s2, r, done = env.step(action_str, render=False)
            custom_r    = float(r)

            # ── Refresh state ─────────────────────────────────────────────
            bot_x = base_env.bot_center_x;  bot_y = base_env.bot_center_y
            box_x = base_env.box_center_x;  box_y = base_env.box_center_y
            fw    = base_env.frame_size[1];  fh    = base_env.frame_size[0]

            is_stuck      = bool(base_env.sensor_feedback[17] > 0)
            sensors_clear = not np.any(base_env.sensor_feedback[:17])
            cur_ir        = bool(base_env.sensor_feedback[16] > 0)
            in_push       = bool(base_env.enable_push)

            # Bot's distance from any arena edge
            bot_edge     = min(bot_x - 10, fw - 10 - bot_x,
                               bot_y - 10, fh - 10 - bot_y)
            bot_near_wall = bot_edge < BOT_WALL_THRESH

            # Telemetry Update
            if is_stuck: stuck_frames += 1
            if use_walls and 220 < bot_x < 280: wall_time += 1
            if use_walls and started_opp and not crossed_wall:
                if (start_bot_x < 250 and bot_x > 290) or \
                   (start_bot_x > 250 and bot_x < 210):
                    crossed_wall   = True
                    steps_to_cross = ep_steps

            target_x, target_y = get_target_coords(
                bot_x, bot_y, box_x, box_y, use_walls, fw)
            cur_dist = math.hypot(bot_x - target_x, bot_y - target_y)

            # ════════════════════════════════════════════════════════════════
            # ① FIND PHASE  (not yet attached)
            # ════════════════════════════════════════════════════════════════
            if not in_push:

                agent_moved = (abs(bot_x - prev_bot_x) > 0 or
                               abs(bot_y - prev_bot_y) > 0)

                # Grid exploration bonus
                gx = min(24, int(bot_x // 20))
                gy = min(24, int(bot_y // 20))
                if not visited_grid[gy, gx] and not is_stuck:
                    visited_grid[gy, gx] = True
                    custom_r += 1.5

                # Anti-loitering whip
                if not is_stuck:
                    hist_macro[macro_cnt % 120] = [bot_x, bot_y]
                    macro_cnt += 1
                    if macro_cnt >= 120:
                        sp = np.ptp(hist_macro, axis=0)
                        if sp[0] < 150.0 and sp[1] < 150.0:
                            custom_r -= 25.0   # stayed in 150px box for 4s
                        macro_cnt = 0

                # Boundary repulsion in find phase (keep bot from edge-hugging)
                edge_prev = min(prev_bot_x - 10, fw - 10 - prev_bot_x,
                                prev_bot_y - 10, fh - 10 - prev_bot_y)
                if bot_edge < 50.0:
                    custom_r += (-5.0 if bot_edge < edge_prev else 2.0)

                # Reactive sensor steering (spatial muting near center wall)
                near_wall  = use_walls and (210 < bot_x < 290)
                recent_stk = bool(s[-2] > 0)   # previous step's stuck bit
                if not recent_stk and not sensors_clear and not near_wall:
                    l_on = np.any(base_env.sensor_feedback[0:8])
                    r_on = np.any(base_env.sensor_feedback[8:16])
                    if l_on and not r_on:
                        custom_r += (3.0 if action_str in ["L22","L45"]
                                     else -5.0 if action_str in ["R22","R45"] else 0)
                    elif r_on and not l_on:
                        custom_r += (3.0 if action_str in ["R22","R45"]
                                     else -5.0 if action_str in ["L22","L45"] else 0)

                # Distance-to-box shaping
                if sensors_clear:
                    custom_r += ((prev_dist - cur_dist) * 1.5) if agent_moved else -2.0
                prev_dist = cur_dist

            # ════════════════════════════════════════════════════════════════
            # ② PUSH PHASE  (attached to box — TWO main fixes here)
            # ════════════════════════════════════════════════════════════════
            if in_push:

                # Small tax on large turns — still cheaper than corner entrapment
                if action_str in ["L45", "R45"]:
                    custom_r -= 8.0   # reduced from v4.3's 10.0

                # Current box-to-boundary distances (both axes)
                bdx = min(box_x - 10, fw - 10 - box_x)
                bdy = min(box_y - 10, fh - 10 - box_y)
                cur_bound_dist = min(bdx, bdy)

                # ─────────────────────────────────────────────────────────
                # FIX A: CORNER ENTRAPMENT DEFENSE
                # Corner zone = box within CORNER_THRESH of BOTH boundaries
                # simultaneously. At scale=5: 80px ≈ 1.3 × box_size.
                # ─────────────────────────────────────────────────────────
                in_corner = (bdx < CORNER_THRESH) and (bdy < CORNER_THRESH)

                if in_corner:
                    # Graduated danger penalty — deeper in corner = worse
                    danger = ((CORNER_THRESH - bdx) + (CORNER_THRESH - bdy)) / \
                             float(CORNER_THRESH)
                    custom_r -= 4.0 * danger          # max ~-8 at extreme corner

                    # FW pushes box deeper → very bad
                    if action_str == "FW":
                        custom_r -= 15.0
                    # Turning to reorient → rewarded
                    elif action_str in ["L22", "R22", "L45", "R45"]:
                        custom_r += 10.0

                    # Corner ESCAPE reward: reward moving the box toward the
                    # FARTHER boundary (the "escape" axis), not the closer one.
                    # positive escape_prog means box moved away from the corner.
                    if prev_bound_dist is not None:
                        cur_escape  = max(bdx, bdy)
                        prev_escape = max(
                            min(prev_box_x - 10, fw - 10 - prev_box_x),
                            min(prev_box_y - 10, fh - 10 - prev_box_y)
                        )
                        escape_prog = cur_escape - prev_escape
                        custom_r   += escape_prog * 4.0   # weight higher than normal

                # ─────────────────────────────────────────────────────────
                # FIX B: BOT BOUNDARY PROXIMITY DEFENSE
                # Bot body is close to arena edge while in push mode →
                # graduated penalty + strong turn signal when stuck.
                # ─────────────────────────────────────────────────────────
                if bot_near_wall:
                    prox = 1.0 - (bot_edge / float(BOT_WALL_THRESH))
                    custom_r -= 10.0 * prox           # up to -10 at edge

                    if is_stuck:
                        # Bot is physically pinned: MUST turn to escape
                        if action_str in ["L22", "R22"]:
                            custom_r += 80.0          # net in push stuck: +80+80-200=-40 (manageable)
                        elif action_str in ["L45", "R45"]:
                            custom_r += 60.0          # net: +80+60-200=-60
                        elif action_str == "FW":
                            custom_r -= 120.0         # net: +80-120-200=-240  (VERY BAD)

                # ─────────────────────────────────────────────────────────
                # Normal boundary progress (only outside corner zone)
                # ─────────────────────────────────────────────────────────
                if prev_bound_dist is not None and not in_corner:
                    box_moved = (abs(box_x - prev_box_x) > 0 or
                                 abs(box_y - prev_box_y) > 0)
                    if box_moved:
                        progress  = prev_bound_dist - cur_bound_dist
                        custom_r += progress * 2.0

                        # Centre-wall avoidance: box should push AWAY from wall
                        if use_walls:
                            cx     = fw / 2.0
                            d_now  = abs(box_x  - cx)
                            d_prev = abs(prev_box_x - cx)
                            custom_r += (-4.0 if d_now < d_prev else 2.0)
                    else:
                        custom_r -= 1.0   # box stuck during push attempt

                prev_bound_dist = cur_bound_dist

            # ════════════════════════════════════════════════════════════════
            # ③ GLOBAL LOGIC  (both phases)
            # ════════════════════════════════════════════════════════════════

            # Ghost-tracking momentum & Counter Restoration
            if not sensors_clear:
                ghost_timer = 30
            elif ghost_timer > 0:
                ghost_timer -= 1
                ghost_active_frames += 1  # <--- RESTORED: Increment frame counter

            # Anti-wiggle — REDUCED in push mode (turns are needed to escape)
            wiggle_pen = 5.0 if in_push else 15.0
            if ((prev_action in ["L22","L45"] and action_str in ["R22","R45"]) or
                (prev_action in ["R22","R45"] and action_str in ["L22","L45"])):
                custom_r -= wiggle_pen

            # Forward momentum when tracking (ghost or sensor)
            if action_str == "FW" and prev_action == "FW":
                if not sensors_clear or ghost_timer > 0:
                    custom_r += 2.0

            # ════════════════════════════════════════════════════════════════
            # ④ STUCK RECOVERY — PHASE-DIFFERENTIATED
            #
            # v4.3 had a single global +150 when stuck.  This was WRONG for
            # push mode: it made net stuck cost only -50/step so the agent
            # tolerated being stuck, never learning to escape.
            #
            # v5.0 differentiates:
            #   Find mode  → unchanged: +150 base, net -50/step (fine)
            #   Push mode  → +80 base, PLUS large turn bonus and FW penalty.
            #                Agent must turn to escape; FW makes it worse.
            # ════════════════════════════════════════════════════════════════
            if is_stuck:
                if in_push:
                    custom_r += 80.0                # base: net -120/step from env
                    if action_str in ["L22", "R22"]:
                        custom_r += 70.0            # total: net -50  (turn is fine)
                    elif action_str in ["L45", "R45"]:
                        custom_r += 50.0            # total: net -70
                    elif action_str == "FW":
                        custom_r -= 150.0           # total: net -270  (never do this)
                else:
                    # Find mode: standard
                    custom_r += 150.0
                    if action_str != "FW" and consecutive_turns == 1:
                        custom_r += 30.0

            # ════════════════════════════════════════════════════════════════
            # ⑤ CONSECUTIVE TURNS  — penalty disabled when stuck+push
            #
            # v4.3 penalised >3 consecutive turns even when stuck.
            # In push+stuck, consecutive turns = corner/boundary ESCAPE.
            # Penalising them actively fought recovery.  Fix: only penalise
            # turn loops in find mode (or when not stuck).
            # ════════════════════════════════════════════════════════════════
            if action_str != "FW":
                consecutive_turns += 1
                if is_stuck:
                    # Only penalise spinning loops in find mode
                    if not in_push and consecutive_turns > 3:
                        custom_r -= 50.0
                    # Push+stuck: turns are escape → no penalty
                else:
                    if consecutive_turns >= 4:
                        custom_r -= 20.0
            else:
                consecutive_turns = 0

            # IR lock-on bonus (one-time per episode — approach reward)
            if cur_ir and not is_stuck and not ir_claimed:
                custom_r += 100.0
                ir_claimed = True

            # ── Update history ────────────────────────────────────────────
            prev_action         = action_str
            prev_bot_x, prev_bot_y = bot_x, bot_y
            prev_box_x, prev_box_y = box_x, box_y

            ep_ret   += custom_r
            ep_steps += 1

            # ── Replay buffer + gradient update ───────────────────────────
            if not is_eval:
                replay.add(s, a, custom_r, s2, float(done))
                steps += 1

                if steps % TRAIN_FREQ == 0 and len(replay) >= max(args.warmup, args.batch):
                    beta = min(1.0, 0.4 + steps * 0.6 / 3_000_000)
                    sb, ab, rb, s2b, db, t_idx, wts = replay.sample(args.batch, beta)

                    sb_t  = torch.as_tensor(sb,  dtype=torch.float32)
                    ab_t  = torch.as_tensor(ab,  dtype=torch.int64)
                    rb_t  = torch.as_tensor(rb,  dtype=torch.float32)
                    s2b_t = torch.as_tensor(s2b, dtype=torch.float32)
                    db_t  = torch.as_tensor(db,  dtype=torch.float32)
                    wts_t = torch.as_tensor(wts, dtype=torch.float32)

                    with torch.no_grad():
                        next_a   = q(s2b_t).argmax(dim=1)
                        next_val = tgt(s2b_t).gather(
                            1, next_a.unsqueeze(1)).squeeze(1)
                        y = rb_t + args.gamma * (1.0 - db_t) * next_val

                    pred    = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                    td_errs = torch.abs(pred - y).detach().numpy()
                    replay.update_priorities(t_idx, td_errs + 1e-5)

                    loss = (wts_t * nn.functional.smooth_l1_loss(
                        pred, y, reduction="none")).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                    opt.step()

                    if steps % args.target_sync == 0:
                        tgt.load_state_dict(q.state_dict())

            s = s2
            if done: break

        # ── End-of-episode reporting ──────────────────────────────────────
        is_win    = 1 if ep_steps < args.max_steps else 0
        stuck_pct = stuck_frames / max(1, ep_steps) * 100
        exp_pct   = np.sum(visited_grid) / 625.0 * 100
        ghost_pct = ghost_active_frames / max(1, ep_steps) * 100  # <--- RESTORED: Calculate Ghost %

        lvl_str = f"Lvl {args.difficulty} | Wall {'ON ' if use_walls else 'OFF'}"
        if use_walls and started_opp:
            cross_str = (f"Cross:YES({steps_to_cross}s)" if crossed_wall
                         else "Cross:NO")
        elif use_walls:
            cross_str = "Cross:N/A"
        else:
            cross_str = "Wall:OFF"

        if is_eval:
            # <--- RESTORED: Exact Eval print format
            print(f"   >>> 🧪 [EVALUATION] {lvl_str} | Ret: {ep_ret:.1f} | Steps: {ep_steps} | Stuck: {stuck_pct:.1f}% | Exp: {exp_pct:.1f}% | {cross_str} <<<")
        else:
            recent_successes.append(is_win)
            recent_returns.append(ep_ret)
            avg50    = np.mean(recent_returns)
            win_rate = sum(recent_successes) / len(recent_successes) * 100

            # <--- RESTORED: Exact single-line terminal print format
            if (ep + 1) % 1 == 0:  
                print(f"Ep {ep+1:04d}/{args.episodes} | Ret: {ep_ret:7.1f} | Avg: {avg50:7.1f} | Win: {win_rate:4.1f}% | eps: {cur_eps:.3f} | Stuck: {stuck_pct:4.1f}% | WallTime: {wall_time:3d} | Exp: {exp_pct:4.1f}% | Ghost: {ghost_pct:4.1f}% | {cross_str}")

            if ep >= 50 and avg50 > best_avg_score:
                best_avg_score = avg50
                best_name = args.save_file.replace(".pth", "_best.pth")
                torch.save(q.state_dict(), best_name)
                print(f"   --> 🌟 NEW HIGH SCORE: {best_avg_score:.1f}! Saved to {best_name}")

            if (ep + 1) % 50 == 0:
                torch.save(q.state_dict(), args.save_file)
                print(f"   --> 💾 Saved regular checkpoint to {args.save_file}")

    print("✅ Training complete.")

if __name__ == "__main__":
    main()

# ═══════════════════════════════════════════════════════════════════════════════
#  INFERENCE POLICY  (Codabench submission)
#
#  The policy function mirrors the training augmentation but without direct
#  env access.  It infers push_active from IR consecutive count, and infers
#  boundary_danger from push+stuck.  This small train/infer mismatch is
#  acceptable: the 32-frame stack gives enough context for the network to
#  handle the approximation.
# ═══════════════════════════════════════════════════════════════════════════════

_MODEL      = None
_EVAL_STATE = None
_EVAL_STEP  = 0
_IR_CONSEC  = 0      # consecutive steps IR bit has been ON
_PUSH_INF   = False  # inferred push state


def _augment_obs_inference(raw_obs: np.ndarray) -> np.ndarray:
    """
    Inference mirror of augment_obs().

    push_active inferred: IR on for 3+ consecutive steps.
    In find mode IR fires briefly; once attached it stays on continuously.
    3-step threshold cleanly separates the two cases.

    boundary_danger inferred: push_inferred AND stuck flag active.
    When push+stuck, the most common cause is bot against arena boundary.
    """
    global _IR_CONSEC, _PUSH_INF

    cur_ir    = bool(raw_obs[16] > 0)
    _IR_CONSEC = min(_IR_CONSEC + 1, 20) if cur_ir else max(0, _IR_CONSEC - 2)
    _PUSH_INF  = _IR_CONSEC >= 3

    stuck          = bool(raw_obs[17] > 0)
    boundary_danger = _PUSH_INF and stuck

    return np.append(raw_obs.astype(np.float32),
                     [1.0 if _PUSH_INF else 0.0,
                      1.0 if boundary_danger else 0.0])


def policy(obs: np.ndarray, rng=None) -> str:
    """
    Codabench entry-point.  Signature must be: policy(obs) -> str
    Returns one of: "L45", "L22", "FW", "R22", "R45"
    """
    global _MODEL, _EVAL_STATE, _EVAL_STEP, _IR_CONSEC, _PUSH_INF

    # Load model once (tries v2 first, then falls back to v1.1)
    if _MODEL is None:
        _MODEL = DuelingDDQN()
        base   = os.path.dirname(os.path.abspath(__file__))
        for fname in ["weights_lvl3_v2_best.pth", "weights_lvl3_v2.pth",
                      "weights_lvl3_v1.1_best.pth", "weights_lvl3_v1.1.pth"]:
            p = os.path.join(base, fname)
            if os.path.exists(p):
                _MODEL.load_state_dict(
                    torch.load(p, map_location="cpu", weights_only=True))
                break
        _MODEL.eval()

    # Episode boundary reset (Codabench calls policy() across episodes)
    if _EVAL_STEP >= 2000:
        _EVAL_STATE = None
        _EVAL_STEP  = 0
        _IR_CONSEC  = 0
        _PUSH_INF   = False

    _EVAL_STEP += 1

    # Augment + update frame stack
    aug = _augment_obs_inference(obs)
    if _EVAL_STATE is None:
        _EVAL_STATE = np.tile(aug, FRAME_STACK).astype(np.float32)
    else:
        _EVAL_STATE[:-OBS_DIM] = _EVAL_STATE[OBS_DIM:]
        _EVAL_STATE[-OBS_DIM:] = aug

    with torch.no_grad():
        qs = _MODEL(torch.from_numpy(_EVAL_STATE).unsqueeze(0)).squeeze(0).numpy()
    return ACTIONS[int(np.argmax(qs))]