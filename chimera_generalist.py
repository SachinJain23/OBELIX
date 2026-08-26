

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
OBS_DIM     = 20          
STATE_DIM   = OBS_DIM * FRAME_STACK   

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
        BOT_BOUNDARY_THRESH = self.env.bot_radius + 25
        boundary_danger = push_active and (bot_edge < BOT_BOUNDARY_THRESH)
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
        self.s_buf[idx]  = s;  self.a_buf[idx]  = a
        self.r_buf[idx]  = r;  self.s2_buf[idx] = s2;  self.d_buf[idx] = d
        self.tree.add(self.max_priority ** self.alpha)

    def sample(self, batch: int, beta: float = 0.4):
        seg    = self.tree.total_p / batch
        pts    = np.random.uniform(seg * np.arange(batch),
                                   seg * (np.arange(batch) + 1))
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


def get_target_coords(bx, by, tx, ty, walls_on, fw=500):
    if not walls_on:
        return tx, ty
    if tx > 260 and bx < 240:
        return (200.0 if bx < 210 else 300.0), 250.0
    elif tx < 240 and bx > 260:
        return (300.0 if bx > 290 else 200.0), 250.0
    return tx, ty


def sample_difficulty(ep: int) -> int:
    """
    3-phase curriculum difficulty sampling.
    Returns difficulty integer: 0 (L1), 2 (L2), or 3 (L3).

    Phase 1 (ep 0-800):   L1=40%, L2=30%, L3=30% — expose to all levels
    Phase 2 (ep 800-2000): L1=20%, L2=25%, L3=55% — shift toward L3
    Phase 3 (ep 2000+):   L1=10%, L2=15%, L3=75% — polish on L3
    """
    r = np.random.rand()
    if ep < 800:
        # Phase 1: even distribution
        if r < 0.40: return 0
        if r < 0.70: return 2
        return 3
    elif ep < 2000:
        # Phase 2: L3 majority
        if r < 0.20: return 0
        if r < 0.45: return 2
        return 3
    else:
        # Phase 3: mostly L3
        if r < 0.10: return 0
        if r < 0.25: return 2
        return 3


def get_wall_prob(ep: int) -> float:
    """
    Phase-based wall probability.
    Starts low (easier generalization) and increases.
    """
    if ep < 800:
        return 0.30
    elif ep < 2000:
        return 0.50
    else:
        return 0.60


def get_lr(ep: int) -> float:
    """
    Phase-based learning rate.
    Phase 1: 5e-5 (learn new levels from v2 base)
    Phase 2: 2e-5 (consolidate)
    Phase 3: 8e-6 (fine-tune)
    """
    if ep < 800:
        return 5e-5
    elif ep < 2000:
        return 2e-5
    else:
        return 8e-6


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="CHIMERA GENERALIST v1.0")
    ap.add_argument("--obelix_py",           type=str, required=True)
    ap.add_argument("--weights_file",        type=str, default="weights_lvl3_v2_best.pth",
                    help="Your best v2 weights — the generalization starting point")
    ap.add_argument("--save_file",           type=str, default="weights_general.pth")
    ap.add_argument("--episodes",            type=int, default=3000)
    ap.add_argument("--max_steps",           type=int, default=2000)
    ap.add_argument("--box_speed",           type=int, default=2)
    ap.add_argument("--scaling_factor",      type=int, default=5)
    ap.add_argument("--arena_size",          type=int, default=500)
    ap.add_argument("--resume",              action="store_true", default=True)
    ap.add_argument("--gamma",               type=float, default=0.99)
    ap.add_argument("--batch",               type=int,   default=256)
    ap.add_argument("--replay",              type=int,   default=500_000)
    ap.add_argument("--warmup",              type=int,   default=2000)
    ap.add_argument("--target_sync",         type=int,   default=500)
    ap.add_argument("--eps_start",           type=float, default=0.12)
    ap.add_argument("--eps_end",             type=float, default=0.02)
    ap.add_argument("--eps_decay_episodes",  type=int,   default=2500)
    ap.add_argument("--seed",                type=int,   default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    print("=" * 72)
    print("  CHIMERA GENERALIST v1.0  |  Multi-Level Curriculum")
    print("=" * 72)
    print(f"  Base weights : {args.weights_file}")
    print(f"  Save to      : {args.save_file}")
    print(f"  Episodes     : {args.episodes}")
    print(f"  Curriculum   : Phase1(0-800) L1=40%/L2=30%/L3=30%  wall=30%")
    print(f"                 Phase2(800-2000) L1=20%/L2=25%/L3=55% wall=50%")
    print(f"                 Phase3(2000+) L1=10%/L2=15%/L3=75%   wall=60%")
    print(f"  LR schedule  : 5e-5 → 2e-5 → 8e-6 (auto by phase)")
    print(f"  Fixes        : IR sticky detection, ghost=15, macro 120px")
    print("=" * 72)

    OBELIX = import_obelix(args.obelix_py)

    q   = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    tgt = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    steps          = 0
    best_combined  = -float("inf")   # FIX 4: combined multi-level score
    current_lr     = get_lr(0)

    if args.resume and os.path.exists(args.weights_file):
        ckpt = torch.load(args.weights_file, map_location=device, weights_only=True)
        q.load_state_dict(ckpt.get("online_net", ckpt))
        print(f"  ✅ Loaded: {args.weights_file}")
    else:
        print(f"  ⚠️  No base weights found — training from scratch")

    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    opt    = optim.Adam(q.parameters(), lr=current_lr)
    replay = PrioritizedReplay(args.replay, alpha=0.6)
    TRAIN_FREQ = 4

    def eps_schedule(ep: int) -> float:
        if ep >= args.eps_decay_episodes:
            return args.eps_end
        frac = ep / float(args.eps_decay_episodes)
        return args.eps_start - frac * (args.eps_start - args.eps_end)

    # FIX 4: per-level tracking
    level_returns   = {0: deque(maxlen=50), 2: deque(maxlen=50), 3: deque(maxlen=50)}
    level_successes = {0: deque(maxlen=50), 2: deque(maxlen=50), 3: deque(maxlen=50)}
    recent_returns  = deque(maxlen=50)
    recent_wins     = deque(maxlen=50)

    CORNER_THRESH   = 80
    BOT_WALL_THRESH = 55

    print()
    print(f"  {'Ep':>5} | {'Lvl':>3} | {'RawEnv':>8} | {'Avg50':>8} | "
          f"{'Win%':>5} | {'W1':>4} | {'W2':>4} | {'W3':>4} | "
          f"{'eps':>5} | {'Stk%':>5} | {'Wall':>5}")
    print(f"  {'-'*80}")

    # ── LR update helper ──────────────────────────────────────────────────────
    def update_lr_if_needed(ep: int):
        nonlocal current_lr
        new_lr = get_lr(ep)
        if abs(new_lr - current_lr) > 1e-10:
            current_lr = new_lr
            for pg in opt.param_groups:
                pg["lr"] = current_lr
            print(f"  ▶ LR updated to {current_lr:.1e} (ep {ep})")

    # ═════════════════════════════════════════════════════════════════════════
    for ep in range(args.episodes):

        update_lr_if_needed(ep)

        difficulty = sample_difficulty(ep)
        wall_prob  = get_wall_prob(ep)
        use_walls  = (np.random.rand() < wall_prob)

        # FIX 5: level-aware eval sweep every 50 episodes
        is_eval = (ep > 0 and ep % 50 == 0)
        cur_eps = 0.02 if is_eval else eps_schedule(ep)

        if is_eval:
            # Eval all three levels + wall off for clean comparison
            for eval_diff in [0, 2, 3]:
                base_env = OBELIX(
                    scaling_factor=args.scaling_factor, arena_size=args.arena_size,
                    max_steps=args.max_steps, wall_obstacles=False,
                    difficulty=eval_diff, box_speed=args.box_speed,
                    seed=args.seed + ep + eval_diff * 1000,
                )
                env = FrameStackWrapper(base_env, k=FRAME_STACK)
                s   = env.reset(seed=args.seed + ep + eval_diff * 1000)
                ep_raw = 0.0; ep_s = 0; stuck_f = 0
                for _ in range(args.max_steps):
                    if np.random.rand() < 0.02:
                        a = np.random.randint(len(ACTIONS))
                    else:
                        with torch.no_grad():
                            a = q(torch.as_tensor(s, dtype=torch.float32
                                                  ).unsqueeze(0)).argmax(dim=1).item()
                    s2, r, done = env.step(ACTIONS[a], render=False)
                    if base_env.sensor_feedback[17] > 0: stuck_f += 1
                    ep_raw += r; ep_s += 1; s = s2
                    if done: break
                win = ep_s < args.max_steps
                sp  = stuck_f / max(1, ep_s) * 100
                print(f"  {'EVAL':>5} | L{eval_diff}  | "
                      f"{ep_raw:>8.0f} | {'---':>8} | {'WIN' if win else 'FAIL':>5} | "
                      f"{'---':>4} | {'---':>4} | {'---':>4} | "
                      f"{'---':>5} | {sp:>4.1f}% | OFF")
            continue

        base_env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=use_walls,
            difficulty=difficulty,
            box_speed=args.box_speed,
            seed=args.seed + ep,
        )
        env = FrameStackWrapper(base_env, k=FRAME_STACK)
        s   = env.reset(seed=args.seed + ep)

        # ── Per-episode state ─────────────────────────────────────────────
        ep_raw_ret = 0.0      # raw env reward (Codabench metric)
        ep_ret     = 0.0      # shaped reward (training signal)
        ep_steps   = 0

        visited_grid = np.zeros((25, 25), dtype=bool)
        ir_claimed   = False
        ghost_timer  = 0
        # FIX 3: tighter macro-loop detection (100 steps, 120px)
        hist_macro   = np.zeros((100, 2), dtype=np.float32)
        macro_cnt    = 0

        stuck_frames       = 0
        wall_time          = 0
        ghost_active_frames = 0

        fw = base_env.frame_size[1]
        fh = base_env.frame_size[0]

        bot_x = float(base_env.bot_center_x)
        bot_y = float(base_env.bot_center_y)
        box_x = float(base_env.box_center_x)
        box_y = float(base_env.box_center_y)

        start_bot_x  = bot_x
        started_opp  = ((start_bot_x < 250 and box_x > 250) or
                        (start_bot_x > 250 and box_x < 250))
        crossed_wall = False

        target_x, target_y = get_target_coords(
            bot_x, bot_y, box_x, box_y, use_walls, fw)
        prev_dist        = math.hypot(bot_x - target_x, bot_y - target_y)
        prev_bound_dist  = None

        consecutive_turns = 0
        prev_action       = "FW"
        prev_bot_x, prev_bot_y = bot_x, bot_y
        prev_box_x, prev_box_y = box_x, box_y

        # ── Episode loop ──────────────────────────────────────────────────
        for _ in range(args.max_steps):

            if np.random.rand() < cur_eps:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    a = q(torch.as_tensor(s, dtype=torch.float32
                                          ).unsqueeze(0)).argmax(dim=1).item()

            action_str  = ACTIONS[a]
            s2, r, done = env.step(action_str, render=False)
            raw_r       = float(r)
            custom_r    = raw_r

            bot_x = float(base_env.bot_center_x)
            bot_y = float(base_env.bot_center_y)
            box_x = float(base_env.box_center_x)
            box_y = float(base_env.box_center_y)

            is_stuck      = bool(base_env.sensor_feedback[17] > 0)
            sensors_clear = not np.any(base_env.sensor_feedback[:17])
            cur_ir        = bool(base_env.sensor_feedback[16] > 0)
            in_push       = bool(base_env.enable_push)

            bot_edge      = min(bot_x - 10, fw - 10 - bot_x,
                                bot_y - 10, fh - 10 - bot_y)
            bot_near_wall = bot_edge < BOT_WALL_THRESH

            if is_stuck: stuck_frames += 1
            if use_walls and 220 < bot_x < 280: wall_time += 1
            if use_walls and started_opp and not crossed_wall:
                if ((start_bot_x < 250 and bot_x > 290) or
                        (start_bot_x > 250 and bot_x < 210)):
                    crossed_wall = True

            target_x, target_y = get_target_coords(
                bot_x, bot_y, box_x, box_y, use_walls, fw)
            cur_dist = math.hypot(bot_x - target_x, bot_y - target_y)

            # ── FIND PHASE ───────────────────────────────────────────────
            if not in_push:

                agent_moved = (abs(bot_x - prev_bot_x) > 0 or
                               abs(bot_y - prev_bot_y) > 0)

                # Grid exploration
                gx = min(24, int(bot_x // 20))
                gy = min(24, int(bot_y // 20))
                if not visited_grid[gy, gx] and not is_stuck:
                    visited_grid[gy, gx] = True
                    custom_r += 1.5

                # FIX 3: macro-loop detection (100 steps, 120px spread)
                if not is_stuck:
                    hist_macro[macro_cnt % 100] = [bot_x, bot_y]
                    macro_cnt += 1
                    if macro_cnt >= 100:
                        sp = np.ptp(hist_macro, axis=0)
                        if sp[0] < 120.0 and sp[1] < 120.0:
                            custom_r -= 25.0
                        macro_cnt = 0

                # Boundary approach penalty
                edge_prev = min(prev_bot_x - 10, fw - 10 - prev_bot_x,
                                prev_bot_y - 10, fh - 10 - prev_bot_y)
                if bot_edge < 50.0:
                    custom_r += (-5.0 if bot_edge < edge_prev else 2.0)

                # Sensor steering (turn toward the box side)
                near_wall  = use_walls and (210 < bot_x < 290)
                recent_stk = bool(s[-2] > 0)
                if not recent_stk and not sensors_clear and not near_wall:
                    l_on = np.any(base_env.sensor_feedback[0:8])
                    r_on = np.any(base_env.sensor_feedback[8:16])
                    if l_on and not r_on:
                        custom_r += (3.0 if action_str in ["L22", "L45"]
                                     else -5.0 if action_str in ["R22", "R45"] else 0.0)
                    elif r_on and not l_on:
                        custom_r += (3.0 if action_str in ["R22", "R45"]
                                     else -5.0 if action_str in ["L22", "L45"] else 0.0)

                # Distance progress (only when sensors clear = no box in range)
                if sensors_clear:
                    custom_r += ((prev_dist - cur_dist) * 1.5) if agent_moved else -2.0
                prev_dist = cur_dist

            # ── PUSH PHASE ───────────────────────────────────────────────
            if in_push:

                # Penalise large turns during push (disruptive to trajectory)
                if action_str in ["L45", "R45"]:
                    custom_r -= 8.0

                bdx = min(box_x - 10, fw - 10 - box_x)
                bdy = min(box_y - 10, fh - 10 - box_y)
                cur_bound_dist = min(bdx, bdy)

                in_corner = (bdx < CORNER_THRESH) and (bdy < CORNER_THRESH)

                if in_corner:
                    danger     = ((CORNER_THRESH - bdx) + (CORNER_THRESH - bdy)) / float(CORNER_THRESH)
                    custom_r  -= 4.0 * danger
                    if action_str == "FW":
                        custom_r -= 15.0
                    elif action_str in ["L22", "R22", "L45", "R45"]:
                        custom_r += 10.0
                    if prev_bound_dist is not None:
                        cur_escape  = max(bdx, bdy)
                        prev_escape = max(
                            min(prev_box_x - 10, fw - 10 - prev_box_x),
                            min(prev_box_y - 10, fh - 10 - prev_box_y)
                        )
                        custom_r += (cur_escape - prev_escape) * 4.0

                # Bot-near-wall penalty during push
                if bot_near_wall:
                    prox = 1.0 - (bot_edge / float(BOT_WALL_THRESH))
                    custom_r -= 10.0 * prox
                    if is_stuck:
                        if action_str in ["L22", "R22"]:
                            custom_r += 80.0
                        elif action_str in ["L45", "R45"]:
                            custom_r += 60.0
                        elif action_str == "FW":
                            custom_r -= 120.0

                # Push progress reward
                if prev_bound_dist is not None and not in_corner:
                    box_moved = (abs(box_x - prev_box_x) > 0 or
                                 abs(box_y - prev_box_y) > 0)
                    if box_moved:
                        progress  = prev_bound_dist - cur_bound_dist
                        custom_r += progress * 2.0
                        if use_walls:
                            cx     = fw / 2.0
                            d_now  = abs(box_x  - cx)
                            d_prev = abs(prev_box_x - cx)
                            custom_r += (-4.0 if d_now < d_prev else 2.0)
                    else:
                        custom_r -= 1.0

                prev_bound_dist = cur_bound_dist

            # ── GHOST TIMER (FIX 2: 30→15) ───────────────────────────────
            if not sensors_clear:
                ghost_timer = 15   # FIX 2
            elif ghost_timer > 0:
                ghost_timer -= 1
                ghost_active_frames += 1

            # Wiggle penalty (direction reversal)
            wiggle_pen = 5.0 if in_push else 15.0
            if ((prev_action in ["L22", "L45"] and action_str in ["R22", "R45"]) or
                    (prev_action in ["R22", "R45"] and action_str in ["L22", "L45"])):
                custom_r -= wiggle_pen

            # Forward momentum bonus
            if action_str == "FW" and prev_action == "FW":
                if not sensors_clear or ghost_timer > 0:
                    custom_r += 2.0

            # ── STUCK HANDLING (FIX 6: find-stuck 150→100) ───────────────
            if is_stuck:
                if in_push:
                    custom_r += 80.0
                    if action_str in ["L22", "R22"]:
                        custom_r += 70.0
                    elif action_str in ["L45", "R45"]:
                        custom_r += 50.0
                    elif action_str == "FW":
                        custom_r -= 150.0
                else:
                    custom_r += 100.0   # FIX 6: was 150, reduced to 100
                    if action_str != "FW" and consecutive_turns == 1:
                        custom_r += 30.0

            # Consecutive turn penalty
            if action_str != "FW":
                consecutive_turns += 1
                if is_stuck:
                    if not in_push and consecutive_turns > 3:
                        custom_r -= 50.0
                else:
                    if consecutive_turns >= 4:
                        custom_r -= 20.0
            else:
                consecutive_turns = 0

            # IR attach bonus (one-time)
            if cur_ir and not is_stuck and not ir_claimed:
                custom_r += 100.0
                ir_claimed = True

            prev_action = action_str
            prev_bot_x, prev_bot_y = bot_x, bot_y
            prev_box_x, prev_box_y = box_x, box_y

            ep_raw_ret += raw_r
            ep_ret     += custom_r
            ep_steps   += 1

            # Store and train
            replay.add(s, a, custom_r, s2, float(done))
            steps += 1

            if (steps % TRAIN_FREQ == 0 and
                    len(replay) >= max(args.warmup, args.batch)):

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
                    next_val = tgt(s2b_t).gather(1, next_a.unsqueeze(1)).squeeze(1)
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
            if done:
                break

        # ── End-of-episode reporting ──────────────────────────────────────
        is_win    = 1 if ep_steps < args.max_steps else 0
        stuck_pct = (stuck_frames / max(1, ep_steps)) * 100.0

        # FIX 4: per-level tracking
        level_returns[difficulty].append(ep_raw_ret)
        level_successes[difficulty].append(is_win)
        recent_returns.append(ep_raw_ret)
        recent_wins.append(is_win)

        avg50    = np.mean(recent_returns)
        win_rate = sum(recent_wins) / len(recent_wins) * 100.0

        # Per-level win rates
        w1 = (sum(level_successes[0]) / max(1, len(level_successes[0])) * 100
              if level_successes[0] else 0.0)
        w2 = (sum(level_successes[2]) / max(1, len(level_successes[2])) * 100
              if level_successes[2] else 0.0)
        w3 = (sum(level_successes[3]) / max(1, len(level_successes[3])) * 100
              if level_successes[3] else 0.0)

        print(f"  {ep+1:>5} | L{difficulty}  | "
              f"{ep_raw_ret:>8.0f} | {avg50:>8.0f} | "
              f"{win_rate:>4.1f}% | {w1:>3.0f}% | {w2:>3.0f}% | {w3:>3.0f}% | "
              f"{cur_eps:>5.3f} | {stuck_pct:>4.1f}% | "
              f"{'ON ' if use_walls else 'OFF'}")

        # FIX 4: Save based on COMBINED score across all levels
        # Only save when we have at least 20 episodes per level
        all_levels_ready = (len(level_successes[0]) >= 10 and
                            len(level_successes[2]) >= 10 and
                            len(level_successes[3]) >= 10)
        if all_levels_ready:
            # Combined score: weighted average favouring L3 (hardest/most points)
            combined = (w1 * 0.2 + w2 * 0.3 + w3 * 0.5)
            if combined > best_combined:
                best_combined = combined
                best_name = args.save_file.replace(".pth", "_best.pth")
                torch.save(q.state_dict(), best_name)
                print(f"  ★ NEW BEST combined={best_combined:.1f}% "
                      f"(L1={w1:.0f}%/L2={w2:.0f}%/L3={w3:.0f}%) → {best_name}")

        if (ep + 1) % 100 == 0:
            torch.save(q.state_dict(), args.save_file)
            phase = 1 if ep < 800 else (2 if ep < 2000 else 3)
            print(f"  ✓ Checkpoint → {args.save_file}  "
                  f"[Phase {phase} | LR={current_lr:.1e} | "
                  f"L1={w1:.0f}% L2={w2:.0f}% L3={w3:.0f}%]")

    torch.save(q.state_dict(), args.save_file)
    print(f"\n  Training complete → {args.save_file}")
    print(f"  Best combined win rate: {best_combined:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# INFERENCE POLICY — FIX 1: STICKY IR DETECTION
# (The v2 policy required _IR_CONSEC >= 3, causing a 2-step lag after
#  attachment. This fix fires push mode on the FIRST IR hit and never resets.
#  Matches how the env actually works: enable_push is permanent once set.)
# ═══════════════════════════════════════════════════════════════════════════════

_MODEL      = None
_EVAL_STATE = None
_EVAL_STEP  = 0
_PUSH_INF   = False   # FIX 1: sticky, replaces _IR_CONSEC logic


def _augment_obs_inference(raw_obs: np.ndarray) -> np.ndarray:
    global _PUSH_INF

    cur_ir = bool(raw_obs[16] > 0)
    stuck  = bool(raw_obs[17] > 0)

    # FIX 1: sticky push detection — fires on first IR, never resets
    if cur_ir:
        _PUSH_INF = True

    boundary_danger = _PUSH_INF and stuck

    return np.append(raw_obs.astype(np.float32),
                     [1.0 if _PUSH_INF else 0.0,
                      1.0 if boundary_danger else 0.0])


def policy(obs: np.ndarray, rng=None) -> str:
    """
    Codabench submission entry point.
    Returns one of: "L45", "L22", "FW", "R22", "R45"
    """
    global _MODEL, _EVAL_STATE, _EVAL_STEP, _PUSH_INF

    if _MODEL is None:
        _MODEL = DuelingDDQN()
        base   = os.path.dirname(os.path.abspath(__file__))
        # Priority: generalised best → generalised checkpoint → v2 fallback
        for fname in [
            "weights_general_best.pth",
            "weights_general.pth",
            "weights_lvl3_v2_best.pth",
            "weights_lvl3_v2.pth",
            "weights_lvl3_v1.1_best.pth",
        ]:
            p = os.path.join(base, fname)
            if os.path.exists(p):
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
                _MODEL.load_state_dict(ckpt.get("online_net", ckpt))
                print(f"[policy] Loaded weights: {fname}")
                break
        _MODEL.eval()

    # Episode reset: Codabench calls policy() across episodes without reset signal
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
