"""
CHIMERA TRAINER v8.0 — THE MATHEMATICAL STABILIZATION UPDATE
============================================================
BASE WEIGHTS : weights_lvl3_fixed_best.pth  (The last healthy checkpoint)
SAVE TO      : weights_lvl3_v8.pth

V8 CRITICAL FIXES:
1. Exploding Gradient Fix: Capped the consecutive stuck penalty to max -40/frame.
2. Restored Anti-Wiggle: -15 penalty for L->R or R->L turns ONLY when not stuck.
3. The Boundary Slide: Lowered escape requirement to 45°. 
4. Capped Spin Drain: escape_angle_acc is capped at 180° to prevent infinite drain.
5. Strict Stuck Gating: Angles are only tracked when actually stuck, not just near walls.
"""

from __future__ import annotations
import argparse, os, math, random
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


# ═══════════════════════════════════════════════════════════════════════════
# OBSERVATION AUGMENTATION  
# ═══════════════════════════════════════════════════════════════════════════

def augment_obs(raw_obs: np.ndarray, push_active: bool, corner_trap: bool) -> np.ndarray:
    return np.append(raw_obs.astype(np.float32),
                     [1.0 if push_active else 0.0,
                      1.0 if corner_trap  else 0.0])

class FrameStackWrapper:
    def __init__(self, env, k: int = FRAME_STACK):
        self.env   = env
        self.k     = k
        self.state = np.zeros(STATE_DIM, dtype=np.float32)

    def _aug_bits(self, corner_thresh: int) -> tuple[bool, bool]:
        push_active = bool(self.env.enable_push)
        if not push_active:
            return False, False
        bx  = self.env.box_center_x;  by  = self.env.box_center_y
        fw  = self.env.frame_size[1]; fh  = self.env.frame_size[0]
        bdx = min(bx - 10, fw - 10 - bx)
        bdy = min(by - 10, fh - 10 - by)
        return push_active, (bdx < corner_thresh and bdy < corner_thresh)

    def reset(self, seed=None, ct=70) -> np.ndarray:
        raw_obs = self.env.reset(seed=seed)
        obs     = augment_obs(raw_obs, False, False)
        self.state[:] = np.tile(obs, self.k)
        return self.state.copy()

    def step(self, action: str, render: bool = False, ct: int = 70):
        raw_obs, reward, done = self.env.step(action, render=render)
        pa, ct_flag = self._aug_bits(ct)
        obs = augment_obs(raw_obs, pa, ct_flag)
        self.state[:-OBS_DIM] = self.state[OBS_DIM:]
        self.state[-OBS_DIM:] = obs
        return self.state.copy(), reward, done


# ═══════════════════════════════════════════════════════════════════════════
# DUELING DDQN 
# ═══════════════════════════════════════════════════════════════════════════

class DuelingDDQN(nn.Module):
    def __init__(self, input_dim=STATE_DIM, n_actions=5, hidden_dim=256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
        )
        h = hidden_dim // 2
        self.value_stream     = nn.Sequential(nn.Linear(h,h), nn.ReLU(), nn.Linear(h,1))
        self.advantage_stream = nn.Sequential(nn.Linear(h,h), nn.ReLU(), nn.Linear(h,n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.shared(x)
        v = self.value_stream(f)
        a = self.advantage_stream(f)
        return v + a - a.mean(dim=1, keepdim=True)


# ═══════════════════════════════════════════════════════════════════════════
# PRIORITIZED EXPERIENCE REPLAY
# ═══════════════════════════════════════════════════════════════════════════

class SumTree:
    def __init__(self, capacity):
        self.capacity  = capacity
        self.tree      = np.zeros(2 * capacity - 1)
        self.n_entries = 0
        self.write     = 0

    def update(self, idx, p):
        d = p - self.tree[idx]; self.tree[idx] = p
        while idx != 0:
            idx = (idx - 1) // 2; self.tree[idx] += d

    def add(self, p):
        self.update(self.write + self.capacity - 1, p)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def get_batch(self, s_arr):
        idx = np.zeros(len(s_arr), dtype=np.int32)
        while True:
            active = idx < (self.capacity - 1)
            if not np.any(active): break
            left      = 2 * idx + 1; right = left + 1
            left_vals = self.tree[np.where(active, left, 0)]
            mask      = s_arr > left_vals
            s_arr     = np.where(active & mask, s_arr - left_vals, s_arr)
            idx       = np.where(active, np.where(mask, right, left), idx)
        return idx, self.tree[idx], idx - self.capacity + 1

    @property
    def total_p(self): return self.tree[0]

class PrioritizedReplay:
    def __init__(self, cap=500_000, alpha=0.6):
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
        i = self.tree.write
        self.s_buf[i]=s; self.a_buf[i]=a; self.r_buf[i]=r
        self.s2_buf[i]=s2; self.d_buf[i]=d
        self.tree.add(self.max_priority ** self.alpha)

    def sample(self, batch, beta=0.4):
        seg   = self.tree.total_p / batch
        pts   = np.random.uniform(seg*np.arange(batch), seg*(np.arange(batch)+1))
        ti, p, di = self.tree.get_batch(pts)
        w  = (self.tree.n_entries * p / self.tree.total_p) ** (-beta)
        w /= w.max()
        return (self.s_buf[di], self.a_buf[di], self.r_buf[di],
                self.s2_buf[di], self.d_buf[di], ti, w.astype(np.float32))

    def update_priorities(self, ti, td):
        for i, e in zip(ti, td):
            p = float(e) ** self.alpha
            self.max_priority = max(self.max_priority, float(e))
            self.tree.update(i, max(p, self.tree.tree[i] * 0.90))

    def __len__(self): return self.tree.n_entries


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def import_obelix(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", path)
    mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.OBELIX

def wall_target(bx, by, tx, ty, walls_on, fw=500):
    if not walls_on: return tx, ty
    if tx > 260 and bx < 240:
        return (200.0 if bx < 210 else 300.0), 250.0
    elif tx < 240 and bx > 260:
        return (300.0 if bx > 290 else 200.0), 250.0
    return tx, ty

def nearest_boundary(bx, by, fw, fh):
    dists = {
        ('x', -1): bx - 10,          
        ('x', +1): fw - 10 - bx,     
        ('y', -1): by - 10,           
        ('y', +1): fh - 10 - by,      
    }
    best = min(dists, key=dists.get)
    return dists[best], best[0], best[1]


# ═══════════════════════════════════════════════════════════════════════════
# MAIN TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="CHIMERA v8.0")
    ap.add_argument("--obelix_py",          type=str,   required=True)
    # [LOGIC] We MUST start from fixed_best because v7 weights are corrupted by the 5-million penalty bug.
    ap.add_argument("--weights_file",       type=str,   default="weights_lvl3_fixed_best.pth")
    ap.add_argument("--save_file",          type=str,   default="weights_lvl3_v8.pth")
    ap.add_argument("--episodes",           type=int,   default=2000)
    ap.add_argument("--max_steps",          type=int,   default=2000)
    ap.add_argument("--difficulty",         type=int,   default=3)
    ap.add_argument("--box_speed",          type=int,   default=2)
    ap.add_argument("--scaling_factor",     type=int,   default=5)
    ap.add_argument("--arena_size",         type=int,   default=500)
    ap.add_argument("--wall_prob",          type=float, default=0.65)
    ap.add_argument("--resume",             action="store_true", default=True)
    ap.add_argument("--gamma",              type=float, default=0.99)
    ap.add_argument("--lr",                 type=float, default=5e-5)
    ap.add_argument("--batch",              type=int,   default=256)
    ap.add_argument("--replay",             type=int,   default=500_000)
    ap.add_argument("--warmup",             type=int,   default=2000)
    ap.add_argument("--target_sync",        type=int,   default=500)
    # [LOGIC] Epsilon starts at 0.15. 0.20 caused too much combo interruption.
    ap.add_argument("--eps_start",          type=float, default=0.15)
    ap.add_argument("--eps_end",            type=float, default=0.01)
    ap.add_argument("--eps_decay_episodes", type=int,   default=1500)
    ap.add_argument("--seed",               type=int,   default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cpu")

    print("=" * 70)
    print("  CHIMERA v8.0  |  Mathematical Stabilization")
    print("=" * 70)
    print(f"  Base   : {args.weights_file}")
    print(f"  Save   : {args.save_file}")
    print("=" * 70)

    OBELIX = import_obelix(args.obelix_py)
    q      = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    tgt    = DuelingDDQN(STATE_DIM, len(ACTIONS), 256).to(device)
    steps        = 0
    best_avg     = -float("inf")
    best_genuine = -float("inf")

    if args.resume and os.path.exists(args.weights_file):
        ckpt = torch.load(args.weights_file, map_location=device, weights_only=True)
        q.load_state_dict(ckpt.get("online_net", ckpt))
        print(f"  ✅ Loaded SAFE Base Weights: {args.weights_file}")
    tgt.load_state_dict(q.state_dict()); tgt.eval()

    opt    = optim.Adam(q.parameters(), lr=args.lr)
    replay = PrioritizedReplay(args.replay, alpha=0.6)
    TRAIN_FREQ   = 4
    CORNER_THRESH = 70   

    def eps_sched(ep):
        if ep >= args.eps_decay_episodes: return args.eps_end
        f = ep / float(args.eps_decay_episodes)
        return args.eps_start + f * (args.eps_end - args.eps_start)

    recent_returns   = deque(maxlen=50)
    recent_successes = deque(maxlen=50)

    for ep in range(args.episodes):
        use_walls = np.random.rand() < args.wall_prob
        is_eval   = (ep > 0 and ep % 20 == 0)
        cur_eps   = 0.02 if is_eval else eps_sched(ep)

        base_env = OBELIX(
            scaling_factor=args.scaling_factor, arena_size=args.arena_size,
            max_steps=args.max_steps, wall_obstacles=use_walls,
            difficulty=args.difficulty, box_speed=args.box_speed, seed=args.seed + ep,
        )
        env = FrameStackWrapper(base_env, k=FRAME_STACK)
        s   = env.reset(seed=args.seed + ep, ct=CORNER_THRESH)

        ep_ret   = 0.0
        ep_steps = 0

        visited_grid = np.zeros((25, 25), dtype=bool)
        ir_claimed   = False
        ghost_timer  = 0

        # [LOGIC] State trackers for V8 fixes
        escape_angle_acc       = 0.0
        escape_bonus_available = True
        consec_stuck           = 0        
        last_turn_dir          = None
        prev_ir_push           = False    
        prev_nearest_dist      = None
        push_steps             = 0

        stuck_frames = 0
        wall_time    = 0
        ghost_active_frames = 0

        fw = base_env.frame_size[1]; fh = base_env.frame_size[0]
        bot_x = base_env.bot_center_x; bot_y = base_env.bot_center_y
        box_x = base_env.box_center_x; box_y = base_env.box_center_y

        start_bot_x  = bot_x
        started_opp  = ((start_bot_x < 250 and box_x > 250) or
                        (start_bot_x > 250 and box_x < 250))
        crossed_wall = False
        steps_cross  = -1

        tx, ty    = wall_target(bot_x, bot_y, box_x, box_y, use_walls, fw)
        prev_dist = math.hypot(bot_x - tx, bot_y - ty)

        prev_action        = "FW"
        prev_bot_x, prev_bot_y = bot_x, bot_y

        for _ in range(args.max_steps):

            if np.random.rand() < cur_eps:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    a = q(torch.as_tensor(s, dtype=torch.float32)).argmax(1).item()

            action_str   = ACTIONS[a]
            s2, r, done  = env.step(action_str, render=False, ct=CORNER_THRESH)
            custom_r     = float(r)

            bot_x = base_env.bot_center_x; bot_y = base_env.bot_center_y
            box_x = base_env.box_center_x; box_y = base_env.box_center_y

            is_stuck      = bool(base_env.sensor_feedback[17] > 0)
            sensors_clear = not np.any(base_env.sensor_feedback[:17])
            cur_ir        = bool(base_env.sensor_feedback[16] > 0)
            in_push       = bool(base_env.enable_push)

            bot_edge = min(bot_x-10, fw-10-bot_x, bot_y-10, fh-10-bot_y)

            bdx = min(box_x-10, fw-10-box_x)
            bdy = min(box_y-10, fh-10-box_y)
            in_corner = in_push and (bdx < CORNER_THRESH) and (bdy < CORNER_THRESH)

            if is_stuck: stuck_frames += 1
            if use_walls and 220 < bot_x < 280: wall_time += 1
            if use_walls and started_opp and not crossed_wall:
                if ((start_bot_x < 250 and bot_x > 290) or
                        (start_bot_x > 250 and bot_x < 210)):
                    crossed_wall = True; steps_cross = ep_steps

            if is_stuck:
                consec_stuck += 1
            else:
                consec_stuck = 0

            # ════════════════════════════════════════════════════════════
            # ① FIND PHASE
            # ════════════════════════════════════════════════════════════
            if not in_push:
                moved = abs(bot_x-prev_bot_x)>0 or abs(bot_y-prev_bot_y)>0

                # [LOGIC] Grid exploration (+1.5) drops to 0.1 over 1000 steps.
                gx = min(24, int(bot_x//20)); gy = min(24, int(bot_y//20))
                if not visited_grid[gy, gx] and not is_stuck:
                    visited_grid[gy, gx] = True
                    decay_factor = max(0.1, 1.5 * (1.0 - (ep_steps / 1000.0)))
                    custom_r += decay_factor

                # [LOGIC] Empty-Handed Electric Fence (Only in Find Phase)
                # Punishes blindly hugging the wall up to -18.
                FENCE_START = 80.0
                if bot_edge < FENCE_START:
                    depth    = (FENCE_START - bot_edge) / FENCE_START
                    approach = bot_edge < min(
                        prev_bot_x-10, fw-10-prev_bot_x,
                        prev_bot_y-10, fh-10-prev_bot_y)
                    fence_penalty = -18.0 * depth
                    if approach:
                        custom_r += fence_penalty
                    else:
                        custom_r += fence_penalty * 0.3

                near_cwall = use_walls and (180 < bot_x < 320)
                in_danger = (bot_edge <= 40) or is_stuck
                
                # [LOGIC] Sensor Steering (Disabled near the center obstacle)
                if (not is_stuck and not sensors_clear
                        and not near_cwall and not in_danger):
                    sf        = base_env.sensor_feedback
                    l_near    = np.any(sf[1:8:2])
                    r_near    = np.any(sf[9:16:2])
                    l_far     = np.any(sf[0:8:2])
                    r_far     = np.any(sf[8:16:2])

                    if l_near and not r_near:
                        custom_r += (8.0 if action_str in ["L22","L45"] else -12.0 if action_str in ["R22","R45"] else 0)
                    elif r_near and not l_near:
                        custom_r += (8.0 if action_str in ["R22","R45"] else -12.0 if action_str in ["L22","L45"] else 0)
                    elif l_far and not r_far:
                        custom_r += (4.0 if action_str in ["L22","L45"] else -7.0 if action_str in ["R22","R45"] else 0)
                    elif r_far and not l_far:
                        custom_r += (4.0 if action_str in ["R22","R45"] else -7.0 if action_str in ["L22","L45"] else 0)

                    side_only = ((l_near or l_far) and not (r_near or r_far)) or \
                                ((r_near or r_far) and not (l_near or l_far))
                    if action_str == "FW" and side_only:
                        custom_r -= 6.0

                tx, ty   = wall_target(bot_x, bot_y, box_x, box_y, use_walls, fw)
                cur_dist = math.hypot(bot_x - tx, bot_y - ty)
                if sensors_clear:
                    custom_r += ((prev_dist - cur_dist) * 1.5) if moved else -2.0
                prev_dist = cur_dist

            # ════════════════════════════════════════════════════════════
            # ② PUSH PHASE
            # ════════════════════════════════════════════════════════════
            if in_push:
                push_steps += 1

                if action_str in ["L45", "R45"]:
                    custom_r -= 6.0

                # [LOGIC] Push Urgency: Slowly escalates penalty to force finishing
                urgency = -(1.0 + push_steps * 0.003)
                urgency = max(urgency, -4.0)
                custom_r += urgency

                n_dist, n_axis, n_dir = nearest_boundary(box_x, box_y, fw, fh)

                if prev_nearest_dist is not None:
                    box_moved = (abs(box_x-prev_bot_x)>0 or abs(box_y-prev_bot_y)>0)
                    if box_moved:
                        progress = prev_nearest_dist - n_dist
                        custom_r += progress * 4.0
                    else:
                        custom_r -= 1.0

                prev_nearest_dist = n_dist

                # [LOGIC] Gravity Well: Replaces Electric Fence. Pulls box to the edge.
                PUSH_APPROACH_START = 80.0
                if n_dist < PUSH_APPROACH_START:
                    approach_r = (PUSH_APPROACH_START - n_dist) / PUSH_APPROACH_START * 8.0
                    custom_r += approach_r

                turning_in_corner = False
                if in_corner:
                    danger_depth = ((CORNER_THRESH-bdx) + (CORNER_THRESH-bdy)) / float(CORNER_THRESH)
                    custom_r -= 3.0 * danger_depth
                    if action_str == "FW":
                        custom_r -= 10.0
                    elif action_str in ["L22","R22","L45","R45"]:
                        custom_r += 7.0
                        turning_in_corner = True # [LOGIC] Flag for IR Bleed suspension!

                # [LOGIC] IR Bleed: Penalizes losing the box. SUSPENDED if escaping a corner.
                if prev_ir_push and not cur_ir:
                    if not turning_in_corner:
                        custom_r -= 20.0
                elif cur_ir:
                    custom_r += 1.0
                prev_ir_push = cur_ir

            # ════════════════════════════════════════════════════════════
            # ③ GLOBAL LOGIC (ANTI-WIGGLE & ESCAPE HATCH)
            # ════════════════════════════════════════════════════════════

            if not sensors_clear:
                ghost_timer = 12
            elif ghost_timer > 0:
                ghost_timer -= 1
                ghost_active_frames += 1

            # ── V8 FIX 2: RESTORED OPEN-ARENA ANTI-WIGGLE ──
            # [LOGIC] Penalize L->R wiggling ONLY when not stuck!
            if not is_stuck:
                if ((prev_action in ["L22", "L45"] and action_str in ["R22", "R45"]) or
                    (prev_action in ["R22", "R45"] and action_str in ["L22", "L45"])):
                    # Penalty is lighter when holding box (-5) vs searching (-15)
                    custom_r -= 5.0 if in_push else 15.0  

            # ── V8 FIX 3, 4, & 5: STRICT STUCK ESCAPE LOGIC ──
            # [LOGIC] Only track escape angles when the agent is physically trapped
            if is_stuck:
                if action_str in ["L45", "R45", "L22", "R22"]:
                    turn_amt = 45.0 if "45" in action_str else 22.5
                    cur_dir = 'L' if "L" in action_str else 'R'
                    
                    # Reset accumulator if agent changes turn direction (Wiggle detection)
                    if cur_dir != last_turn_dir and last_turn_dir is not None:
                        escape_angle_acc = turn_amt 
                    else:
                        escape_angle_acc += turn_amt
                    last_turn_dir = cur_dir
                    
                    # Cap at 180° to prevent infinite negative drain if it spins circles
                    escape_angle_acc = min(escape_angle_acc, 180.0)
                    
                    # Amnesty to offset the -200 env penalty while peeling away
                    custom_r += 200.0  
                    if in_push: custom_r += 1.0 
                    
                    # Small penalty for hitting the 180° cap (spinning in circles)
                    if escape_angle_acc >= 180.0:
                        custom_r -= 10.0
                        
                elif action_str == "FW":
                    # [V8 FIX] Lowered requirement to 45°. Allows "sliding" along the boundary.
                    if escape_angle_acc >= 45.0 and escape_bonus_available:
                        custom_r += 18.0  
                        escape_bonus_available = False # Locks out farming
                    else:
                        custom_r -= 20.0 # Small headbutt penalty

                # ── V8 FIX 1: CAPPED CONSECUTIVE STUCK ESCALATION ──
                # [LOGIC] This mathematically prevents the -5,000,000 point Exploding Gradient bug!
                if consec_stuck > 30:
                    escalation = (consec_stuck - 30) * 2.0
                    custom_r -= min(40.0, escalation) # Firm cap at max -40 extra per frame.

            else:
                # [LOGIC] If it becomes unstuck, immediately wipe the angle tracker.
                escape_angle_acc = 0.0 
                last_turn_dir = None

            # [LOGIC] Safely back in open arena? Reset the escape bonus lock.
            if bot_edge > 60 and not is_stuck:
                escape_bonus_available = True
                
            # Minor forward momentum reward when tracking
            if action_str == "FW" and prev_action == "FW" and not in_push:
                if not sensors_clear or ghost_timer > 0:
                    custom_r += 0.5

            if cur_ir and not is_stuck and not ir_claimed:
                custom_r += 100.0
                ir_claimed = True

            prev_action         = action_str
            prev_bot_x, prev_bot_y = bot_x, bot_y

            ep_ret   += custom_r
            ep_steps += 1

            # ── Replay + gradient ──────────────────────────────────────
            if not is_eval:
                replay.add(s, a, custom_r, s2, float(done))
                steps += 1

                if (steps % TRAIN_FREQ == 0
                        and len(replay) >= max(args.warmup, args.batch)):
                    beta = min(1.0, 0.4 + steps * 0.6 / 3_000_000)
                    sb,ab,rb,s2b,db,ti,wts = replay.sample(args.batch, beta)

                    sb_t  = torch.as_tensor(sb,  dtype=torch.float32)
                    ab_t  = torch.as_tensor(ab,  dtype=torch.int64)
                    rb_t  = torch.as_tensor(rb,  dtype=torch.float32)
                    s2b_t = torch.as_tensor(s2b, dtype=torch.float32)
                    db_t  = torch.as_tensor(db,  dtype=torch.float32)
                    wts_t = torch.as_tensor(wts, dtype=torch.float32)

                    with torch.no_grad():
                        na  = q(s2b_t).argmax(1)
                        nv  = tgt(s2b_t).gather(1, na.unsqueeze(1)).squeeze(1)
                        y   = rb_t + args.gamma * (1.0 - db_t) * nv

                    pred = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                    td   = torch.abs(pred - y).detach().numpy()
                    replay.update_priorities(ti, td + 1e-5)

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

        # ── End-of-episode ─────────────────────────────────────────────
        is_win    = 1 if ep_steps < args.max_steps else 0
        stuck_pct = stuck_frames / max(1, ep_steps) * 100
        exp_pct   = np.sum(visited_grid) / 625.0 * 100
        ghost_pct = ghost_active_frames / max(1, ep_steps) * 100

        exploit_flag = (stuck_pct > 50 and ep_steps >= 1800 and ep_ret > 5000)

        lvl_str = f"Lvl {args.difficulty} | Wall {'ON ' if use_walls else 'OFF'}"
        if use_walls and started_opp:
            cx_str = (f"Cross:YES({steps_cross}s)" if crossed_wall else "Cross:NO")
        elif use_walls:
            cx_str = "Cross:N/A"
        else:
            cx_str = "Wall:OFF"

        exploit_str = " ⚠️EXPLOIT" if exploit_flag else ""

        if is_eval:
            print(f"   >>> 🧪 [EVAL] {lvl_str} | Ret:{ep_ret:9.1f} | "
                  f"Steps:{ep_steps:4d} | Stuck:{stuck_pct:4.1f}% | "
                  f"Exp:{exp_pct:4.1f}% | Ghost:{ghost_pct:4.1f}% | {cx_str} <<<{exploit_str}")
        else:
            recent_successes.append(is_win)
            recent_returns.append(ep_ret)
            avg50    = np.mean(recent_returns)
            win_rate = sum(recent_successes) / len(recent_successes) * 100

            print(f"Ep {ep+1:04d}/{args.episodes} | Steps:{ep_steps:4d} | "
                  f"Ret:{ep_ret:9.1f} | Avg:{avg50:9.1f} | "
                  f"Win:{win_rate:4.1f}% | eps:{cur_eps:.3f} | "
                  f"Stuck:{stuck_pct:4.1f}% | Ghost:{ghost_pct:4.1f}% | "
                  f"WallT:{wall_time:3d} | Exp:{exp_pct:4.1f}% | {cx_str}{exploit_str}")

            if ep >= 50 and avg50 > best_avg:
                best_avg = avg50
                best_name = args.save_file.replace(".pth", "_best.pth")
                torch.save(q.state_dict(), best_name)
                print(f"   --> 🌟 NEW BEST: {best_avg:.1f}  → {best_name}")

            if is_win and not exploit_flag and ep_ret > 0:
                if ep_ret > best_genuine:
                    best_genuine = ep_ret
                    gname = args.save_file.replace(".pth", "_genuine_best.pth")
                    torch.save(q.state_dict(), gname)
                    print(f"   --> 🎯 GENUINE BEST: {best_genuine:.1f} "
                          f"({ep_steps}s) → {gname}")

            if (ep + 1) % 50 == 0:
                torch.save(q.state_dict(), args.save_file)
                print(f"   --> 💾 Checkpoint → {args.save_file}")

    print("✅ Training complete.")


if __name__ == "__main__":
    main()


# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE POLICY  
# ═══════════════════════════════════════════════════════════════════════════

_MODEL       = None
_EVAL_STATE  = None
_EVAL_STEP   = 0
_IR_CONSEC   = 0
_PUSH_INF    = False
_PREV_IR_INF = False

def _augment_inference(raw_obs: np.ndarray) -> np.ndarray:
    global _IR_CONSEC, _PUSH_INF, _PREV_IR_INF

    cur_ir     = bool(raw_obs[16] > 0)
    stuck      = bool(raw_obs[17] > 0)

    if cur_ir:
        _IR_CONSEC = min(_IR_CONSEC + 1, 30)
    else:
        _IR_CONSEC = max(0, _IR_CONSEC - 3)

    _PUSH_INF    = _IR_CONSEC >= 3
    corner_trap  = _PUSH_INF and stuck and (_IR_CONSEC >= 6)
    _PREV_IR_INF = cur_ir

    return np.append(raw_obs.astype(np.float32),
                     [1.0 if _PUSH_INF  else 0.0,
                      1.0 if corner_trap else 0.0])

def policy(obs: np.ndarray, rng=None) -> str:
    global _MODEL, _EVAL_STATE, _EVAL_STEP, _IR_CONSEC, _PUSH_INF, _PREV_IR_INF

    if _MODEL is None:
        _MODEL = DuelingDDQN()
        base   = os.path.dirname(os.path.abspath(__file__))
        for fname in [
            "weights_lvl3_v8_genuine_best.pth",
            "weights_lvl3_v8_best.pth",
            "weights_lvl3_v8.pth",
            "weights_lvl3_fixed_best.pth",
        ]:
            p = os.path.join(base, fname)
            if os.path.exists(p):
                _MODEL.load_state_dict(
                    torch.load(p, map_location="cpu", weights_only=True))
                print(f"[policy] Loaded: {fname}")
                break
        _MODEL.eval()

    if _EVAL_STEP >= 2000:
        _EVAL_STATE  = None
        _EVAL_STEP   = 0
        _IR_CONSEC   = 0
        _PUSH_INF    = False
        _PREV_IR_INF = False

    _EVAL_STEP += 1

    aug = _augment_inference(obs)
    if _EVAL_STATE is None:
        _EVAL_STATE = np.tile(aug, FRAME_STACK).astype(np.float32)
    else:
        _EVAL_STATE[:-OBS_DIM] = _EVAL_STATE[OBS_DIM:]
        _EVAL_STATE[-OBS_DIM:] = aug

    with torch.no_grad():
        qs = _MODEL(torch.from_numpy(_EVAL_STATE).unsqueeze(0)).squeeze(0).numpy()
    return ACTIONS[int(np.argmax(qs))]