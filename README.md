# 🤖 OBELIX — Warehouse Robot Navigation via Deep RL
**CS780 Capstone · IIT Kanpur · Sunny Kumar (Roll: 231052)**

> Built a blind warehouse robot that finds, attaches to, and pushes a moving target to the arena boundary — using only 18 binary sensor bits, zero coordinates, and no map. Evolved 18+ model variants across three difficulty levels to a final hybrid FSM + Deep RL agent. **Overall course rank: 6** (combining Codabench competition, report, and viva).

---

## The Problem

A circular robot in a 500×500px arena must locate a randomly spawned grey box, attach to it, and push it to the boundary. The robot is **completely blind** — no GPS, no coordinates, just an 18-bit binary sensor vector. Three things make this genuinely hard:

- **Sensor aliasing** — walls and the target box produce *identical* sonar signatures; single-timestep disambiguation is impossible
- **Reward asymmetry** — one stuck collision triggers −200/step; a single 1700-step spiral yields −340,000, overwhelming all other reward signals combined
- **Moving + blinking target** (Level 3) — the box moves at 2px/step *and* periodically disappears, requiring interception of a predicted future position, not pursuit of a stale one

---

## Algorithms & Techniques Used

### Core RL Architecture
- **Dueling Double DQN** — decoupled value stream V(s) and advantage stream A(s,a); reduces Q-value overestimation in symmetric open-arena states; Double DQN separates action selection from value evaluation
- **Prioritized Experience Replay (PER)** — α=0.6, β annealed 0.4→1.0 across 500K-transition buffer; oversamples rare +100 attach and +2000 win transitions that are otherwise diluted 1-in-N
- **3-Step Returns** — compresses the align→approach→IR→attach credit chain 3×; reduces steps-to-attach measurably vs. 1-step TD
- **PPO (Proximal Policy Optimization)** — implemented as a baseline (clipped surrogate, ε=0.2, entropy 0.05); benchmarked and eliminated due to train/test distribution mismatch

### Temporal Memory — The Critical Breakthrough
- **k=32 Frame Stack** — concatenates 32 sequential frames into a **640-dim state space**; spans 2.5 full rotation cycles, enough to encode a complete stuck event *and* the directional change that follows it. The network learns: "sonar hit after recent wall escape → likely the box." Without this, the 18-bit observation is fundamentally ambiguous and no reward shaping can fix it.

### Observation Engineering
- **Observation augmentation (bits 18–19):** `was_stuck` (prev reward ≤ −199) and `was_ir_hit` — same sonar pattern with `was_stuck=0` → approach box; same pattern with `was_stuck=1` → turn away from wall. Uses reward as ground truth to resolve aliasing that sensors alone cannot.
- **Phase-aware bits (Level 3):** `push_active` and `boundary_danger` — explicit flags teaching find-phase vs. push-phase behaviour, preventing the agent from ramming the boundary while pushing

### Reward Shaping
- **Potential-based distance shaping** (Ng et al., 1999) — α×(d_prev − d_curr) provides dense per-step progress gradients while provably preserving the optimal policy; α=0.5 (find), α=1.0 (push)
- **Three-tier escape shaping** with 8-turn (180°) amnesty window and anti-farm lock — escape reward only recharges at `bot_edge > 60px`, making boundary farming mathematically unprofitable
- **`MAX_PUSH_STUCK_BONUS = 170` unified cap** — a single budget ceiling ensuring net reward per stuck step is always negative regardless of which bonuses stack; eliminated fake +53,824 episode scores
- **Blink-aware oscillation detection** — spatial spread penalty suppressed when box is invisible, because holding heading through a blink-off is the *correct* behaviour and should not be penalised

### Level 3 — Moving Box Specific
- **BoxInterceptTracker** — 6-position rolling velocity history; navigation target = `p_last + v_avg × 10` (predicted position 20px ahead); chases where the box *will be*, not where it *was*
- **Y-aware wall-gap routing** — corrects distance-shaping gradient to route through the actual gap (y ≈ 185–315px) rather than pointing through solid wall sections
- **Ghost timer (12 steps)** — maintains forward momentum after sensor contact loss; tuned to 12 after diagnosing that 30 steps caused 60px overshoot into the boundary
- **Two-stage curriculum** — Stage 1: static environment (2000 eps, ε: 1.0→0.05) to learn core find/push; Stage 2: blinking/moving environment (3000 eps, ε reset to 0.35) to force re-discovery of blink-adaptation strategies

### Final Architecture — CHIMERA Hybrid
After 10 CHIMERA training iterations, every fine-tuning attempt caused **catastrophic forgetting** — 180K conflicting gradient updates progressively overwrote 150K aligned ones. Solution: freeze the peak neural network weights and wrap them in a **deterministic Finite State Machine** that is gradient-proof by construction:

```
Trigger: stuck ≥ 2 consecutive steps
Find phase:  [L45 × 4, FW × 5]        →  180° escape + advance  (9 steps, cost = −9)
Push phase:  [L45, R45, L45, FW × 4]  →  corner escape          (9 steps, cost = −9)

Corner trap without FSM: 1,700 × (−200) = −340,000  →  37,777× worse than FSM
```

---

## Results

| Level | Achievement | Score |
|---|---|---|
| **L1 Static** | Consistent wall-escape; std dev **7.99** (near-deterministic) | −1,982.9 (with wall) |
| **L2 Blinking** | Blink-aware heading retention; **~90% win rate** | −1,980.7 (with wall) |
| **L3 Moving + Blinking** | Near-optimal open-arena navigation; **96%+ win rate** (greedy eval) | −763.9 (no wall) |
| **Overall** | Combined Codabench + report + viva | **🏆 Course Rank 6** |

**Local 19-episode evaluation (Level 3):** 14/19 wins · 6 positive-score victories · fastest win in **63 steps** · episode 18 scored **+1,462**

**Key Level 3 diagnostics at peak (CHIMERA v6.0):**
- Genuine wins in **20–34 steps**, 0% stuck
- avg-50 return: **−906** at episode 1132
- Ghost% held below 12% (box tracked through blink cycles)
- WallTime (gap crossing): reduced from 1100–1534 steps → **~243 steps** after Y-aware routing

---

## What Failed and Why (Engineering Lessons)

Three fine-tuning attempts failed, each teaching something concrete:

- **Uncapped escalation penalty** — arithmetic progression reached −5.7M at step 1882, collapsing Q-values for all wall-adjacent states across the network
- **Bonus cycling exploit** — a reward bonus safe at +29/step created a net-positive 2-step cycle at +279 per cycle; bonuses must be analysed at the *cycle level*, not per step
- **Catastrophic forgetting** — fine-tuning with conflicting shaped rewards overwrote the base policy; the right call was to stop training and deploy the FSM wrapper instead

---

## Model Progression

| Variant | Key Technique | Result |
|---|---|---|
| V1 Vanilla DDQN | Baseline | Stuck spiral |
| V2 Dueling + PER | Value/advantage decomposition | Better rare-event sampling |
| V3 3-Step PER | Multi-step returns | Faster credit propagation |
| V4 Sensor Shaping | Sonar-aligned rewards | Backfired — rewarded wall-hugging |
| **V6 FS-32 + Escape** | k=32 temporal memory + 3-tier shaping | ✅ −1982.9, std 7.99 |
| **L2 Curriculum** | Obs augmentation + dist shaping + osc detection | ✅ ~90% win rate |
| **CHIMERA v6.0** | Exploit cap + genuine win saver | ✅ 96%+ win rate, 0% stuck |
| **CHIMERA Final** | FSM + frozen v6 weights | ✅ **Overall Rank 6** |

---

## Stack
`Python` · `PyTorch` · `NumPy` · `OpenCV` · Dueling Double DQN · Prioritized Experience Replay · 3-Step Returns · PPO · k=32 Frame Stacking · Potential-Based Reward Shaping · Curriculum Learning · Finite State Machine

---

## Acknowledgements
**Author:** Sunny Kumar · `sunnyk23@iitk.ac.in` · Roll No. 231052  
**Course:** CS780 Machine Learning Capstone · IIT Kanpur  
**Department:** Computer Science & Engineering  
**Instructor:** Prof. Ashutosh Modi  
**Platform:** Codabench · Username `s_231025`

---
*All 18+ training scripts, reward-shaping designs, and architectural decisions were developed independently through direct observation of agent behaviour, training logs, and visualiser analysis.*
