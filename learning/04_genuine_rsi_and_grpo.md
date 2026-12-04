# Guide 04: Genuine RSI, Fixed-Data Controls, GRPO & SimPO (`exp4` & `exp4c`)

How do you prove a small AI model actually improved *itself* through self-play—instead of just getting lucky or benefiting from extra gradient steps on data it already had?

Experiments `exp4` ([../exp4_rsi_showdown.py](../exp4_rsi_showdown.py)) and `exp4c` ([../exp4c_v1_vs_v2_curated_rsi.py](../exp4c_v1_vs_v2_curated_rsi.py)) answer that question with a brutal scientific test: **every self-play algorithm must race a compute-matched `C0_fixed_data` control** that starts from the exact same birth checkpoint and runs the exact same number of gradient steps using *only* the initial bootstrap pool (zero self-play!).

![Phase 2 RSI Showdown and WSP Audit](../figures/fig5_exp4_rsi_and_wsp.svg)

---

## 1. Why `C0_fixed_data` Caught Fake RSI at `1.5M` Scale (`exp4`)

In `exp4`, all `6` arms started from the exact same `L1`-only birth checkpoint `B0_s` (`M1_ar_deltanet`, `1,494,497` params, `57.78 / 3.78 / 0.89%` strict exact across `5` seeds) and ran **exact `800` gradient steps** (`8` sessions × `100` steps):

| Arm (`800` Steps, `5` Seeds) | `L1` Strict (%) | `L2` Strict (%) | `L3` Strict (%) | Rollbacks (`40` sess.) | Rollout `<think>` Valid (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Birth `B0_s` | `57.78 ± 2.22` | `3.78 ± 1.69` | `0.89 ± 0.93` | *N/A* | *N/A* |
| **`C0_fixed_data` (No Self-Play)** | **`72.45 ± 6.82`** | **`9.33 ± 2.16`** | `3.55 ± 2.88` | `0/40` | *N/A* (`99.4%` L1 exam) |
| `A1_sft_v1` *(len hack + rollback)* | `60.00 ± 4.45` | `7.55 ± 3.28` | `2.44 ± 3.72` | **`27/40`** | `88.9%` (`S8: 83.3%`) |
| `A1_sft_proc` *(proc + rollback)* | `62.67 ± 6.32` | `6.22 ± 3.00` | `2.89 ± 2.31` | **`23/40`** | `88.6%` (`S8: 83.4%`) |
| `A2_goldilocks_sft` | `66.89 ± 6.16` | `8.22 ± 4.62` | `2.44 ± 1.45` | **`0/40`** | **`96.5%`** |
| `A3_grpo_rloo` | `64.67 ± 4.54` | `6.89 ± 2.88` | `2.67 ± 3.10` | **`0/40`** | **`96.6%`** |
| `A4_simpo_dpo` | `65.33 ± 5.63` | `7.33 ± 4.82` | **`4.22 ± 2.65`** | **`0/40`** | **`96.3%`** |

Look at what would have happened **without** `C0_fixed_data`: seeing `A2_goldilocks_sft` jump from `57.8% → 66.9%` `L1` and `3.8% → 8.2%` `L2` would look like an exciting self-play breakthrough!

With `C0_fixed_data` on the scoreboard, the truth jumps off the page: **`0/5` RSI arms rigorously beat `C0_fixed_data`** (`A4_simpo_dpo` edged `L3` at `4.22%` vs `3.55%`, `+0.67 pp`, $`p = 0.467`$ — inside noise). Why? Because `B0_s` (`57.8%` `L1`) had not finished squeezing all the clean signal out of its `3,000`-puzzle `L1` bootstrap pool yet! Spending half of every gradient step on noisy self-discovered traces could not beat `800` extra clean supervised steps until the base pool saturates.

---

## 2. Three Real Algorithmic Lessons Inside Self-Play

Even though `C0` won the `800`-step `1.5M` race, comparing the `5` self-play arms + `11` 3-seed anti-collapse ablations revealed **three sharp mechanisms** inside [../philosopher_v2/rsi_algorithms.py](../philosopher_v2/rsi_algorithms.py):

1. **Elitist Weight Rollback (`A1`) Freezes Learning:** `A1_sft_v1` rolled back **`27/40`** sessions (freezing `seed=123` on all `8/8` sessions at `54.4%`!) and `A1_sft_proc` rolled back **`23/40`** sessions. Whenever a single session dipped slightly on `val_exam_v2`, elitist rollback threw away all progress, and rollout `<think>` validity decayed from `94.9% → 83.3%`. Replacing rollback with a smooth **KL anchor (`A2/A3/A4`)** dropped rollbacks to **`0/40`**, pushed rollout `<think>` validity to **`96.3%–96.6%`**, and lifted `L1` `+4.7` to `+6.9 pp` above `A1_sft_v1`.
2. **Learning from Both Wins and Losses (RLOO / GRPO & SimPO):**
   * **RLOO (`A3_grpo_rloo`):** Generate $`K = 8`$ rollouts for the same puzzle, score each rollout $`r_i \in \{0, 1\}`$ with the deterministic process verifier, and compute the leave-one-out advantage:
     ```math
     A_i = r_i - \frac{1}{K - 1} \sum_{j \ne i} r_j
     ```
     Winning rollouts get positive $`A_i > 0`$ (push probability up), failed rollouts get negative $`A_i < 0`$ (push probability down), and if *all* $`K`$ rollouts fail (`[0, 0, 0, 0]`), $`A_i = 0`$ cleanly! A non-negative **Schulman reverse-KL penalty** ($`e^{\delta} - \delta - 1 \ge 0`$, where $`\delta = \log \pi_{\text{ref}} - \log \pi`$) stops the policy from collapsing into gibberish.
   * **SimPO (`A4_simpo_dpo`):** Pairs a verified win against a **near-miss failure on the exact same prompt** (e.g., right `<ans>` with wrong `<think>`, or 1 digit off) and pushes the win's average token log-probability above the failure's by a target margin $`\gamma`$:
     ```math
     \mathcal{L}_{\text{SimPO}} = -\log \sigma\!\left(\beta \cdot (\bar{\ell}_{\text{win}} - \bar{\ell}_{\text{fail}}) - \gamma\right)
     ```
3. **Bootstrap Replay (`>= 40%`) Prevents Collapse:** In `exp4`'s 3-seed ablation sweep on `A4`, cutting bootstrap replay to **`0%` (`replay_0pct`) collapsed `L1` from `66.30%` down to `58.52%`** (and `L3` from `5.19% → 1.85%`), nearly wiping out all learning above `B0_s` (`57.78%`). Removing the KL anchor (`stab_none`) halved `L3` (`5.19% → 2.59%`), and switching from process-strict to outcome-only filtering dropped `L3` from `5.19% → 3.33%`.

Run this CPU snippet to see **RLOO advantages + Schulman KL** and **SimPO margin loss** in action:

```python
import torch
import torch.nn.functional as F


def rloo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    # rewards: [K] in {0.0, 1.0}
    K = rewards.numel()
    baseline = (rewards.sum() - rewards) / max(1, K - 1)
    return rewards - baseline


def schulman_kl(logp_policy: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    # Always >= 0: equals 0 iff logp_policy == logp_ref
    log_ratio = logp_ref - logp_policy
    return (torch.exp(log_ratio) - log_ratio - 1.0).mean()


def simpo_loss(win_avg_logp: torch.Tensor, fail_avg_logp: torch.Tensor, beta: float = 2.0, gamma: float = 0.5) -> torch.Tensor:
    margin = beta * (win_avg_logp - fail_avg_logp) - gamma
    return -F.logsigmoid(margin).mean()


# 1. Mixed K=4 group vs all-fail K=4 group
print("RLOO mixed [1,0,1,0]:", [round(v, 3) for v in rloo_advantages(torch.tensor([1.0, 0.0, 1.0, 0.0])).tolist()])
print("RLOO all-fail [0..0]:", [round(v, 3) for v in rloo_advantages(torch.tensor([0.0, 0.0, 0.0, 0.0])).tolist()])

# 2. Schulman KL stays >= 0 even when policy shifts up or down
lp_ref = torch.tensor([-1.0, -1.2, -0.8])
lp_same = lp_ref.clone()
lp_shifted = torch.tensor([-0.6, -1.7, -0.5])
print("Schulman KL (same -> shifted):", round(float(schulman_kl(lp_same, lp_ref)), 4), "->", round(float(schulman_kl(lp_shifted, lp_ref)), 4))

# 3. SimPO loss drops as winning trace pulls ahead of near-miss failure
print("SimPO loss (tied -> win ahead):", round(float(simpo_loss(torch.tensor([-1.0]), torch.tensor([-1.0]))), 4), "->", round(float(simpo_loss(torch.tensor([-0.5]), torch.tensor([-1.5]))), 4))
```

Expected CPU output:
```text
RLOO mixed [1,0,1,0]: [0.667, -0.667, 0.667, -0.667]
RLOO all-fail [0..0]: [0.0, 0.0, 0.0, 0.0]
Schulman KL (same -> shifted): 0.0 -> 0.0866
SimPO loss (tied -> win ahead): 0.9741 -> 0.2014
```

Now watch why **`0%` replay causes catastrophic forgetting** while **`40%` replay keeps old skills alive** on a 2-skill linear classifier in 20 lines of CPU PyTorch:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
# Old skill (L1 bootstrap) vs New noisy skill (self-play)
X_old = torch.randn(40, 8)
y_old = (X_old[:, 0] + X_old[:, 1] > 0).long()
X_new = torch.randn(40, 8)
y_new = (X_new[:, 2] - X_new[:, 3] > 0).long()

for replay_frac in [0.0, 0.4]:
    torch.manual_seed(1)
    model = nn.Linear(8, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.2)
    # Pretrain on old skill (birth B0)
    for _ in range(40):
        opt.zero_grad(); F.cross_entropy(model(X_old), y_old).backward(); opt.step()
    acc_birth = float((model(X_old).argmax(-1) == y_old).float().mean()) * 100.0
    # Update on new skill with or without old replay
    for _ in range(60):
        opt.zero_grad()
        loss_new = F.cross_entropy(model(X_new), y_new)
        loss = (1.0 - replay_frac) * loss_new + replay_frac * F.cross_entropy(model(X_old), y_old)
        loss.backward(); opt.step()
    acc_after = float((model(X_old).argmax(-1) == y_old).float().mean()) * 100.0
    print(f"replay={int(replay_frac*100):2d}% -> old skill retention: {acc_birth:.1f}% -> {acc_after:.1f}%")
```

Expected CPU output:
```text
replay= 0% -> old skill retention: 97.5% -> 62.5%
replay=40% -> old skill retention: 97.5% -> 77.5%
```

---

## 3. Why `v1.0`'s Ceiling Was Architectural, Not Just an RSI Bug (`exp4c`)

![Experiment 4c v1 vs v2 Curated RSI](../figures/fig6_exp4c_v1_vs_v2_curated.svg)

Could `Philosopher v1.0` ([../checkpoints/brain.pt](../checkpoints/brain.pt)) have broken through its `40%` wall if we only fixed its 6 RSI-loop bugs *without* changing its broken architecture?

`exp4c` tested this directly across `5` seeds (`600` matched gradient steps = `240` zero-leakage curated traces + `360` procedural/RSI steps):
* **Fixing all 6 `v1.0` RSI bugs externally (`v1_0_better_rsi_curated`) did NOT break `v1.0`'s ceiling:** `33.33%` `L1`, `10.67%` `L2`, `0.89%` `L3`, `0.00%` `OOD-2op` — trailing `v1_0_fixed_data_control` (`36.45 / 11.11 / 1.11%`, $`p > 0.12`$).
* **`v2.0` (`v2_0_curated_rsi`) beat bug-fixed `v1.0` on `5/5` seeds** on `L1_strict` (`44.22%` vs `33.33%`, **`+10.89 pp`**, $`p = 0.0116`$), `L3_strict` (`2.44%` vs `0.89%`, **`+1.55 pp`**, $`p = 0.0046`$), and clean `ai_think_38` Word F1 (`2.34%` vs `1.39%`, $`p = 0.0122`$).
* **Honest trade-off & `1.5M` Capacity Wall:** Pre-converged `v1.0` kept higher `L2` (`10.7–11.1%` vs `5.6–5.8%`) and `curated_ai_test` F1 (`13.2–15.9%` vs `5.9–6.2%`) than `600`-step from-scratch `v2.0`, AND **every `1.5M` model (`v1.0` and `v2.0`) scored `0.00%` on the `120` held-out `verifiable_frontier` problems (`curated_ver_test`)**. That hard `0.00%` wall is why scaling from `1.5M` to `10M–50M` (`exp6`) matters!

---

## Check Yourself
1. Why is `C0_fixed_data` mandatory before claiming RSI? *(Because extra steps on an under-converged bootstrap pool can raise accuracy even with zero self-play.)*
2. What happened in `exp4` when `replay_ratio` was set to `0%` on `A4_simpo_dpo`? *(L1 collapsed from `66.30%` down to `58.52%`—almost back to the `57.78%` birth checkpoint.)*

Next: can a model **edit its own weights in a single forward pass** without backpropagation? Let's inspect Weight-Space Programming and our falsification controls in [05_weight_space_programming.md](05_weight_space_programming.md).
