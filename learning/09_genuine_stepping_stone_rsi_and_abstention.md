# Guide 09: Genuine Stepping-Stone RSI & Native Verify-Then-Abstain (`exp7`)

At the end of Guide 07 (`exp6`), two big problems remained unsolved:
1. **Unsolved #1 (Genuine RSI vs. Fixed Data):** Even after saturating `12M` `B0_sat` so `C0_fixed_data` stopped climbing on `L1`, none of our RSI arms beat `C0` statistically (`p >= 0.12`) because jumping straight from `L1` to `L2/L3` harvested only **`~4.5–6.0` Goldilocks discoveries per session**.
2. **Unsolved #2 (Native Contradiction Abstention):** Even with `0.937` AUROC on answerable tasks, `12M` models still hallucinated on **`66–85%`** of impossible/contradictory prompts!

Experiment 7 ([../exp7_genuine_rsi_and_abstention.py](../exp7_genuine_rsi_and_abstention.py), modules [../philosopher_v2/stepping_stone_rsi.py](../philosopher_v2/stepping_stone_rsi.py) and [../philosopher_v2/abstention_trainer.py](../philosopher_v2/abstention_trainer.py)) tackled both head-on across all `5` seeds (`[42, 123, 2026, 777, 999]`) starting from the exact same `exp6` saturated `12M` `B0_sat` checkpoints—**solving Unsolved #1 rigorously (`5/5` seeds, $`p < 0.05`$) AND exposing the exact architectural reason pure-neural `12M` abstention floored at `~50%`!**

![Experiment 7 High-Yield Stepping-Stone Genuine RSI and Native Abstention](../figures/fig11_exp7_genuine_rsi_and_abstention.svg)

---

## 1. Why `90` Discoveries/Session Beat `~5` (`Part 7A` — Unsolved #1 Solved!)

Think of climbing a rock wall. If the next handhold is 10 feet above your head (`L1` straight to random `L2/L3`), you jump `720` times and grab it only `5` times—not enough practice to level up.

In `exp7` Part 7A, we kept **exact step parity (`512` gradient steps = `8` sessions × `64` steps, matched `lr = 8e-5`)** against `C0_fixed_data` and raised our **zero-oracle** discovery stream `~18×` (`4.5–6.0 →` **`90.23 ± 4.65` novel beyond-L1 discoveries/session** on `R1`!) using three clean ideas (`160` challenges × `K = 16` rollouts/session):
1. **Smooth Stepping-Stone Rungs (`L1.25 → L3.00`) + Quotient-Equivalence Novelty:** Instead of leaping from `2` operations to `6` operations, we add intermediate rungs (`L1.25, L1.50, L1.75, L2.00, ...`) unlocked by domain mastery (`63.0` direct verified wins/session on `R1`).
2. **Hindsight Prefix Harvesting (`py:`/`story:`):** Suppose a model tries a 5-step puzzle, nails Steps `1–3` cleanly, and slips on Step `4`. Instead of throwing away the whole rollout, our verifier salvages the verified 3-step prefix as a brand-new `L1.5+` training example (`10.4` wins/session on `R1`)!
3. **Hindsight Model-Residual Chaining (`induce:`):** To discover 2-op/3-op array rules without an oracle, we inspect the model's *own* top-`6` predicted first primitives, apply them to find the residual transformation, and verify complete multi-op traces (`16.8` wins/session on `R1`)!

### Catching an `exp(20)` KL Explosion Bug During Development!

While building `R2_stepping_stone_grpo_simpo`, we caught a real math bug in our earlier Schulman $`k_3`$ reverse-KL estimator (`exp(delta) - delta - 1` where $`\delta = \log p_{\text{ref}} - \log p_{\text{cur}}`$): clamping `delta` at `±20` allowed a single outlier token (`delta = +13`) to produce $`e^{13} \approx 442,399`$, blowing up the loss! Clamping `delta` safely to **`±3.0`** caps worst-case per-token KL at $`e^3 - 3 - 1 \approx 16.09`$ without changing normal small-drift tokens at all. Watch it live on CPU:

```python
import torch

# Compare unbounded clamp(-20, 20) vs exp7's safe bounded Schulman k3 KL (max_delta=3.0)
def schulman_k3_kl(logp_cur: torch.Tensor, logp_ref: torch.Tensor, max_delta: float) -> torch.Tensor:
    delta = (logp_ref - logp_cur).clamp(-max_delta, max_delta)
    return torch.exp(delta) - delta - 1.0


# Normal token (small drift) vs rare outlier token (ref=-1.0, cur=-14.0 -> delta=+13.0)
logp_ref = torch.tensor([-0.4, -1.0])
logp_cur = torch.tensor([-0.6, -14.0])

kl_old = schulman_k3_kl(logp_cur, logp_ref, max_delta=20.0)
kl_safe = schulman_k3_kl(logp_cur, logp_ref, max_delta=3.0)

print("Normal token KL (old vs safe):", round(kl_old[0].item(), 4), "vs", round(kl_safe[0].item(), 4))
print("Outlier token KL (old clamp=20):", round(kl_old[1].item(), 1), "<- explodes!")
print("Outlier token KL (safe clamp=3):", round(kl_safe[1].item(), 2), "<- bounded (<= 16.09)!")
```

Expected CPU output:
```text
Normal token KL (old vs safe): 0.0214 vs 0.0214
Outlier token KL (old clamp=20): 442399.4 <- explodes!
Outlier token KL (safe clamp=3): 16.09 <- bounded (<= 16.09)!
```

### Part 7A 5-Seed Scoreboard (`12M` Saturated `B0_sat`, `512` Matched Steps)

| Arm (`n = 5` Seeds) | Novel / Sess | `L1` Strict (%) | `L2` Strict (%) | `L3` Strict (%) | **`mean(L1..L3)`** | **`beyond-L1 (L2..L3)`** | Verdict vs. `C0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Saturated `B0_sat`* | — | `93.56` | `17.33` | `6.00` | `38.96 ± 1.60%` | `11.67 ± 1.62%` | Shared starting point |
| `C0_fixed_data` | `0.00` | **`94.44`** | `20.22` | `5.33` | `40.00 ± 0.69%` | `12.78 ± 0.88%` | Compute-matched control |
| **`R1_stepping_stone_sft`** | **`90.23`** | `93.11` | **`25.33`** | **`7.11`** | **`41.85 ± 1.50%`** | **`16.23 ± 2.10%`** | **RIGOROUS `5/5` WIN!** `mean +1.85 pp` ($`p=0.0469`$), `L2..3 +3.45 pp` ($`p=0.0354`$) |
| `R2_grpo_simpo` | `82.85` | `86.44` | `21.33` | `5.56` | `37.78 ± 1.48%` | `13.45 ± 1.64%` | **Lost to `R1` by `-4.07 pp` ($`p=0.00019`$, `0/5`)** due to `-8.00 pp` `L1` drift |

* **Two Honest Lessons from Part 7A:**
  1. **Simple Filtered SFT (`R1`) Crushed On-Policy RL (`R2`):** Even with safe bounded KL, negative-gradient RLOO/SimPO updates pushed `R2`'s `L1` down `-8.00 pp` (`p = 0.0145`), whereas `R1` (verified stepping-stone SFT + `55%` replay + `0.10` bounded KL, `0/40` rollbacks) won `5/5` seeds against *both* `C0` and `R2`!
  2. **OOD Composition Stayed Null:** Held-out `OOD-2op` (`2.66%` vs `3.11%`), `OOD-3op` (`1.11%`), and `16-op` (`0.60%`) were statistically indistinguishable from `C0` ($`p \ge 0.178`$). Stepping-stone RSI climbed the in-distribution complexity ladder (`L1 → L2 → L3`), without yet generalizing to unseen rule compositions.

---

## 2. Replay-Only KL & Native Verify-Then-Abstain (`Part 7B`)

Next, we took each seed's validation-best Part 7A checkpoint and trained it for `600` steps on a strictly zero-leakage **`9,600`-item abstention pool** (`6,000` contradictory prompts teaching `<ans>UNCERTAIN</ans>` + `3,600` hard-consistent prompts—including **TRUE assertions** so the model cannot cheat with a lazy `"assert" => UNCERTAIN` shortcut!).

**Why Replay-Only KL Was Crucial:** When we first applied reverse-KL against the frozen `ref_model` across the *whole* mixed batch, training stalled! Why? Because `ref_model` had **never seen `UNCERTAIN` before**, so it assigned $`\log p_{\text{ref}}(\texttt{UNCERTAIN}) \approx -16`$—slapping a huge KL penalty onto the exact abstention tokens we were trying to teach! Masking KL to **apply strictly to `answerable_replay` rows** (`14/32` of each batch) locked ID knowledge in place while letting contradictory rows learn `UNCERTAIN` cleanly. See why in 20 lines on CPU:

```python
import torch

# Why Part 7B applies KL strictly to answerable_replay rows (never contradictory UNCERTAIN rows)
logp_cur_ans = torch.tensor([-0.35, -0.40])  # Answerable replay tokens
logp_ref_ans = torch.tensor([-0.30, -0.35])

# On contradictory rows, ref_model never saw UNCERTAIN -> logp_ref = -16.0 while model learns logp_cur = -0.2
logp_cur_abs = torch.tensor([-0.20, -0.25])
logp_ref_abs = torch.tensor([-16.0, -16.0])


def bounded_kl(cur: torch.Tensor, ref: torch.Tensor, max_delta: float = 3.0) -> torch.Tensor:
    # Forward KL penalty if ref assigns -16 to new abstention tokens
    d_rev = (ref - cur).clamp(-max_delta, max_delta)
    kl_rev = torch.exp(d_rev) - d_rev - 1.0
    # Note: in reverse-KL, (cur - ref) is +15.8 -> ref strongly disagrees with UNCERTAIN!
    d_fwd = (cur - ref).clamp(-max_delta, max_delta)
    return kl_rev.mean().item(), (torch.exp(d_fwd) - d_fwd - 1.0).mean().item()


ans_rev, ans_fwd = bounded_kl(logp_cur_ans, logp_ref_ans)
abs_rev, abs_fwd = bounded_kl(logp_cur_abs, logp_ref_abs)

print(f"Answerable replay KL: rev={ans_rev:.4f}, fwd={ans_fwd:.4f} (tiny safe anchor)")
print(f"UNCERTAIN token KL:   rev={abs_rev:.4f}, fwd={abs_fwd:.4f} (fights learning UNCERTAIN!)")
print("Fix: mask KL to 0.0 on contradictory/hard_consistent rows -> replay-only KL!")
```

Expected CPU output:
```text
Answerable replay KL: rev=0.0013, fwd=0.0012 (tiny safe anchor)
UNCERTAIN token KL:   rev=2.0498, fwd=16.0855 (fights learning UNCERTAIN!)
Fix: mask KL to 0.0 on contradictory/hard_consistent rows -> replay-only KL!
```

**The Result (`5/5` Seeds, Exact `0.0` Frozen-`U2` Drift):**
* **Contradiction hallucination dropped `-30` to `-31 pp` across the board:** Native hallucination fell `100.00% →` **`68.67%`** (`-31.33 pp`, $`p = 0.00021`$, `5/5`), `Joint_Native_U2` fell `80.67% →` **`50.33%`** (`-30.33 pp`, $`p = 0.00230`$, `5/5`), and `Joint_Native_U3` fell `83.67% →` **`53.33%`** (`-30.33 pp`, $`p = 0.01452`$, `5/5`), with ID false-abstention at just **`1.48%`** ($`p = 0.163`$, indistinguishable from zero!).
* **Surprise Positive Collateral Gain (`5/5`!):** Instead of hurting normal reasoning, training verify-then-abstain *lifted* `mean(L1..L3)` by **`+4.22 pp`** (`40.96% → 45.18%`, $`p = 0.01238`$, `5/5`)—led by **`L2` jumping `+9.33 pp` (`25.11% → 34.44%`, $`p = 0.00503`$, `5/5`)**—and lifted satisfiable `TrueAssertSpec` accuracy **`+12.00 pp`** (`48.67% → 60.67%`, $`p = 0.046`$, honest `30.0%` false-abstain tax)!

---

## 3. The Architectural Mystery: Why Did Pure-Neural `12M` Floor Around `~50%`?

Look at Panel D of `fig11` above—when we broke down Part 7B's post-abstention hallucination by puzzle type, one number jumped right off the screen:
* `adv:contradictory_story` (`31–32` tokens): **`55.00%`** hallucination (`45.0%` recall)
* `adv:contradictory_py` (`26–28` tokens): **`60.00%`** hallucination (`40.0%` recall)
* **`adv:contradictory_induce` (`42` tokens): `91.00%` hallucination (`9.0%` recall!!)**

Why could a `12M` model catch nearly half of `story:` and `py:` contradictions, yet stay almost blind to `induce:` contradictions? Look inside the actual `ar_12m_deltanet` checkpoints (`checkpoints_v2/exp7/*.pt` and [../philosopher_v2/scale_presets.py](../philosopher_v2/scale_presets.py)): its two attention layers (`layers 3, 7`) use a **sliding attention window of `attn_window = 24` tokens** (`allowed = (diff >= 0) & (diff < 24)` in [../philosopher_v2/blocks.py](../philosopher_v2/blocks.py))!

In a `42`-token contradictory `induce:` prompt (`induce: [4,3,5] -> [5,3,4] ; [4,3,5] -> [5,4,6] ; [1,6,0] ->`), Demo 1 occupies tokens `[1..15]` and Demo 2 occupies `[17..31]`. The moment `<think>` starts at token **`42`**, Demo 1 is **`27–41` tokens behind (`> 24`)**—completely **invisible** to the sliding attention heads! Prove it in 18 lines of PyTorch on CPU:

```python
import torch

# Exact causal sliding-window mask from philosopher_v2/blocks.py (attn_window=24 in ar_12m_deltanet)
def visible_demo1_tokens(seq_len: int, demo1_slice: slice, query_pos: int, attn_window: int | None) -> int:
    idx = torch.arange(seq_len)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)        # [L, L], diff[q, k] = q - k
    allowed = diff >= 0                               # Causal: can only attend to past
    if attn_window is not None:
        allowed = allowed & (diff < attn_window)      # Sliding window: q - k < W
    return int(allowed[query_pos, demo1_slice].sum().item())


# Real 42-token contradictory induce: prompt -> Demo 1 is tokens [1..15], <think> starts at token 42
demo1 = slice(1, 16)                                  # 15 tokens in Demo 1
think_start = 42
seq_len = 48

vis_12m = visible_demo1_tokens(seq_len, demo1, think_start, attn_window=24)
vis_full = visible_demo1_tokens(seq_len, demo1, think_start, attn_window=None)

print(f"12M sliding window (W=24) sees {vis_12m:2d}/15 Demo-1 tokens at <think> start -> BLIND!")
print(f"Full causal attention (W=None) sees {vis_full:2d}/15 Demo-1 tokens at <think> start -> VISIBLE!")
```

Expected CPU output:
```text
12M sliding window (W=24) sees  0/15 Demo-1 tokens at <think> start -> BLIND!
Full causal attention (W=None) sees 15/15 Demo-1 tokens at <think> start -> VISIBLE!
```

That single experiment connects the whole `v3.0` story cleanly:
* Pure-neural `12M` with `attn_window = 24` hits a structural receptive-field ceiling around `50.3%` (`Joint_Native_U2`).
* Pairing the model with `exp10`'s prompt-only `O3` consistency gate drops contradiction hallucination all the way to **`1.0%`** (at `cov80`) without touching attention windows!
* And our upcoming `500M` flagship (`exp9`) removes the sliding window entirely (**`attn_window = None`**, Full Causal RoPE Attention) to test whether full attention shatters that wall natively!

---

## Check Yourself

1. What three zero-oracle mechanisms raised `exp7` Part 7A's discovery yield `~18×` over `exp6` (`~5 → 90.23`/session)? *(Smooth `L1.25–L3.00` stepping-stone rungs, Hindsight Prefix Harvesting on `py:`/`story:`, and Hindsight Model-Residual Chaining on `induce:`.)*
2. Why did `R1_stepping_stone_sft` beat `R2_stepping_stone_grpo_simpo` by `+4.07 pp` (`p = 0.00019`, `5/5`) even after fixing the `exp(20)` KL overflow? *(Negative-gradient RLOO/SimPO updates still caused `-8.00 pp` `L1` drift vs `C0`, while replay-anchored filtered SFT preserved `L1` within `-0.45 pp` of `B0_sat` while climbing `+5.11 pp` on `L2` and `+1.78 pp` on `L3`.)*
3. Why did `adv:contradictory_induce` stall at `91.0%` hallucination in Part 7B while `story:` dropped to `55.0%`? *(Because `contradictory_induce` prompts are `42` tokens long, placing Demo 1 `[1..15]` completely outside `ar_12m_deltanet`'s `attn_window = 24` sliding window as soon as `<think>` starts at token `42`!)*

Ready to see how we removed `attn_window = 24` and trained two real **`500M`** models (`MoE+Wreath` in `5.24 GB` and Net2Net `Dense` in `7.14 GB`) on a single 24 GB laptop? Continue to [10_training_500m_on_24gb_mac.md](10_training_500m_on_24gb_mac.md)!
