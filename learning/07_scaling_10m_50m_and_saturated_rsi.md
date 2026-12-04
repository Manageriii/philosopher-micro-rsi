# Guide 07: Scaling `10M–50M` & Saturated `12M` RSI (`exp6`)

In Guides 01–06, every model had `0.5M–3.0M` parameters. That left three huge open questions:
1. **Does scaling up `33×` (`1.5M → 50M` params) actually work on a single 24 GB laptop**, and does compositional out-of-distribution (`OOD`) reasoning climb with scale?
2. **If we saturate the bootstrap `B0` so `C0_fixed_data` stops climbing on `L1`**, does genuine Recursive Self-Improvement (`RSI`) finally beat `C0` at `12M` scale?
3. **Does scaling from `1.5M → 12M` fix reliability, calibration, and contradiction abstention?**

Experiment 6 ([../exp6_scale_10m_50m.py](../exp6_scale_10m_50m.py), presets in [../philosopher_v2/scale_presets.py](../philosopher_v2/scale_presets.py)) tested all three directly on a 24 GB Apple M4 Pro—producing our biggest monotonic wins *and* our sharpest honest diagnosis of what still gates genuine RSI.

![Experiment 6 1.5M-50M Scaling Law, Curated Bridge, 12M RSI and Reliability](../figures/fig8_exp6_scale_10m_50m.svg)

---

## 1. Scaling Laws, `tok/param`, and BF16 Memory Math (`Part 6A`)

Look at what happened when we held the training budget fixed at **`4.50M` tokens** (`superbpe_op_atomic`, `Muon` + `AdamW`, dense probes) and scaled `ar_deltanet` from **`1.49M` → `49.76M` parameters**:

| Preset (`n` seeds) | Params (`tok/p`) | Precision (`mb×ga`) | `avg(L1..L3)` (%) | `L3` Hard (%) | `OOD-2 / 3 / 4op` (%) | `curAI` F1 (%) | `MPS drv` / `RSS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ar_1_5m_deltanet` (`3`) | `1.49M` (`3.01`) | `FP32` (`32×1`) | `46.54 ± 4.69` | `30.00` | `1.48 / 2.22 / 0.56` | `7.81` | `7.9 / 0.9 GB` |
| `ar_12m_deltanet` (`3`) | `12.01M` (`0.37`) | `FP32` (`32×1`) | `62.84 ± 4.06` | `44.82` | `5.56 / 6.67 / 1.11` | `9.90` | `10.1 / 1.1 GB` |
| `ar_25m_deltanet` (`2`) | `24.99M` (`0.18`) | `BF16` (`24×1`) | `65.00 ± 1.32` | `45.00` | `3.33 / 10.00 / 2.50` | `12.03` | `7.3 / 1.2 GB` |
| **`ar_50m_deltanet`** (`1`) | **`49.76M`** (`0.09`) | `BF16` (`16×2`) | **`78.52`** *(1 seed)* | **`67.78`** | **`10.00 / 12.22 / 5.00`** | **`14.62`** | **`6.9 / 1.2 GB`** |

Two numbers in that table usually surprise beginners:
* **Even at $`0.09\text{ tok/param}`$ (severely token-starved!), `50M` climbed `+32.0 pp` over `1.5M`** (`46.54% → 78.52%`) and pushed `OOD-3op` strictly upward (`2.22% → 6.67% → 10.00% → 12.22%`) and `OOD-4op` strictly upward (`0.56% → 1.11% → 2.50% → 5.00%`), with `100%` causal `<think>` (`76.7% → 0.0%` when masked) and `0.00 pp` `BF16`/`FP8` quantization loss!
* **`50M` in `BF16` used *less* GPU memory (`6.92 GB`) than `12M` in `FP32` (`10.14 GB`)!** Why? Because `torch.bfloat16` stores every weight and activation in **2 bytes instead of 4 bytes** (`FP32`), cutting activation memory in half right away.

Check the exact weight-size and `tok/param` math on CPU right now:

```python
import torch

presets = [
    ("ar_1_5m_deltanet", 1_494_497, torch.float32),
    ("ar_12m_deltanet", 12_011_441, torch.float32),
    ("ar_25m_deltanet", 24_991_473, torch.bfloat16),
    ("ar_50m_deltanet", 49_763_209, torch.bfloat16),
]
budget_tokens = 4_500_000

for name, params, dtype in presets:
    bytes_per_param = torch.empty(1, dtype=dtype).element_size()
    weight_mb = (params * bytes_per_param) / (1024 ** 2)
    tok_per_param = budget_tokens / params
    print(f"{name:17s} | {str(dtype):14s} | weights={weight_mb:6.1f} MB | tok/param={tok_per_param:4.2f}")
```

Expected CPU output:
```text
ar_1_5m_deltanet  | torch.float32  | weights=   5.7 MB | tok/param=3.01
ar_12m_deltanet   | torch.float32  | weights=  45.8 MB | tok/param=0.37
ar_25m_deltanet   | torch.bfloat16 | weights=  47.7 MB | tok/param=0.18
ar_50m_deltanet   | torch.bfloat16 | weights=  94.9 MB | tok/param=0.09
```

### The `12M` 3-Way Pareto & Curated Bridge Trade-Off (`Part 6A` & `Part 6C`)
At `12M` parameters (`3` seeds, matched `4.50M` tokens), **no single architecture won every metric**:
* **`ar_12m_looped` (`2×4 = 8L`, `d = 640`)** won ID accuracy (`66.05 ± 0.56%`) and `curated_ai F1` (`12.41%`), **but collapsed on `16-op` length extrapolation** (`story_16op = 1.33%` vs `23.33%`, $`p = 0.0187`$, `0/3`).
* **`ar_12m_wreath_crt` (`3/3` full algebraic lock: `swap_neg = 0.0`, `crt_valley = 0.027–0.030`)** won `12M` long-horizon and `OOD-3op` extrapolation (`py_32op = 7.33%`, `story_32op = 6.00%`, `OOD-3op = 8.89%`), at an honest ID cost (`54.69%`, `-8.15 pp`).
* **`Part 6C` Curated Bridge Ablation (`ar_12m_deltanet`):** Spending `30.3%` (`1.37M`) of the `4.5M` tokens on zero-leakage curated traces multiplied `curated_ai F1` **`7.4×`** (`1.33% → 9.90%`, $`p = 0.00685`$, `3/3` wins!), at an honest opportunity cost of `-7.65 pp` on procedural `avg(L1..L3)` (`70.49% → 62.84%`).
* **Honest Null:** Across *all* `15/15` runs from `1.5M` to `50M`, held-out `curated_verifiable_strict` remained **`0.00%`** even while format validity reached `93.3–97.8%`—proving open-domain verifiable execution needs far more than `0.81–1.78M` curated tokens.

---

## 2. Gradient Accumulation (`16 × 2 = 32`) — Same Math, Half the Peak RAM

How did `50M` keep the exact same effective batch size (`32`) as `12M` while shrinking peak GPU memory to `6.92 GB`? **Gradient accumulation!**

Instead of pushing all `32` sequences through the network at once, you split them into `2` micro-batches of `16`, divide each micro-batch loss by `2`, and call `.backward()` twice *before* calling `opt.step()`. Because PyTorch **adds** (accumulates) gradients into `.grad` until `opt.zero_grad()`, the final gradient is mathematically identical! Prove it in 20 lines on CPU:

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
layer_full = nn.Linear(16, 4)
layer_acc = nn.Linear(16, 4)
layer_acc.load_state_dict(layer_full.state_dict())

x = torch.randn(32, 16)
y = torch.randn(32, 4)

# Full batch=32 forward+backward
layer_full.zero_grad()
loss_full = ((layer_full(x) - y) ** 2).mean()
loss_full.backward()

# Equivalent 2 micro-batches of 16 (half the peak activation memory!)
layer_acc.zero_grad()
grad_accum = 2
for mb_x, mb_y in zip(x.chunk(grad_accum), y.chunk(grad_accum)):
    mb_loss = ((layer_acc(mb_x) - mb_y) ** 2).mean() / grad_accum
    mb_loss.backward()

max_grad_diff = (layer_full.weight.grad - layer_acc.weight.grad).abs().max().item()
print(f"Full-batch loss: {loss_full.item():.4f}")
print(f"Max weight grad diff (32x1 vs 16x2): {max_grad_diff:.2e} (mathematically identical!)")
```

Expected CPU output:
```text
Full-batch loss: 1.3539
Max weight grad diff (32x1 vs 16x2): 4.47e-08 (mathematically identical!)
```

---

## 3. Saturating `B0` & Why Frontier Discovery Volume Gates Genuine RSI (`Part 6B`)

Remember the big flaw we caught in `exp4` (Guide 04)? At `1.5M`, bootstrap `B0` was under-trained (`L1 = 57.8%`), so the fixed-data control `C0_fixed_data` jumped `+14.7 pp` (`57.78% → 72.45%`) just by doing more gradient steps on `L1`.

In `exp6` Part 6B (`5` seeds on `ar_12m_deltanet`), we **eliminated that confound cleanly**:
1. We trained `B0_sat` for `1,200` `L1`+curated steps (`3.10M` tokens), saturating `val_L1` (`88.0% → 94.2%`) and fixed `L1 = 93.56%`.
2. When `C0_fixed_data` ran `480` more steps on the fixed `L1`+curated pool, its `L1` score stayed **dead flat at `93.55%`** (`diff = -0.00 ± 1.36 pp`, $`p = 0.9951`$), though residual transfer still nudged `L2` from `17.33% → 20.89%` (`+3.56 pp`, $`p = 0.0507`$).
3. All three RSI arms (`A2_goldilocks_sft`, `A3_grpo_rloo`, `A4_simpo_dpo`) ran with **`0/30` rollbacks** (compared to `23–27/40` rollbacks at `1.5M`!) and pushed `<think>` faithfulness to **`92.8–95.6%`**.
4. **Yet `0/3` RSI arms beat `C0_fixed_data` statistically** (every paired $`p \ge 0.12`$): strongest arm `A3_grpo_rloo` nudged `L2` `+1.33 pp` (`22.22%` vs `20.89%`, $`p = 0.178`$, `3/5` seeds) and `curated_ai F1` `+1.96 pp` (`12.01%` vs `10.05%`, $`p = 0.181`$, `4/5` seeds).

**Why?** Look at the session logs: with `120` challenges × `K = 6` rollouts (`720` rollouts/session), each session harvested only **`4.5–6.0` Goldilocks frontier wins** (`276–290` cumulative verified traces across `6` sessions). When a model only discovers `~5` genuinely new hard puzzles per session, `480` gradient steps cannot build a big enough self-play advantage over `C0`!

Simulate that exact Goldilocks discovery bottleneck in 15 lines of PyTorch:

```python
import torch

torch.manual_seed(7)


def simulate_goldilocks(n_challenges: int, k_rollouts: int, p_solve: float, n_sessions: int = 6) -> float:
    total_goldilocks = 0
    for _ in range(n_sessions):
        # Each challenge gets K independent rollouts; Goldilocks = solved at least once, not every time
        wins = (torch.rand(n_challenges, k_rollouts) < p_solve).sum(dim=1)
        is_goldilocks = (wins >= 1) & (wins <= max(1, k_rollouts // 2))
        total_goldilocks += int(is_goldilocks.sum().item())
    return total_goldilocks / n_sessions


for ch, k in [(120, 6), (480, 6), (120, 24)]:
    g = simulate_goldilocks(n_challenges=ch, k_rollouts=k, p_solve=0.01)
    print(f"challenges={ch:3d}, K={k:2d} ({ch * k:4d} rollouts/sess) -> ~{g:5.1f} Goldilocks frontier wins/sess")
```

Expected CPU output:
```text
challenges=120, K= 6 ( 720 rollouts/sess) -> ~  4.7 Goldilocks frontier wins/sess
challenges=480, K= 6 (2880 rollouts/sess) -> ~ 29.2 Goldilocks frontier wins/sess
challenges=120, K=24 (2880 rollouts/sess) -> ~ 26.0 Goldilocks frontier wins/sess
```

That is the clearest experimental lesson of the whole RSI arc: **parameter scale + saturated bootstrap stabilize self-play (`0/30` rollbacks), but high frontier discovery volume (`4×–10×` more challenges/rollouts per session) is still required for RSI to decisively beat fixed-data replay!**

---

## 4. Reliability Scaling (`1.5M → 12M`): What Improved & What Stayed Hard

Finally, we ran Pillar-A reliability calibration (`0.0` backbone drift across all `10/10` checkpoints) and `K = 1..8` test-time compute on `12M` (`control_C0` and validation-selected `best_val_rsi`):

| Reliability Metric (`5` Seeds) | `1.5M` (`exp5`) | `12M C0` (`exp6`) | `12M Best-Val RSI` (`exp6`) | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`U3_k_consistency` Comb+Adv AUROC** | `0.896 ± 0.020` | **`0.937 ± 0.008`** | **`0.937 ± 0.010`** | Strong monotonic jump in error detection! |
| **`U3` ID Sel@60 Accuracy** (Base `25.9% → 40.5%`) | `39.75%` | **`63.83%`** | **`65.31%`** | Abstaining on the bottom 40% lifts accuracy `+24–25 pp` |
| **Frozen `U2_conf_head` ID `ECE_w`** *(lower=better)* | `0.239` | **`0.138 ± 0.036`** | **`0.134 ± 0.057`** | Nearly **halved** (`4.2×–4.3×` below `U1_mean`'s `0.579`) |
| `U1_min_ans_prob` ID AUROC | `0.481` | `0.573` | `0.526` | `<ans>`-copying blindness persists even at `8×` scale! |
| Contradiction Hallucination (`U2` / `U3`) | `76.7% / 82.3%` | `78.3% / 85.0%` | `84.0% / 83.3%` | **Open safety limit:** `12M` still struggles to refuse impossible prompts |
| Hard TTC `K = 1 → 8` (`pass@8` vs `self_verify@8`) | `4.1 → 7.0%` / `5.8%` | `11.1 → 13.9%` / `11.0%` | `11.8 → 14.6%` / `11.8%` | `95%`-faithful `12M` rarely contradicts itself, so prompt-only `self_verify` flattens |

---

## Check Yourself
1. Why did `ar_50m_deltanet` (`49.76M` params) use less GPU driver memory (`6.92 GB`) than `ar_12m_deltanet` (`10.14 GB`)? *(Because `50M` combined `BF16` half-precision tensors with `16×2` gradient accumulation, slashing peak activation memory while preserving the exact `batch = 32` gradient.)*
2. Why did saturating `B0_sat` matter before claiming RSI worked or failed? *(When `C0_fixed_data` has `0.00 pp` `L1` gain, any remaining difference between RSI and `C0` reflects true frontier discovery rather than unfinished bootstrap training.)*
3. Why did prompt-only `self_verify@8` help `1.5M` (`+1.71 pp`) in `exp5` but stay flat at `12M` in `exp6`? *(At `12M`, `<think>` faithfulness hit `95%`, so almost every wrong rollout was still internally consistent with its own `<think>`—leaving little for a prompt-only consistency check to filter out.)*

You have finished all 7 study guides! Review the complete multi-seed tables, paired $`t/p`$ tests, and executive synthesis in [../LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md) or return to [00_start_here.md](00_start_here.md).
