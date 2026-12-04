# Guide 02: Weight Sharing, Atomic Tokens, Dense Probes & Muon (`exp1` & `exp2`)

If you only have **1.5 million parameters** (`~6 MB`) and **1.0–1.5 million training tokens** on a laptop, every weight and every token counts. Experiments 1 and 2 (`69 + 70 = 139` multi-seed runs, all zero-leakage verified) tested concrete levers to answer: **how do you get the most reasoning per parameter and per 100K tokens?**

---

## 1. Looping 2 Wide Blocks Beats 3×–6× Larger Unshared Stacks (`exp1`)

![Experiment 1 Parameter Efficiency](../figures/fig2_exp1_param_efficiency.svg)

First, Part 1A (`V0–V7`, `3` seeds, `~1.52M` params, `1.50M` actual tokens) stripped out `v1.0`'s exotic glue. Replacing sparse `LatentMoE` with plain **Dense SwiGLU** (`V4`) gave the biggest single jump (`11.97%` vs `9.26%`, `+2.71 pp`), and deleting `Engram`, `SpecialistBank`, `LatentMoE`, and `AttnRes` altogether (`V7_clean_minimal`) still beat `V0` (`10.25%` avg, `9.63%` `L3`).

Then Part 1B (`45` runs = `3` scales × `3` topologies × `5` seeds at `1.00M` tokens, pure DeltaNet+Attention AR) uncovered our biggest parameter-efficiency law:

| Model | Total Params | Unique Blocks × Loops = Effective Depth | `Avg(L1–L3)` (`5` Seeds) | Capability per 1M Params |
| :--- | ---: | :---: | :---: | :---: |
| `0.5M_unshared_4L` | `499,320` | `4 × 1 = 4L` (`d=96`) | `8.08 ± 1.15%` | `16.17` |
| **`0.5M_looped_2x6`** | `501,896` | `2 × 6 = 12L` (`d=128`) | **`11.70 ± 2.10%`** | **`23.32`** *(peak!)* |
| `1.5M_unshared_4L` | `1,522,128` | `4 × 1 = 4L` (`d=160`) | `8.45 ± 1.09%` | `5.55` |
| **`1.5M_looped_2x4`** | `1,496,112` | `2 × 4 = 8L` (`d=224`) | **`15.48 ± 0.31%`** | `10.35` |
| `3.0M_unshared_4L` | `3,016,608` | `4 × 1 = 4L` (`d=240`) | `7.85 ± 0.96%` | `2.60` |
| `3.0M_looped_2x6` | `3,002,576` | `2 × 6 = 12L` (`d=320`) | `12.66 ± 1.51%` | `4.22` |

Look at those paired 5-seed comparisons:
* **`1.5M_looped_2x4` vs `1.5M_unshared_4L`:** **`+7.03 pp`**, $`t = 12.50,\ p = 0.000236`$ (`5/5` seeds won; `L2` jumped `9.2×` from `1.33% → 12.22%`!).
* **`0.5M_looped_2x6` vs `3.0M_unshared_4L`:** **`+3.85 pp`**, $`t = 3.73,\ p = 0.0202`$ (`5/5` seeds won)—a **`6×` smaller** looped model beat a `3.02M` unshared model!
* **Honest negative finding (`3.0M` under-trained!):** At `1.00M` tokens, `3.0M_looped_2x4` (`11.78%`) lost to `1.5M_looped_2x4` (`15.48%`, $`p = 0.0236`$). Why? With `3.0M` weights and only `1.0M` tokens (`0.33` tokens per parameter), wider unshared matrices don't see enough gradient steps to converge. Looping `2` wider blocks `4×` both **doubles depth** (`4L → 8L`) AND **multiplies gradient reuse per parameter `4×`**!

Run this 20-line PyTorch check to compare `unshared_4L` vs `looped_2x4` parameter counts and gradient flow:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)


class TinyStack(nn.Module):
    def __init__(self, d: int, n_unique: int, repeats: int):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)) for _ in range(n_unique)])
        self.repeats = repeats
        self.depth_emb = nn.Embedding(n_unique * repeats, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        step = 0
        for _ in range(self.repeats):
            for blk in self.blocks:
                x = x + blk(x + self.depth_emb.weight[step])
                step += 1
        return x


unshared_4L = TinyStack(d=160, n_unique=4, repeats=1)
looped_2x4 = TinyStack(d=224, n_unique=2, repeats=4)
p_un = sum(p.numel() for p in unshared_4L.parameters())
p_lp = sum(p.numel() for p in looped_2x4.parameters())
print(f"unshared_4L: d=160, effective_depth=4, params={p_un:,}")
print(f"looped_2x4:  d=224, effective_depth=8, params={p_lp:,} (same budget, 2x depth + wider!)")
```

Expected CPU output:
```text
unshared_4L: d=160, effective_depth=4, params=412,160
looped_2x4:  d=224, effective_depth=8, params=404,544 (same budget, 2x depth + wider!)
```

*(Bonus from `exp1`: simulated `FP8 E4M3` and `BF16` matched `FP32` with `0.00` degradation on all three `1.5M` checkpoints!)*

---

## 2. Three Big Token-Efficiency Wins + One Honest Null (`exp2`)

Keeping `looped_2x4` (`~1.50M` params) fixed, `exp2` ([../exp2_token_efficiency.py](../exp2_token_efficiency.py)) swept `50K → 150K → 500K → 1.5M` tokens across `4` controlled axes (`5` seeds each):

![Experiment 2 Token Efficiency](../figures/fig3_exp2_token_efficiency.svg)

1. **Axis 2A — Tokenizer Atomicity (`+7.48 pp`, $`p = 0.00363`$):**
   * `tok_byte` (`1.124 B/tok`) scored **`0.00%`** across all 5 seeds because every `swap a,b` shattered into 8 tiny byte tokens!
   * Standard `tok_bpe` (`2.302 B/tok`) reached only `8.59 ± 1.32%`.
   * **`tok_superbpe_op_atomic`** (`2.967 B/tok`) kept whole operators atomic and jumped to **`16.08 ± 3.08%`** (`5/5` wins vs `bpe`, plus highest `OOD-2op = 3.33%`), while `tok_philosopher_v1` (`3.212 B/tok`) reached `19.63 ± 1.08%` (`+3.55 pp` vs `op_atomic`, $`p = 0.098`$ n.s., helped by extra domain compression).
2. **Axis 2B — Supervision Density (`+16.52 pp`, $`p = 0.000254`$):**
   * Training on `<ans>` alone (`sup_ans_only`) stalled at **`7.19 ± 3.21%`**—even though it saw more puzzles!
   * Adding `<think> + <ans>` jumped to **`17.19 ± 1.97%`** (`+10.00 pp`, $`p = 0.00242`$, `5/5`).
   * Adding lightweight **intermediate state probes** (`sup_intermediate_state`, supervising hidden states at every `py:`/`story:` step) stacked another **`+6.52 pp`** to **`23.71 ± 1.34%`** (`L1 = 45.78%`, $`p = 0.000477`$, `5/5`)! Dense step-by-step feedback tells every intermediate layer whether it tracked `(a, b, c, clk)` right *now*, instead of waiting 40 tokens for one sparse final gradient.
3. **Axis 2C — Muon Orthogonalized Momentum (`+6.44 pp`, $`p = 0.00420`$):**
   * `opt_adamw`: `4.00%` at `500K` → `18.37 ± 1.16%` at `1.5M`.
   * **`opt_muon`**: **`11.04%`** at `500K` (**`2.76×` AdamW at the midpoint!**) → **`24.81 ± 1.46%`** at `1.5M` (`5/5` wins, `L3` nearly doubled `6.45% → 12.00%`).
   * Mixing zero-leakage local curated traces (`opt_muon_curated_mix`) tied `opt_muon` at `24.81%` (`L1 = 46.67%`), with higher cross-seed variance (`±2.89` vs `±1.46`).
4. **Axis 2D — Honest Null Result: Goldilocks SFT Sampling (`+1.04 pp`, $`p = 0.407`$):**
   * Targeting `20–75%` solve-rate buckets gave `27.63 ± 2.97%` vs Uniform's `26.59 ± 1.51%` (`1.045×` speedup, `3/5` wins—pure noise!). Under offline SFT, every puzzle already has a gold teacher label, so reweighting difficulty buckets mostly shifted capacity from `L2` to `L1`. Goldilocks targeting belongs in **online self-play** (`exp4`), where too-hard puzzles produce zero verified rollouts.

---

## 3. How Muon Works in 12 Lines of PyTorch

Standard gradient descent pushes a 2D weight matrix $`W`$ along its momentum matrix $`G`$. The catch: in real neural networks, $`G`$ is usually **lopsided**—one or two singular directions are huge (say `100×` larger), while the other subtle reasoning directions are tiny (`0.01`), so AdamW spends most of its step along the loudest directions.

**Muon** ([../philosopher_v2/optimizers.py](../philosopher_v2/optimizers.py), `zeropower_via_newtonschulz5`) fixes this for every 2D hidden matrix using **5 matrix-multiply steps** of Newton-Schulz iteration:

```math
X_{k+1} = a X_k + (b A_k + c A_k^2) X_k, \qquad A_k = X_k X_k^\top
```

with constants $`a = 3.4445,\ b = -4.7750,\ c = 2.0315`$. That fast polynomial pushes every nonzero singular value of $`G`$ close to **`1.0`**, turning a lopsided gradient matrix into an orthogonal update where *all* directions learn at equal speed! Run it on CPU right now and watch the condition number collapse from `>100` to `~1.5`:

```python
import torch

torch.manual_seed(0)


def newton_schulz_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


# Build a lopsided 8x8 gradient where one direction is 100x louder than the rest
U, _ = torch.linalg.qr(torch.randn(8, 8))
V, _ = torch.linalg.qr(torch.randn(8, 8))
raw_sv = torch.tensor([100.0, 20.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1])
G = U @ torch.diag(raw_sv) @ V.T

O = newton_schulz_5(G, steps=5)
sv_after = torch.linalg.svdvals(O)
print("raw singular values:  ", [round(v, 2) for v in raw_sv.tolist()])
print("after 5 NS steps:     ", [round(v, 2) for v in sv_after.tolist()])
print("condition ratio raw->NS:", round(float(raw_sv[0] / raw_sv[-1]), 1), "->", round(float(sv_after[0] / sv_after[-1]), 2))
```

Expected CPU output:
```text
raw singular values:   [100.0, 20.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1]
after 5 NS steps:      [1.16, 0.85, 0.8, 0.75, 0.72, 0.69, 0.68, 0.46]
condition ratio raw->NS: 1000.0 -> 2.52
```

In just 5 cheap matmuls (no slow SVD!), the ratio between the loudest and quietest singular directions plunged from **`1000.0`** to **`2.52`**, lifting the subtle medium directions (`0.5`–`5.0`) right up alongside `100.0`! That is why Muon hit `2.76×` AdamW's score at `500K` tokens.

---

## Check Yourself
1. Why did `3.0M_unshared_4L` score *worse* (`7.85%`) than `0.5M_looped_2x6` (`11.70%`) at `1.0M` tokens? *(Token starvation: `0.33` tokens/param left `3.0M` unshared weights under-trained, while `0.5M` looped reused its weights `6×` per pass.)*
2. Why did `sup_ans_only` lose by `-16.52 pp` to `sup_intermediate_state` despite seeing more examples per 1.5M tokens? *(Sparse end-of-sequence supervision starves hidden layers of credit assignment on multi-step state updates.)*

Next, let's plug `wreath-deltanet v1.2`'s algebraic gears into `Philosopher v2.0` and run the AR vs. Diffusion showdown in [03_wreath_v12_and_diffusion_vs_ar.md](03_wreath_v12_and_diffusion_vs_ar.md).
