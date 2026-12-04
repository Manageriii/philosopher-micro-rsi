# Guide 03: Wreath `v1.2` Gears & Diffusion vs. Autoregressive Decoding (`exp3`)

In Guide 01, `v1.0` had two deep architectural wounds: its signed swap-box never locked (`snap_box_ready = False`, `-27.8 pp` crash when snapped), and its parallel block-diffusion `<think>` tokens were causally ignored (`0.00 pp` drop).

Experiment 3 ([../exp3_wreath_and_decoding.py](../exp3_wreath_and_decoding.py), `40` runs = `8` param-matched `~1.50M` models × `5` seeds at `1.50M` tokens) ported `wreath-deltanet v1.2`'s algebraic gears into `Philosopher v2.0` ([../philosopher_v2/wreath_gears.py](../philosopher_v2/wreath_gears.py)) and put **Autoregressive (AR)**, **4-Pass Parallel Block Diffusion (`M4`)**, and **Semi-AR Diffusion (`M5`)** head-to-head.

![Experiment 3 Wreath v1.2 and Decoding Showdown](../figures/fig4_exp3_wreath_and_decoding.svg)

---

## 1. Prime-Power CRT Clocks ($`\mathbb{Z}_4 \times \mathbb{Z}_3`$): Modulo Without Gradient Cliffs

If you track a `12`-hour clock with a plain scalar `(clk + dt) % 12`, jumping from `11.9 → 0.0` creates a vertical cliff where gradients break. If you instead pack all `12` hours onto a single `2D` circle (`30°` per tick), adjacent hours sit close together and `v1.0` collapsed into the coarse `90°` subgroup ($`\mathbb{Z}_4`$, `85.9%` of ticks!).

The **Chinese Remainder Theorem (CRT)** splits a `12`-hour clock into **two tiny independent 2D circles** because $`12 = 4 \times 3`$ and $`\gcd(4, 3) = 1`$:
* **Gear 1 ($`\mathbb{Z}_4`$, `90°` per tick):** tracks `clk % 4` using right-angle turns (`0°, 90°, 180°, 270°`).
* **Gear 2 ($`\mathbb{Z}_3`$, `120°` per tick):** tracks `clk % 3` using wide equilateral-triangle turns (`0°, 120°, 240°`).

Every hour `0..11` has a unique `(clk % 4, clk % 3)` pair, every tick moves by at least `90°` (huge gap, immune to rounding drift!), and 2D rotations (`cos θ`, `sin θ`) are 100% smooth for backpropagation! Run this CPU snippet to watch CRT track `100` random clock ticks with zero error:

```python
import math
import torch

torch.manual_seed(0)


def rot2d(vec: torch.Tensor, theta: float) -> torch.Tensor:
    c, s = math.cos(theta), math.sin(theta)
    R = torch.tensor([[c, -s], [s, c]])
    return R @ vec


# Start at hour 0 -> both 2D hands point to [1.0, 0.0]
hand_z4 = torch.tensor([1.0, 0.0])  # 90 deg per tick (Z_4)
hand_z3 = torch.tensor([1.0, 0.0])  # 120 deg per tick (Z_3)
true_clk = 0

ticks = torch.randint(1, 6, (100,)).tolist()  # 100 random +1..+5 hour ticks
for dt in ticks:
    true_clk = (true_clk + dt) % 12
    hand_z4 = rot2d(hand_z4, dt * (2.0 * math.pi / 4.0))
    hand_z3 = rot2d(hand_z3, dt * (2.0 * math.pi / 3.0))

# Decode each 2D hand back to its residue mod 4 and mod 3
r4 = round((math.atan2(hand_z4[1].item(), hand_z4[0].item()) % (2 * math.pi)) / (2 * math.pi / 4)) % 4
r3 = round((math.atan2(hand_z3[1].item(), hand_z3[0].item()) % (2 * math.pi)) / (2 * math.pi / 3)) % 3
# Reconstruct exact hour mod 12 via CRT: (9*r4 + 4*r3) % 12
pred_clk = (9 * r4 + 4 * r3) % 12
print(f"After 100 ticks: true_clk={true_clk}, CRT(r4={r4}, r3={r3}) -> pred_clk={pred_clk} (exact={pred_clk == true_clk})")
```

Expected CPU output:
```text
After 100 ticks: true_clk=11, CRT(r4=3, r3=2) -> pred_clk=11 (exact=True)
```

---

## 2. Unsigned Householder Swap-Box ($`O(d) \cap \mathbb{R}_{\ge 0}^{d \times d} = S_d`$)

Why did `v1.0`'s Swap-Box crash `-27.8 pp` when snapped? Because `v1.0` allowed **negative entries** (`{-1, 0, +1}`), letting weights hide inside weird signed rotations (`mean_negative_entry_mass = 0.735`).

`wreath-deltanet v1.2` exploits a clean theorem of linear algebra: **the ONLY orthogonal matrices ($`G^\top G = I`$) whose entries are all non-negative ($`G_{ij} \ge 0`$) are exact permutation matrices $`S_d`$ (`{0, +1}`)**!
1. Build an exact orthogonal reflection from a unit vector $`k`$: $`H = I - 2 k k^\top`$. Multiplying two reflections ($`G = H_2 H_1`$) covers *every* swap and 3-cycle in $`S_d`$ while guaranteeing $`G^\top G = I`$ (zero state shrinking!).
2. Penalize any negative entry on non-pad tokens via `F.relu(-G).pow(2).mean()`.

Because $`G`$ is already orthogonal by construction, driving `F.relu(-G) → 0` forces $`G`$ straight into an exact unsigned permutation! In `exp3`, this single upgrade pushed Swap-Box locking from **`0/1` (`False`) in `v1.0` to `35/35` (`100%`)** across `M2–M6`, with `snapped` matching `unsnapped` within `±0.44 pp`.

Try building an exact `swap(a, b)` matrix from a single Householder vector $`k`$ on CPU:

```python
import torch
import torch.nn.functional as F

# Reflection normal for swapping slot 0 and slot 1 inside a 4-slot state [a, b, c, aux]:
k = torch.tensor([1.0, -1.0, 0.0, 0.0])
k = k / k.norm()  # unit vector: [0.7071, -0.7071, 0, 0]

# Householder reflection matrix H = I - 2 * outer(k, k)
H = torch.eye(4) - 2.0 * torch.outer(k, k)

state = torch.tensor([5.0, 2.0, 7.0, 1.0])  # [a=5, b=2, c=7, aux=1]
swapped = H @ state
ortho_err = float((H.T @ H - torch.eye(4)).abs().max().item())
neg_penalty = float(F.relu(-H).pow(2).mean().item())
print("state before:", state.tolist(), "-> after H:", [round(v, 2) for v in swapped.tolist()])
print(f"ortho_err={ortho_err:.1e}, neg_penalty={neg_penalty:.1e} (exact unsigned permutation!)")
```

Expected CPU output:
```text
state before: [5.0, 2.0, 7.0, 1.0] -> after H: [2.0, 5.0, 7.0, 1.0]
ortho_err=1.2e-07, neg_penalty=0.0e+00 (exact unsigned permutation!)
```

---

## 3. What `exp3` Proved: Three Discoveries & One Crucial Negative Result

Across `8` param-matched `~1.50M` models (`5` seeds, `1.50M` tokens, Muon):

1. **Wreath `v1.2` Doubles `L3` & Triples `16-op` Zero-Shot Extrapolation:**
   * Pure DeltaNet AR (`M1`) led short-horizon `L1/L2` (`61.1% / 28.2%`, `Avg = 31.92%`), **but collapsed on `L3` (`6.44%`) and `16-op` (`3.20%`)**.
   * `M6_crt` (`L3 = 13.56%`, peak `20.00%` on `seed=123`; `16-op = 7.80%`, $`p = 0.028`$, `5/5`), `M3b_2stage` (`16-op = 8.00%`, $`p = 0.0012`$, `5/5`), and `M3_2pass` (`16-op = 9.20%`, $`p = 0.0385`$, `4/5`) all delivered `2.5×–2.9×` gains on `16-op` while keeping `BF16` and `FP8_sim` within `±0.9 pp` of `FP32`.
   * *Honest caveat:* `16-op` absolute scores (`7.8–9.2%`) are still much lower than single-domain `wreath-deltanet v1.2` because `exp3` trained across `3` mixed domains for only `1.50M` tokens (`~784` steps) with `attn_window=24` (on `M6`, `snap_clk_ready` logs `False` simply because CRT reports `crt_valley = 0.025` instead of torus `clk_o12_mean`, while snapped accuracy `23.11%` already edges unsnapped `22.67%`).
2. **Honest Negative Result — Naive Wreath Looping (`M2b`) Fails (`-9.34 pp`, $`p = 0.0341`$):**
   * Combining `exp1`'s looped depth naively with Wreath layers (`(Clock, Swap, Attn) × 2`) dropped `Avg(L1–L3)` from `26.74%` (`M2`) down to **`17.41%`** (`5/5` losses!). Why? Applying the **same** swap matrix $`G`$ twice executes $`G^2`$—and for any swap reflection, $`H^2 = I`$, **undoing the swap**! Multi-hop conditionals (`if clk even swap a,b` then `if a even swap b,c`) need **distinct stages (`M3b`)** or **residual 2-pass refinement (`M3`)**, never raw weight-looping of group layers.
3. **The Structural `<think>` Faithfulness Divide (`AR` vs `Diffusion` & `Semi-AR`):**
   * Masking `<think>` on `L2` destroyed **every AR model** (`M1: 28.2% → 0.2%`, `M3b: 23.6% → 0.4%`, `M6: 23.1% → 0.7%`)—proving **`95–100%` causal `<think>` reliance**.
   * Yet **BOTH** 4-Pass Diffusion (`M4: 19.3% → 18.7%`, drop `+0.67 pp`) **AND** Semi-AR Diffusion (`M5: 18.9% → 19.1%`, drop `-0.22 pp`) ignored `<think>` (`M6` vs `M5`: $`p = 0.00070`$, `5/5`!). Why did even Semi-AR (`M5`) bypass `<think>`? Because its decoder still cross-attended directly to the full prompt encoder states `h_enc` on every pass!
   * **Speed vs. Faithfulness Trade-Off:** Diffusion `M4/M5` ran **`28×–40×` faster** on MPS (`1.86–1.89 ms/prompt` at `B = 32` vs `52–77 ms/prompt` for AR Wreath), making diffusion awesome for fast parallel drafting, while **AR is mandatory whenever `<think>` must be causally faithful** (and for Phase 2's online RL/GRPO).

Run this tiny CPU check to see why $`H^2 = I`$ breaks naive Wreath looping (`M2b`) while two distinct stages (`M3b`) compose properly:

```python
import torch


def householder_swap(i: int, j: int, d: int = 4) -> torch.Tensor:
    k = torch.zeros(d)
    k[i], k[j] = 1.0, -1.0
    k = k / k.norm()
    return torch.eye(d) - 2.0 * torch.outer(k, k)


state = torch.tensor([1.0, 2.0, 3.0, 0.0])  # [a=1, b=2, c=3, aux=0]
H_ab = householder_swap(0, 1)               # swap a,b
H_bc = householder_swap(1, 2)               # swap b,c

# Naive looping (M2b): applies the SAME shared swap matrix twice -> H_ab @ H_ab = I!
naive_looped = H_ab @ (H_ab @ state)
# Distinct 2-stage (M3b): applies hop-1 (a<->b) then hop-2 (b<->c)
two_stage = H_bc @ (H_ab @ state)

print("start state:          ", [round(v, 1) for v in state.tolist()])
print("naive loop (H_ab^2):  ", [round(v, 1) for v in naive_looped.tolist()], "<- undone back to start!")
print("distinct 2-stage:     ", [round(v, 1) for v in two_stage.tolist()], "<- genuine 2-hop composition!")
```

Expected CPU output:
```text
start state:           [1.0, 2.0, 3.0, 0.0]
naive loop (H_ab^2):   [1.0, 2.0, 3.0, 0.0] <- undone back to start!
distinct 2-stage:      [2.0, 3.0, 1.0, 0.0] <- genuine 2-hop composition!
```

---

## Check Yourself
1. Why does $`\mathbb{Z}_4 \times \mathbb{Z}_3`$ avoid `v1.0`'s subgroup collapse? *(Each dial has prime-power order `4` or `3` with `90°`/`120°` gaps, and no shared divisor between `4` and `3`.)*
2. Why did `M5_semi_ar_wreath_v12` still show `-0.22 pp` `<think>` drop even though `<think>` committed before `<ans>`? *(Its decoder still cross-attended to the raw encoder prompt `h_enc`, bypassing the `<think>` tokens.)*

Now that we have a causally faithful autoregressive backbone, let's test whether self-play actually beats fixed-data training in [04_genuine_rsi_and_grpo.md](04_genuine_rsi_and_grpo.md)!
