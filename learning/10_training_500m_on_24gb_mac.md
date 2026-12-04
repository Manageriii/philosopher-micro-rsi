# Guide 10: Training Real `500M` Models on a 24 GB MacBook Pro (`exp9`)

If you ask most people how to train a **`500,000,000`-parameter** language model from scratch, they will tell you to rent an 80 GB cloud GPU. Look at the naive math: storing `500M` weights (`2 GB` in FP32? No—`4` bytes each = `2.0 GB`!), `500M` gradients (`2.0 GB`), and AdamW's two FP32 optimizer states `m` and `v` (`4.0 GB`) burns **`~7.50 GiB` of static RAM before a single training sequence even enters the network**—and activations easily push total VRAM past `15–20 GB`!

Yet in Experiment 9 ([../exp9_scale_500m_v3.py](../exp9_scale_500m_v3.py), architecture & optimizer in [../philosopher_v2/scale_500m.py](../philosopher_v2/scale_500m.py)), we trained **two real `500M` models** right on a single 24 GB Apple M4 Pro laptop:
1. **`v3_500m_moe_wreath`** (`500.80M` total / `82.42M` active Sparse MoE + Wreath v1.2) in just **`5.24 GB` of MPS GPU VRAM**—*less memory than `exp6`'s `50M` model (`6.92 GB`)!*
2. **`v3_500m_dense`** (`503.18M` dense active, upcycled live from a `65.32M` parent via Net2Net!) in **`7.14 GB` of MPS GPU VRAM**—shattering every long-horizon record in this repo (**`55.0%` `py_16op`**, **`53.0%` `story_16op`**, **`12%/16%` `32-op`**, and an all-time record **`3.0%` `py_64op` / `2.0%` `story_64op`** = `2.5×` `50M`'s `1.0%` avg!).

Let's build all three core tricks—**BF16 Stochastic Rounding**, **Net2Net `2×` Upcycling**, and **Sparse MoE Top-2 Routing**—on your CPU right now, and then examine the brutally honest findings on open-domain `curated_verifiable_strict` and `500M` post-training!

![Experiment 9 500M Flagship Scaling on a 24 GB Mac](../figures/fig12_exp9_scale_500m_v3.svg)

---

## 1. Pure `BF16`, Single-Buffer `BF16-Muon`, and Bitwise Stochastic Rounding

How did `503M` parameters fit in `~2.9 GB` of static state (and `5.24–7.14 GB` peak VRAM with per-block gradient checkpointing cutting activations `5.6×–9.6×`)?

1. **Store Hidden/Expert Weights Directly in `bfloat16` (`2` bytes/param instead of `4`):** `98.1%–99.4%` of all weights live in `BF16`, leaving only sensitive `FP32` islands (embeddings, norms, routers, Wreath gears = `5.9M–9.7M` params).
2. **Use `BF16MuonAdamW` (`1` Momentum Buffer Instead of AdamW's `2`):** Muon needs only **one** momentum tensor per matrix (`2` bytes in `BF16`) instead of AdamW's FP32 `(m, v)` pair (`8` bytes)—cutting static memory **`2.58×–2.63×`**!
3. **Bitwise IEEE-754 Stochastic Rounding (`bf16_stochastic_round`):** `bfloat16` has only `7` mantissa bits (step size `~0.0078` near `1.0`). If a gradient step adds `+0.0005` to a weight equal to `1.0`, normal round-to-nearest rounds `1.0005` right back to **`1.0`—training completely freezes!** Adding a random 16-bit integer before masking off the lower 16 bits (`(bits + rand_u16) & (~0xFFFF)`) rounds up with exact probability `0.0005 / 0.0078`, keeping the expected update **100% unbiased**!

Watch naive `BF16` freeze at `1.0000` while stochastic `BF16` lands cleanly on `1.5000` on CPU:

```python
import torch

torch.manual_seed(0)

# 1. Static memory math for 503.18M parameters (bytes -> GiB)
n_params = 503_176_450
fp32_adamw_gib = (n_params * (4 + 4 + 8)) / (1024 ** 3)  # FP32 w + grad + AdamW (m, v)
bf16_muon_gib  = (n_params * (2 + 2 + 2)) / (1024 ** 3)  # BF16 w + grad + 1 Muon momentum buf
print(f"503M static RAM: FP32 AdamW = {fp32_adamw_gib:.2f} GiB vs BF16-Muon = {bf16_muon_gib:.2f} GiB ({fp32_adamw_gib / bf16_muon_gib:.2f}x less!)")


# 2. Exact bitwise IEEE-754 stochastic rounding from philosopher_v2/scale_500m.py
def bf16_stochastic_round(x_f32: torch.Tensor) -> torch.Tensor:
    bits = x_f32.view(torch.int32)
    rand_u16 = torch.randint(0, 65536, x_f32.shape, dtype=torch.int32)
    return ((bits + rand_u16) & (~0xFFFF)).view(torch.float32).to(torch.bfloat16)


# Apply 1,000 tiny gradient updates of +0.0005 to a BF16 weight starting at 1.0
w_naive = torch.ones(256, dtype=torch.bfloat16)
w_stoch = torch.ones(256, dtype=torch.bfloat16)
for _ in range(1000):
    w_naive = (w_naive.float() + 0.0005).to(torch.bfloat16)     # Rounds back to 1.0 every step!
    w_stoch = bf16_stochastic_round(w_stoch.float() + 0.0005)   # Unbiased in expectation!

print(f"True target = 1.5000 | Naive BF16 mean = {w_naive.float().mean().item():.4f} (STUCK!) | Stochastic BF16 mean = {w_stoch.float().mean().item():.4f}")
```

Expected CPU output:
```text
503M static RAM: FP32 AdamW = 7.50 GiB vs BF16-Muon = 2.81 GiB (2.67x less!)
True target = 1.5000 | Naive BF16 mean = 1.0000 (STUCK!) | Stochastic BF16 mean = 1.4992
```

---

## 2. Live Net2Net Upcycling: Growing `65.32M → 503.18M` Without Losing a Single Skill!

Training a `503M` dense model from random noise runs at `184.3 tok/s` on a laptop—slow for the first few million tokens. Training a **`65.32M`** half-width (`d = 640`), half-depth (`12L`) parent runs **`10×` faster (`1,852 tok/s`)**!

**Net2Net Upcycling** (`net2net_upcycle_dense_v3` in [../philosopher_v2/scale_500m.py](../philosopher_v2/scale_500m.py)) lets us train the fast `65.32M` parent for `3.00M` tokens (`27 min`), then **mathematically expand it `2×` wider (`d = 640 → 1280`) and `2×` deeper (`12L → 24L`)** so Step `0` of the `503.18M` child outputs the **exact same predictions** as the trained parent (`step-1 loss = 0.024` instead of random noise `~8.3`!):
* Duplicate embeddings side-by-side: $`E_{\text{child}} = [E, E]`$ (`[V, 2D]`).
* Tile each linear matrix $`W`$ into `2 × 2` blocks scaled by `0.5`: $`W_{\text{child}} = 0.5 \begin{pmatrix} W & W \\ W & W \end{pmatrix}`$, so $`W_{\text{child}} [x, x]^T = [Wx, Wx]^T`$!
* Scale upper layers `12..23` residual output projections by `upper_layer_eps = 1e-4` (near-identity residual blocks that wake up with instant non-zero gradients on Step 1!) and scale final `out_norm` by `0.5` so the tied output head preserves logits cleanly.

Prove the `2×` Net2WiderNet preservation identity on CPU in 25 lines:

```python
import torch
import torch.nn as nn

torch.manual_seed(42)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


# Parent model (width d=8) -> Exact 2x Net2WiderNet child (width 2d=16)
V, D = 12, 8
emb_p = torch.randn(V, D)
W_p = torch.randn(D, D)
norm_w_p = torch.ones(D)

# Widen exactly like net2net_upcycle_dense_v3(): [E, E], 0.5*[[W,W],[W,W]], and 0.5*[w,w] on out_norm
emb_c = torch.cat([emb_p, emb_p], dim=1)                                    # [V, 2D]
W_half = W_p * 0.5
W_c = torch.cat([torch.cat([W_half, W_half], dim=0),
                 torch.cat([W_half, W_half], dim=0)], dim=1)                # [2D, 2D]
norm_w_c = torch.cat([norm_w_p, norm_w_p], dim=0) * 0.5                     # [2D]

tok_ids = torch.tensor([1, 4, 7, 11])
# Parent forward (tied head = @ emb.T)
h_p = rms_norm(emb_p[tok_ids] @ W_p.T, norm_w_p)
logits_p = h_p @ emb_p.T
# Child forward (4x more matrix params, EXACT same predictions on Step 0!)
h_c = rms_norm(emb_c[tok_ids] @ W_c.T, norm_w_c)
logits_c = h_c @ emb_c.T

print(f"Parent W={tuple(W_p.shape)} -> Child W={tuple(W_c.shape)} (4x params)")
print(f"Max step-0 logit diff = {(logits_p - logits_c).abs().max().item():.2e} (exact function preservation!)")
```

Expected CPU output:
```text
Parent W=(8, 8) -> Child W=(16, 16) (4x params)
Max step-0 logit diff = 7.15e-07 (exact function preservation!)
```

That exact `65M → 503M` Net2Net boost propelled **`v3_500m_dense`** (`1.00M` post-upcycle tokens, `7.14 GB` VRAM) to **`72.22%` `avg(L1..L3)`** (`+21.48 pp` over `moe500m`), an all-time repository record on long-horizon extrapolation (**`py_16op = 55.0%`** [`3.06×` `exp6` `50M`!], **`story_16op = 53.0%`**, **`py_32op = 12.0%`**, **`story_32op = 16.0%`**, record **`py_64op = 3.0%` / `story_64op = 2.0%`** [`2.5×` `50M`'s `1.0%` avg]), **`-75.00 pp`** causal `<think>`, and **`0.00 pp`** FP8 E4M3 weight quantization loss (`n = 60`)!

---

## 3. Sparse `500M` MoE+Wreath & the Cached-Decode Congestion Discovery

Our second flagship—**`v3_500m_moe_wreath`** (`500.80M` total / **`82.42M` active**, `16` experts `top-2` across `16` layers = `256` experts + Wreath v1.2 CRT Clock & 2-Stage Unsigned Swap-Box)—trained **`2.8×` faster (`515.9 tok/s`)** and used even less VRAM (**`5.24 GB`**!) because each token activates only `2/16` (`12.5%`) of the expert FFN weights! It achieved **zero expert collapse (`0/256` dead experts, `load_cv = 0.1972`, `entropy = 0.9918`)** AND **100% Wreath lock** (`crt_valley = 0.0202`, `swap_neg = 0.0`).

**Bonus QA Discovery — Fixed-Capacity Batch Congestion During 1-Token Decode:**
During full-sequence training, `256` tokens spread smoothly across `16` experts (`drop_rate = 0.0`). During **cached 1-token autoregressive decoding**, however, *every* prompt in a batch emits the exact same structural token (`<think>`) at the exact same step—causing a traffic jam at the same expert!
* At **`bs <= 8`** (exact zero-drop top-`k` path in `scale_500m.py`), `v3_500m_moe_wreath` scored **`L1 = 73.33%`** (only `5.56 pp` behind `503M` dense's `78.89%`!).
* At **`bs = 32`** (`cap = 16`), it scored `66.67%`.
* At **`bs = 16`** (`cap = 4`), synchronized `<think>` tokens overflowed `cap = 4` and dropped to `45.56%`!

See how fixed-capacity dropping happens in 12 lines of Python on CPU:

```python
import torch

torch.manual_seed(7)

# Simulate Sparse MoE (E=16, top-2) active param ratio + fixed-capacity cached-decode congestion
n_experts, top_k = 16, 2
active_expert_frac = top_k / n_experts
print(f"Sparse MoE (E={n_experts}, top-{top_k}): only {active_expert_frac * 100:.1f}% of expert weights run per token!")

# Suppose at a synchronized <think> token, 10 prompts in a batch pick Expert 3
n_routed_to_e3 = 10
for label, cap in [("bs<=8 zero-drop exact top-k", 10), ("bs=32 (cap=16)", 16), ("bs=16 (cap=4 congested!)", 4)]:
    dropped = max(0, n_routed_to_e3 - cap)
    print(f"  {label:28s}: routed={n_routed_to_e3:2d}, cap={cap:2d} -> dropped={dropped:2d} tokens")
```

Expected CPU output:
```text
Sparse MoE (E=16, top-2): only 12.5% of expert weights run per token!
  bs<=8 zero-drop exact top-k : routed=10, cap=10 -> dropped= 0 tokens
  bs=32 (cap=16)              : routed=10, cap=16 -> dropped= 0 tokens
  bs=16 (cap=4 congested!)    : routed=10, cap= 4 -> dropped= 6 tokens
```

---

## 4. Brutally Honest Verdicts: Unsolved #4 (`curated_verifiable`) & `500M` Post-Training

| Frontier (`exp9`) | What Worked | Honest Root Cause / Caveat |
| :--- | :--- | :--- |
| **`curated_verifiable_strict` (Unsolved #4)** | `V = 4096` `superbpe_op_atomic_v3` cut `>512`-token prompts from **`66/120 → 0/120`** (`1.393×` compression, `100%` roundtrip) and lifted JSON validity to **`90.83%`** (`moe500m`) / **`81.67%`** (`clean_v3`) & schema match to **`35.0%`**. | `part_diag` proved **`74/120` (`61.7%`)** of `ver_test` are destroyed by upstream `531`-char truncation (oracle ceiling = `38.33%`), `0/46` solvable items share a template with `ver_train`, and with `< 1.2M` English tokens (`~0.002 tok/p`, **`10,000×` below Chinchilla**), from-scratch `500M` still hits **`0.00%` strict**—requiring open-domain English pretraining! |
| **`500M` Post-Training & Full Attention (`attn_window = None`)** | Removing `12M`'s `attn_window = 24` more than **doubled native `induce:` contradiction abstention (`9.0% → 20.0%`)**, cutting overall hallucination `100% → 70%` (`story: 50%`) in `120` steps; adding `exp10`'s prompt-only `O3` overlay hit **`98.33%` abstain (`1.67%` hallucination)** with **`0.00 pp` added `TrueAssert` false abstentions** and exact **`0.0` frozen-`U2` drift**! | Because the `120`-step `part_posttrain` batch omitted explicit non-assert `L1..L3` replay, `503M` dense lost **`-17.77 pp`** on `avg(L1..L3)` (`72.22% → 54.45%`). Keeping explicit `L1..L3` replay during `500M` post-training is mandatory; `v3_500m_dense_latest.pt` stays the peak reasoning checkpoint while `philosopher_v3_500m_flagship.pt` is the abstention/calibrated checkpoint. |
| **Short-Horizon `tok/param` Trade-Off (`n = 1` seed)** | `503M` Dense tripled `exp6` `50M` on `py_16op` (`55%` vs `18%`) and led `32/64-op` (`14%` avg / `2.5%` avg = `2.5×` `50M`'s `1.0%`). | At `0.002–0.012 tok/param` (`n = 1` seed `[42]`), `503M` Dense (`72.22%`) and `500M` MoE (`50.74%` at `bs=32`) still trailed `exp6` `50M` (`78.52%`, `0.090 tok/p`) on short-horizon `L1..L3` and `OOD-2/3/4op`. |

---

## Check Yourself

1. Why did naive `BF16` training stall at `1.0000` in Snippet 1, and how did 3 lines of bitwise integer math fix it? *(Near `1.0`, `BF16`'s step size is `~0.0078`, so `+0.0005` always rounds back to `1.0`; adding random lower-16-bit noise before masking rounds up probabilistically so the average update matches `+0.0005` exactly.)*
2. Why does Net2WiderNet scale the tiled weight blocks by `0.5` (`0.5 * [[W, W], [W, W]]`)? *(Because each input vector is duplicated as `[x, x]`, summing both halves would double the output without the `0.5` factor!)*
3. Why did `v3_500m_moe_wreath` jump from `45.56%` (`bs=16`) to `73.33%` (`bs<=8`) on the exact same checkpoint? *(At `bs=16`, synchronized `<think>` tokens overflowed the fixed `cap=4` expert buffer and got dropped, whereas `bs<=8` uses the exact zero-drop top-`k` path.)*

Congratulations—you have completed **all 10 study guides** spanning `Philosopher v1.0 → v3.0` (`exp0`–`exp10`)! Return to [00_start_here.md](00_start_here.md) or dive into the complete multi-seed tables, paired $`t/p`$ statistics, and final executive synthesis in [../LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md).
