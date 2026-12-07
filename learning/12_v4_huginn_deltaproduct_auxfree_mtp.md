# Guide 12: Philosopher `v4.0` Architecture — Prelude-Firewalled Huginn Depth, DeltaProduct, Aux-Free MoE, Dynamic YaRN & Lossless MTP (`exp12`)

In Guide 10 we built our first `500.80M` Sparse MoE+Wreath model (`v3_500m_moe_wreath`) on a 24 GB laptop (`50.74%` raw / `55.92%` zero-drop average across `L1–L3`). In **Philosopher `v4.0`** ([../philosopher_v2/v4_model.py](../philosopher_v2/v4_model.py), [../exp12_v4_architecture_and_pretrain.py](../exp12_v4_architecture_and_pretrain.py)), we asked:

> **Can we redesign the `500M` MoE+Wreath engine (`501.67M` params) so it thinks deeper at test time (`R1 → R2 → R3`), mixes states with rank-2 Householder mirrors, balances `24` experts without an auxiliary loss, handles long contexts with zero short-context damage, AND decodes losslessly faster on Apple Silicon—all under `6.5 GiB` MPS driver VRAM?**

The answer was **`63.70%` avg `L1–L3`** (**`+12.96 pp`** over `v3` MoE raw / **`+7.78 pp`** over `v3` zero-drop: `L1 = 82.22%`, `L2 = 70.00%`, `L3 = 38.89%`) in **`6.26 GiB` MPS driver VRAM** (`972.17 MB` BF16 checkpoint, exact `0.0000 pp` `bs = 1/16/32` and reload parity)—alongside three brutally honest caveats you will see below!

![Experiment 12 Philosopher v4.0 501.67M Architecture and MTP](../figures/fig14_exp12_v4_500m_architecture_and_mtp.svg)

---

## 1. The Prelude Firewall (Huginn Depth `R1 → R2 → R3`) & DeltaProduct (`n_h = 2`)

Remember Guide 03's painful discovery (`exp3` `M2b`, **`-9.34 pp`**)? If you put a Wreath swap gear inside a weight-sharing loop, running it twice applies the swap matrix $`P`$ twice: $`P^2 = I`$, which **cancels the swap**!

**Philosopher `v4.0` fixes this with a 3-zone Huginn layout (`12` unique blocks → `16` effective layers at `R = 2`):**

| Zone (Blocks) | Looped? | What Lives Inside | Why It Works |
| :---: | :---: | :--- | :--- |
| **Prelude (`L0–L5`)** | **NEVER (`1×`)** | All three `FP32` Wreath v1.2 gears (`L1` CRT Clock $`\mathbb{Z}_4 \times \mathbb{Z}_3`$, `L2/L5` Swap-Boxes $`S_4`$) + `DeltaProduct` + `Attn` | **Prelude Firewall!** Protects algebraic gears from $`P^2 = I`$ double-application (`A3` beats `A3_bad_loop_wreath` by **`+1.23 pp`** in `exp12` `12A`). |
| **Recurrent Core (`L6–L9`)** | **YES (`R = 2`, scalable `1..3`)** | `4` semantic blocks (`3` DeltaProduct + `1` Full Causal Attn) with Huginn input injection | Gives `16` effective layers from `12` unique blocks; at test time, stepping **`R1 → R2`** lifted **both `L2` (`63.33 → 70.00%`) and `L3` (`40.00 → 46.67%`) by `+6.67 pp`**! |
| **Coda (`L10–L11`)** | **NEVER (`1×`)** | Final `DeltaProduct` + `Attn` + zero-gated **Cross-Layer `AttnRes`** over `[h_L3, h_prelude, *h_core_passes]` | Reads earlier premise taps cleanly for any test-time depth $`R \in \{1, 2, 3\}`$. |

Inside every sequence-mixing block, `v4.0` also upgrades rank-1 DeltaNet ($`\beta \le 1`$) to **DeltaProduct (`n_h = 2`, $`\beta \in (0, 1.98]`$)**—chaining **two** Householder reflections per token using the exact **Schur-complement WY** triangular factor $`H = I - K T K^\top`$ in `FP32` for BF16 stability. Allowing $`\beta > 1`$ unlocks **negative eigenvalues** (true reflections/swaps, not just soft projections)—driving `12A`'s `A2` arm to **`+2.72 pp` over `A0` (`p = 0.0083`, `3/3` seeds)**!

Test both the Prelude Firewall ($`P^2 = I`$) and the exact DeltaProduct WY identity on your CPU:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)

# 1. Why Prelude MUST NOT loop: swapping registers (a, b) twice undoes the swap (P^2 = I)!
P_swap = torch.tensor([[0.0, 1.0], [1.0, 0.0]])  # exact S_2 permutation matrix
state = torch.tensor([10.0, 25.0])
prelude_once = P_swap @ state                    # Prelude Firewall (1 pass): [25, 10]
bad_loop_twice = P_swap @ (P_swap @ state)       # Naive Loop (R=2): [10, 25] -> swap ERASED!
print("Prelude 1-pass swap:   ", prelude_once.tolist())
print("Bad looped Wreath (P^2):", bad_loop_twice.tolist(), "(swap erased!)")

# 2. DeltaProduct (n_h=2, beta <= 1.98) Schur-complement WY form: H = I - K @ T @ K^T
d = 4
k1 = F.normalize(torch.randn(d), dim=-1)
k2 = F.normalize(torch.randn(d), dim=-1)
b1, b2 = torch.tensor(1.85), torch.tensor(1.60)  # beta > 1 unlocks negative mirror eigenvalues!

I = torch.eye(d)
H_seq = (I - b2 * torch.outer(k2, k2)) @ (I - b1 * torch.outer(k1, k1))
# Exact WY triangular factor T = [[b1, 0], [-b1*b2*(k2.k1), b2]]
K = torch.stack([k1, k2], dim=1)                 # [d, 2]
T = torch.tensor([[b1, 0.0], [-b1 * b2 * torch.dot(k2, k1), b2]])
H_wy = I - K @ T @ K.T

eigs = torch.linalg.eigvals(H_wy).real
print(f"DeltaProduct WY vs sequential max diff: {(H_seq - H_wy).abs().max().item():.2e}")
print(f"Min real eigenvalue (beta=1.85,1.60):   {eigs.min().item():.4f} (< 0 -> true reflection!)")
```

Expected CPU output:
```text
Prelude 1-pass swap:    [25.0, 10.0]
Bad looped Wreath (P^2): [10.0, 25.0] (swap erased!)
DeltaProduct WY vs sequential max diff: 5.96e-08
Min real eigenvalue (beta=1.85,1.60):   -0.5890 (< 0 -> true reflection!)
```

---

## 2. Aux-Loss-Free MoE (`E = 24`) & Per-Row Dynamic YaRN (`s = 1.0` Guard)

Two subtle training bugs silently hurt classic MoE and long-context transformers:

1. **Aux-Loss Gradient Pollution in MoE:** Classic MoE adds a load-balancing penalty directly to the cross-entropy loss. That penalty pushes router gradients *away* from the best expert just to equalize counts! Following DeepSeek-V3, `v4.0` sets `moe_aux_lb_weight = 0.0` and keeps a tiny detached per-expert bias $`b_e`$ (`FP32`, zero weight decay) nudged after each step by $`b_e \leftarrow b_e + \gamma \operatorname{sign}(\frac{1}{E} - \text{load}_e)`$ (`γ = 0.001`). Routing stays balanced (`0/96` dead experts across `3/3` seeds in `12A` `A1`) with **zero gradient interference**—paired with static `8`-token zero-drop eval dispatch (`bs = 1/16/32` exact **`75.00% == 75.00% == 75.00%`**, `0.0000 pp` diff).
2. **Static YaRN's Short-Context Trap (`-18.75 pp`):** Applying YaRN's attention-temperature multiplier (`m_scale > 1.0`) unconditionally even on short sequences ($`T \le L_{\text{train}}`$) over-sharpens attention logits and breaks short prompts! **Dynamic YaRN** checks each sequence length: whenever $`T \le L_{\text{train}} = 512`$, it enforces **exact `s = 1.0, m_scale = 1.0`** (`0.0000` distortion), engaging NTK-by-parts over exact **`d_head // 2 = 16`** rotary frequency pairs *only* when $`T > 512`$.

Run both mechanisms on CPU in 30 lines:

```python
import math, torch

torch.manual_seed(42)

# 1. DeepSeek-V3 Aux-Loss-Free MoE: balance expert load via detached bias (0 aux-loss grad!)
E, N = 8, 256
logits = torch.randn(N, E)
logits[:, 0] += 2.5  # biased router initially overloads expert 0!
bias = torch.zeros(E)
gamma = 0.15


def route_load(base_logits, b):
    idx = torch.topk(base_logits + b, k=2, dim=-1).indices
    counts = torch.bincount(idx.reshape(-1), minlength=E).float()
    return counts / counts.sum()


load_before = route_load(logits, bias)
for _ in range(30):
    load = route_load(logits, bias)
    bias = bias + gamma * torch.sign((1.0 / E) - load)  # detached sign update -> 0 task-grad noise!
load_after = route_load(logits, bias)
print(f"Aux-Free MoE load CV: before={load_before.std().item()/load_before.mean().item():.3f} -> after={load_after.std().item()/load_after.mean().item():.3f} (0 aux loss!)")

# 2. Dynamic YaRN: exact m_scale=1.0 when T <= L_train, NTK-by-parts over d_head//2 when T > L_train
def dynamic_yarn_scales(seq_len: int, train_len: int = 512, d_head: int = 32):
    if seq_len <= train_len:
        return 1.0, 1.0, d_head // 2  # EXACT identity -> 0.0000 short-context drop!
    s = seq_len / float(train_len)
    m_scale = 0.1 * math.log(s) + 1.0
    return s, round(m_scale, 4), d_head // 2


print("Dynamic YaRN (T=256 <= 512):", dynamic_yarn_scales(256))
print("Dynamic YaRN (T=1024 > 512):", dynamic_yarn_scales(1024))
```

Expected CPU output:
```text
Aux-Free MoE load CV: before=1.116 -> after=0.165 (0 aux loss!)
Dynamic YaRN (T=256 <= 512): (1.0, 1.0, 16)
Dynamic YaRN (T=1024 > 512): (2.0, 1.0693, 16)
```

---

## 3. ReplaySSM Lossless MTP (`D = 2`) & Honest Standalone vs. PromptLookup Speedup

Speculative decoding predicts `D = 2` future tokens cheaply (via lightweight MTP heads sharing the tied `FP32` LM head, or via zero-cost **PromptLookup** suffix matching) and verifies all `D + 1 = 3` tokens in one parallel forward pass.

**The hidden trap for recurrent models (DeltaProduct + Wreath):** Unlike pure KV-cache transformers—where you just slice `kv[:, :, :t]` to discard rejected draft tokens—a recurrent state matrix $`S_t`$ mixes rejected tokens straight into memory! If you do not **snapshot `S_snap` before verifying and rewind cleanly to `t + n_accept`**, rejected drafts leak permanently into future tokens (`rollback_leakage > 0`).

In `v4.0`, the entire recurrent state (`S_dp`, conv buffers, Wreath registers) is only **`755 KB` (`772,736 B`)**, so cloning it before each verify pass is nearly free and guarantees **`100.0%` exact token parity** and **`0.0` rollback leakage**!

Verify exact snapshot-and-rollback parity on CPU right now:

```python
import torch

torch.manual_seed(7)

# Tiny stateful recurrent decoder (mirrors ReplaySSM exact rollback for MTP D=2 + PromptLookup)
V, D = 12, 8
emb = torch.randn(V, D) * 0.4
head = torch.randn(D, V) * 0.6


def step_once(state, tok_id):
    new_state = 0.8 * state + emb[tok_id]
    next_tok = int((new_state @ head).argmax().item())
    return new_state, next_tok


# Standard greedy baseline (generate 6 tokens from seed token 1)
s_ref, ref_toks, cur = torch.zeros(D), [], 1
for _ in range(6):
    s_ref, cur = step_once(s_ref, cur)
    ref_toks.append(cur)

# Speculative verify with exact state snapshot + rollback (intentionally draft a wrong token #2!)
s_spec, spec_toks, cur = torch.zeros(D), [], 1
# Step A: snapshot BEFORE verifying 3 tokens [cur, d1, d2] where d1 is right and d2 is intentionally wrong!
snap = s_spec.clone()
s_tmp, t1 = step_once(s_spec, cur)
d1 = t1
d2 = (ref_toks[1] + 1) % V  # intentional draft mismatch -> forces rollback!

# Verify drafts sequentially and accept prefix until first mismatch
verify_inputs = [cur, d1, d2]
accepted = []
s_run = snap.clone()
for idx, inp in enumerate(verify_inputs):
    s_run, pred = step_once(s_run, inp)
    accepted.append(pred)
    if idx < 2 and pred != verify_inputs[idx + 1]:
        break  # mismatch on draft -> stop accepting!

# Replay ONLY accepted inputs from exact snapshot -> zero leaked draft state!
s_clean = snap.clone()
for inp in verify_inputs[:len(accepted)]:
    s_clean, _ = step_once(s_clean, inp)
spec_toks.extend(accepted)
cur = accepted[-1]

# Finish remaining tokens normally
while len(spec_toks) < 6:
    s_clean, cur = step_once(s_clean, cur)
    spec_toks.append(cur)

print("Greedy tokens == Spec tokens:", ref_toks == spec_toks, "| seq:", spec_toks)
print(f"Post-rollback recurrent state max diff: {(s_clean - s_ref).abs().max().item():.2e} (0.0 leakage!)")
```

Expected CPU output:
```text
Greedy tokens == Spec tokens: True | seq: [2, 3, 8, 9, 10, 3]
Post-rollback recurrent state max diff: 0.00e+00 (0.0 leakage!)
```

---

## 4. Brutally Honest `exp12` Takeaways (What Worked & What Didn't)

| Finding (`exp12`) | Verified Number | Honest Lesson |
| :--- | :---: | :--- |
| **`v4_500m_moe_wreath` vs `v3` MoE** | **`63.70%`** (`+12.96 pp` raw / `+7.78 pp` ZD) | Prelude Firewall + DeltaProduct + Aux-Free MoE + Huginn `R1→R2` (`+6.67 pp` on L2 & L3) + `-68.8/-70.8 pp` causal `<think>` all delivered cleanly in `6.26 GiB` VRAM. |
| **Standalone MTP vs. Hybrid (`500M` MPS)** | **`0.6966×`** vs. **`1.3486×`** (`100%` parity) | High acceptance (`99.62%`) does NOT guarantee wall-clock speedup on `B = 1` MoE MPS! Combining MTP with zero-cost **PromptLookup** delivered the real `1.3486×` speedup. |
| **Tracker-Disabled L2 Ablation & Cold Experts** | `72.92%` vs `70.83%` (`-2.09 pp`); `10/288` cold | Even with locked Wreath gears (`crt = 0.0161`, `swap_neg = 0.0`), the `8M`-token `500M` model leaned on `<think>` + DeltaProduct on short L2, and `10/288` experts stayed cold on a 16-sample probe (`CV = 1.34`). |
| **Zero-Shot Unseen QA / Tools / Research** | `0.0%` exact right after pretrain | `8M` tokens (`0.016 tok/param`) is nowhere near enough for zero-shot unseen prefixes—which is why `exp13`–`exp16` come next! |

Ready to see how Philosopher `v4.0` edits weights in the null space, evolves its own architecture with zero shock, calls AST-safe tools + live arXiv/OpenAlex, abstains with `0.0%` contradiction hallucination, and uses Rust's borrow checker as an RSI gate? Continue to [13_v4_rsi_alphaedit_evo_tools_rust.md](13_v4_rsi_alphaedit_evo_tools_rust.md).
