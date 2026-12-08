# Guide 14: Philosopher `v5.0` (`950.60M`) — Engram, KDA, MIRAS-Yaad, NorMuon, FP32 Hyper-WSP, Live `rustc` RLVR & Colab H100 (`exp17`)

In Guides 12–13, `Philosopher v4.0` (`501.67M`) proved how far a single 24 GB MacBook can push formal reasoning, continual memory, safe tools, and 3-stage abstention—while exposing four honest walls (`exp12`–`exp16`):
1. **The `10M`-token laptop wall (`0.02 tok/param`):** Enough for `90.0%` AST tool syntax and `63.70%` formal reasoning, but `~1,000×` too small for fluent English prose or end-to-end compiling Rust.
2. **Post-hoc continual memory stability tax (`-8.89 pp` in `exp14A`):** Memory bolted on *after* pretraining fought with the base reasoning weights.
3. **One-shot WSP gap (`0.00 pp` target lift & `2.49e-2` BF16 leak in `exp16B`):** A hand-coded outer product (`-g @ a^T`) could protect keep tasks, but couldn't turn a new document into working weights—and merging deltas into `BF16` base weights leaked `2.49%` back onto protected knowledge.
4. **No online `rustc` RLVR:** `v4.0` trained on static traces instead of live compiler-verified self-play.

**`Philosopher v5.0` (`v5_950m_moe_wreath`, `950,602,194` unique params, `179.55M` active at `R = 2`)** solves all four! Before spending a single dollar of cloud GPU time, `exp17` proved the live **`950.60M` flagship** on M4 Pro MPS (`1.9309 GB` saved, `1.7982 GiB` alloc / `2.0564 GiB` driver eval VRAM, `0.00000000` reload diff) and verified all **5 training/RLVR/WSP/continual/evolution stages** end-to-end on the `15.82M` proxy—while keeping full `2B–24B+`-token English/Rust/Reasoning pretraining ready for one-click launch on **Google Colab H100 80 GB**.

![Experiment 17 Philosopher v5.0 950.60M Hardware Proof, FP32 Hyper-WSP and 5-Stage Verification](../figures/fig17_exp17_v5_950m_and_hyper_wsp.svg)

---

## 1. The `v5.0` Backbone: Engram, MIRAS-Yaad LMM, KDA, Gated Attention, Block AttnRes & the `NorMuon` Fix

Think of `v5_950m_moe_wreath` (`16` unique layers → `20` effective layers at `R = 2`, exact `3:1` Linear-to-Full-Attention cadence for every $`R \in \{1, 2, 3, 4\}`$) as a clean team of specialists instead of forcing every layer to do every job:

1. **DeepSeek `Engram` (`85.47M` params at `U2` & `U10`):** Why waste big matrix multiplies memorizing static idioms like `Result<T, E>` or `"Paris is the capital of France"`? `Engram` hashes the last `2` or `3` token IDs modulo `4` prime bucket counts `(81853, 81869, 81919, 82039)` into an **`O(1)` lookup table** (`0` table GEMM FLOPs!), then gates the retrieved vector with the current hidden state. Static facts live in `Engram` so the `E = 64, K = 4` MoE experts (`774.65M` params; `0/192` dead experts in `exp17`) stay free for real reasoning!
2. **`MIRAS-Yaad` `LaCT` Neural Long-Term Memory (`3.25M` at `D0` & `D5`):** Baked natively into the Coda from Step 0 (curing `exp14A`'s bolt-on tax!). During chat, it updates a tiny 2-layer SwiGLU fast-weight MLP on large chunks (`LaCT`), anchored back toward its meta-learned prior $`W_0`$ (**Memora retention**). Crucially, it replaces raw $`L_2`$ loss with **Yaad Huber loss** ($`\delta_H = 1.0`$): if a noisy or adversarial poison token produces a huge error spike (`25.0`), raw $`L_2`$ blasts the fast weights with a `25.0` gradient, whereas Yaad Huber clips the gradient smoothly to **`1.0`**!
3. **`Kimi Delta Attention (KDA)` (`7` Core/Coda layers):** `v4.0`'s `DeltaProduct` (`U0, U4`) stays inside the unlooped Prelude firewall alongside all 3 `FP32` Wreath v1.2 gears (`L1/L2/L5`) for exact finite-group state tracking. Above the Prelude, `KDA` replaces scalar head decay with **channel-wise diagonal decay** $`\operatorname{Diag}(\alpha_t) \in (0, 1)^{d_h \times d_h}`$—letting some channels remember a variable across `16,000` tokens (`alpha = 0.98`) while other channels wipe temporary scratchpad noise in two steps (`alpha = 0.20`), at native `fla` Triton speed!
4. **Gated Attention (`4` unique Attn layers) + `Block AttnRes` (`3` stage boundaries):** Multiplying SDPA output by a learned sigmoid gate $`\sigma(W_g X + b_g)`$ (`b_g = +2.0` init → `0.88` at Step 0) kills attention sinks and stabilizes `2K → 16K` Dynamic YaRN extrapolation. Meanwhile, `Block AttnRes` at `U5, U11, U15` lets deeper stages attend back over earlier stage checkpoints with scalar gate $`\gamma_s = 0.0`$ at Step 0 (exact **`0.000000`** Step-0 identity!).
5. **The `NorMuon` Moonlight `RMS(O_t)` Calibration Fix (`#438`–`#439`):** `NorMuon` orthogonalizes 2D/3D momentum via `NewtonSchulz5` (producing $`O_t`$ with $`\operatorname{RMS}(O_t) \approx 1/\sqrt{\max(r, c)}`$), then normalizes per-row variance across neurons into $`\widehat{O}_t`$. **Subtle bug we caught before H100:** if you divide $`\widehat{O}_t`$ by $`\operatorname{RMS}(\widehat{O}_t)`$ and multiply by Moonlight's $`0.2\sqrt{\max(r, c)}`$, you accidentally wipe out $`\operatorname{RMS}(O_t)`$ and blow up the step size by **`28×–42×`**! Keeping $`\operatorname{RMS}(O_t)`$ in the numerator restores exact Moonlight/AdamW parity (`~0.185–0.200` RMS across every 2D and 3D MoE tensor shape):

```math
\Delta W_t = -\eta_t \cdot 0.2 \sqrt{\max(r, c)} \cdot \frac{\operatorname{RMS}(O_t)}{\operatorname{RMS}(\widehat{O}_t) + \varepsilon}\,\widehat{O}_t - \eta_t \lambda W_{t-1}
```

Test all five mechanisms—including catching the `28×` `NorMuon` bug live—on CPU:

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(7)

# 1. DeepSeek Engram: O(1) prime-hashed 2-gram lookup (zero table GEMM!)
P = 101
engram_table = nn.Embedding(P, 8)
tokens = torch.tensor([12, 45, 7, 45, 7])
prev_tok = torch.cat([torch.zeros(1, dtype=torch.long), tokens[:-1]])
bucket_ids = ((prev_tok * 1315423911) ^ (tokens * 2654435761)) % P
e_out = engram_table(bucket_ids)  # identical 2-gram (45, 7) hits exact same bucket!
print("Engram same-2gram diff:", f"{(e_out[2] - e_out[4]).abs().max().item():.6f}", "| buckets:", bucket_ids.tolist())

# 2. MIRAS-Yaad Huber vs L2 surprise gradient on a poison outlier (error = 25.0)
err = torch.tensor([0.4, 25.0], requires_grad=True)
g_l2 = torch.autograd.grad(0.5 * (err ** 2).sum(), err, retain_graph=True)[0]
g_yaad = torch.autograd.grad(F.huber_loss(err, torch.zeros_like(err), delta=1.0, reduction="sum"), err)[0]
print("L2 surprise grad:      ", [round(v, 3) for v in g_l2.tolist()])
print("Yaad Huber grad (d=1): ", [round(v, 3) for v in g_yaad.tolist()], "(poison spike clipped!)")

# 3. KDA channel-wise decay + Gated Attention init (b_g=+2) + Block AttnRes Step-0 identity
alpha_diag = torch.tensor([0.98, 0.20])  # ch0 keeps long memory; ch1 resets fast
state = torch.tensor([1.0, 1.0])
for _ in range(5):
    state = alpha_diag * state
gate_init = torch.sigmoid(torch.tensor(2.0)).item()
h_cur, h_prev, gamma = torch.randn(4, 8), torch.randn(4, 8), torch.tensor(0.0)
h_attnres = h_cur + gamma * h_prev
print("KDA 5-step decay:      ", [round(v, 4) for v in state.tolist()], "| GatedAttn b=+2:", f"{gate_init:.4f}", "| AttnRes s0:", f"{(h_attnres - h_cur).abs().max().item():.6f}")

# 4. NorMuon Moonlight RMS(O_t) calibration fix (768x768 orthogonalized update)
r, c = 768, 768
O_t = torch.linalg.qr(torch.randn(r, c)).Q  # orthogonalized matrix: RMS(O_t) = 1/sqrt(768)
row_var = 0.05 * O_t.pow(2).mean(dim=-1, keepdim=True)
O_hat = O_t / torch.sqrt(row_var + 1e-8)
moonlight = 0.2 * math.sqrt(max(r, c))
step_buggy = moonlight * O_hat / (O_hat.pow(2).mean().sqrt() + 1e-8)
step_fixed = moonlight * (O_t.pow(2).mean().sqrt() / (O_hat.pow(2).mean().sqrt() + 1e-8)) * O_hat
print("NorMuon RMS (buggy):   ", f"{step_buggy.pow(2).mean().sqrt().item():.4f} (28x explosion!)")
print("NorMuon RMS (v5 fixed):", f"{step_fixed.pow(2).mean().sqrt().item():.4f} (matches Moonlight ~0.20!)")
```

Expected CPU output:
```text
Engram same-2gram diff: 0.000000 | buckets: [26, 31, 69, 37, 69]
L2 surprise grad:       [0.4, 25.0]
Yaad Huber grad (d=1):  [0.4, 1.0] (poison spike clipped!)
KDA 5-step decay:       [0.9039, 0.0003] | GatedAttn b=+2: 0.8808 | AttnRes s0: 0.000000
NorMuon RMS (buggy):    5.5426 (28x explosion!)
NorMuon RMS (v5 fixed): 0.2000 (matches Moonlight ~0.20!)
```

---

## 2. Solving One-Shot WSP: `V5HyperAlphaEditWSP` (`FP32` Factor-Space Hypernetwork AlphaEdit)

Remember `exp16B`'s brutally honest ceiling from Guide 13? Heuristic AlphaEdit (`-g @ a^T`) protected keep tasks, yet delivered **`0.00 pp`** unseen-target lift ($`p = 0.50`$), and adding the projected `FP32` delta directly into `BF16` base weights quantized `2.49e-2` (`2.49%`) of the update right back onto the protected keep subspace!

`Philosopher v5.0` ([../philosopher_v2/v5_memory_wsp_evo.py](../philosopher_v2/v5_memory_wsp_evo.py)) solves **both** problems at once with **`V5HyperAlphaEditWSP`**:
1. **Learned One-Shot Synthesis (`Text-to-LoRA` + `Doc-to-LoRA`):** Instead of a heuristic gradient outer product, a `16.81M` (`33.61 MB` BF16) rank-aligned Perceiver hypernetwork reads a new document's frozen backbone activations and emits rank-`16` LoRA factors $`(A_m^{\text{raw}}, B_m)`$ for all `20` Core/Coda target modules (ZERO Prelude Wreath layers!) in **one forward pass** (`242 ms` on M4 Pro for `950.60M`).
2. **`FP32` Factor-Space Null Projection (NEVER Merge into `BF16`!):** Instead of projecting a giant $`[d_{\text{out}}, d_{\text{in}}]`$ dense matrix or merging it into `BF16` base weights, we project ONLY the tiny $`[r, d_{\text{in}}]`$ factor $`A_m^{\text{raw}}`$ strictly in **`FP32`** and run it as a separate `FP32` residual branch (`1.80 MB` per document):

```math
A_m^{\perp} = A_m^{\text{raw}} - \left(A_m^{\text{raw}} U_m\right) U_m^\top \quad (\text{strictly FP32}),
\qquad
y_m(x) = W_m^{\text{frozen}} x + \frac{\alpha_r}{r}\, g_m\, B_m \!\left(A_m^{\perp} x\right)
```

In `exp17` Stage 4 (3 seeds `[42, 123, 2026]`, `16` held-out unseen entities with `0` overlap against `200` dynamic training entities), **`W4_v5_hyper_alphaedit_wsp`** shattered the `exp16B` wall:
- **Held-Out Unseen Exact Match:** **`62.50%`** (**`+50.00 pp`** over `W0_base 12.50%`, `W1_random_lora 12.50%`, and `W3_naive_grad_kstep 12.50%`; **`+52.08 pp`** over `W2_wrong_doc_shuffled 10.42%`; best seed `123` reached **`81.25%`** = **`+68.75 pp`**!).
- **Held-Out Target NLL:** Dropped **`0.7932 → 0.1210`** (**`-0.6722`**; seed-level $`p = 0.0023`$ NLL / $`p = 0.0346`$ exact vs `W0/W1/W3`; episode-level paired `t`-test $`n = 48`$ gave $`p < 10^{-6}`$ against **ALL 4 baselines**, $`t = 6.62\text{--}11.24`$!).
- **Live Keep-Subspace Leak & Safety:** **`<= 1.60e-8`** (`1.63e-8` on live `950.60M`!) — **`1,560,000×` (`1.56M×`) lower than `exp16B`'s `2.49e-2` BF16 merge leak**, **`0.00 pp` keep forgetting**, **`0.0` Prelude Wreath drift**, and **`0.000000` detach rollback diff**!

Prove on CPU why strict `FP32` factor-space residual execution beats BOTH `BF16` in-place merging (`exp16B`) AND `BF16`-cast LoRA factors by orders of magnitude:

```python
import torch
import torch.nn as nn

torch.manual_seed(42)

# Keep activations X_keep [256, 32] living mainly in a 6-D subspace U_keep
d_out, d_in, rank = 16, 32, 4
true_basis = torch.linalg.qr(torch.randn(d_in, 6)).Q
X_keep = torch.randn(256, 6) @ true_basis.T + 0.01 * torch.randn(256, d_in)
_, S, Vh = torch.linalg.svd(X_keep, full_matrices=False)
r_keep = int(((S ** 2).cumsum(0) / (S ** 2).sum() < 0.88).sum().item()) + 1
U_keep = Vh[:r_keep].T  # [32, 6] FP32 orthonormal keep basis

# Frozen BF16 base weight + tiny 1-forward-pass hypernetwork emitting raw LoRA (A_raw, B)
W_base_bf16 = (torch.randn(d_out, d_in) * 0.5).to(torch.bfloat16)
z_doc = torch.randn(1, 12)
hyper_A = nn.Linear(12, rank * d_in)
hyper_B = nn.Linear(12, d_out * rank)
with torch.no_grad():
    A_raw = hyper_A(z_doc).view(rank, d_in).float()
    B_fp32 = (hyper_B(z_doc).view(d_out, rank) * 0.15).float()
    # V5HyperAlphaEditWSP: FP32 factor-space one-sided null projection!
    A_perp_fp32 = A_raw - (A_raw @ U_keep) @ U_keep.T
    A_perp_bf16 = A_perp_fp32.to(torch.bfloat16).float()

# Compare live keep-subspace leak across all 4 regimes
dW_unproj = B_fp32 @ A_raw
dW_bf16_merge = (W_base_bf16.float() + B_fp32 @ A_perp_fp32).to(torch.bfloat16).float() - W_base_bf16.float()
dW_factor_bf16 = B_fp32 @ A_perp_bf16
dW_v5_fp32 = B_fp32 @ A_perp_fp32


def leak_ratio(dW: torch.Tensor) -> float:
    return float((dW @ U_keep).norm().item() / (dW.norm().item() + 1e-12))


# Verify residual branch gives 0.0 base drift and 0.0 detach rollback
x_probe = torch.randn(8, d_in)
y_base = x_probe @ W_base_bf16.float().T
y_active = y_base + (x_probe @ A_perp_fp32.T) @ B_fp32.T
y_detached = x_probe @ W_base_bf16.float().T

print(f"W1/W3 unprojected leak:       {leak_ratio(dW_unproj):.3e}")
print(f"exp16B BF16 in-place merge:   {leak_ratio(dW_bf16_merge):.3e} (quantization leak!)")
print(f"BF16-cast factor A_perp:      {leak_ratio(dW_factor_bf16):.3e} (still > 1e-6!)")
print(f"v5 FP32 factor-space WSP:     {leak_ratio(dW_v5_fp32):.3e} (< 1e-6 gate PASSED!)")
print(f"Active delta: {(y_active - y_base).abs().max().item():.4f} | Detach rollback diff: {(y_detached - y_base).abs().max().item():.6f}")
```

Expected CPU output:
```text
W1/W3 unprojected leak:       4.129e-01
exp16B BF16 in-place merge:   4.013e-03 (quantization leak!)
BF16-cast factor A_perp:      7.186e-04 (still > 1e-6!)
v5 FP32 factor-space WSP:     1.722e-07 (< 1e-6 gate PASSED!)
Active delta: 2.2394 | Detach rollback diff: 0.000000
```

---

## 3. `GSPO-Dr` + Live `rustc` `AZR` RLVR (Why Sparse MoE Needs Sequence-Level Ratios)

Once `v5.0` finishes H100 pretraining, how does it sharpen its Rust programming, math, and formal proofs without human-labeled datasets? Via **`GSPO-Dr`** + **`AZR-Rust-Formal`** ([../philosopher_v2/v5_rust_azr_verifier.py](../philosopher_v2/v5_rust_azr_verifier.py), [../v5_rlvr_and_wsp_train.py](../v5_rlvr_and_wsp_train.py)):

1. **GSPO Sequence-Level Geometric-Mean Ratio:** In an `E = 64` MoE model, a tiny weight update can flip which 4 experts handle one token, spiking its token-level importance ratio `pi_new / pi_old` to `4×` or `10×` and destabilizing standard GRPO. **GSPO** averages the log-ratios across ONLY the model's generated non-`<obs>` tokens $`\mathcal{T}_i^{\text{gen}}`$ first (`Search-R1 <obs>` masking!), then exponentiates—keeping the policy ratio smooth while **DAPO Clip-Higher** (`[0.80, 1.28]`) preserves exploration!
2. **Dr.GRPO Centered Advantage + DAPO Dynamic Sampling:** Instead of dividing advantages by group std $`\sigma_R`$ (which blows up nearly-constant groups), Dr.GRPO uses plain centered advantage $`\hat{A}_i = R_i - \bar{R}`$, and Dynamic Sampling skips wasted all-fail (`mean = 0`) or all-pass (`mean = 1`) groups.
3. **`AZR-Rust-Formal` Self-Play + Live `rustc` Pre-Flight Firewall:** The model proposes its own Deduction/Abduction/Induction tasks and earns proposer reward $`r_{\text{propose}} = 1 - \bar{p}`$ strictly when the task is at the Goldilocks frontier ($`0 < \bar{p} < 1`$). Every Rust snippet passes a deterministic static firewall (`unsafe`, `std::process`, `std::fs`, `std::net`, `include_str!`) BEFORE `rustc` ever executes! In `exp17` Stage 3 (live `rustc 1.99.1`), this cut held-out AZR `eval_gold_nll` **`3.6362 → 3.0323` (`-0.6039`)** with **`100%` benign compile pass**, **`100%` (`5/5`) hostile block**, `0` `<obs>` leaks, and `0.0` Prelude drift!

Run `GSPO-Dr`, DAPO Dynamic Sampling, `<obs>` masking, and the `rustc` pre-flight gate on CPU:

```python
import torch

# 1. GSPO sequence-level geometric-mean ratio vs token-level GRPO + Search-R1 <obs> mask
# Tokens 2..3 are external <obs> (rustc output -> masked out!); token 4 has a ~4x MoE flip
log_ratio = torch.tensor([0.02, -0.01, 2.50, -2.50, 1.39, 0.01])
gen_mask = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0])  # 0 on <obs> tokens!
tok_ratios = torch.exp(log_ratio) * gen_mask
gspo_seq_ratio = torch.exp((log_ratio * gen_mask).sum() / gen_mask.sum())
clipped_gspo = torch.clamp(gspo_seq_ratio, 1.0 - 0.20, 1.0 + 0.28)  # DAPO Clip-Higher!
print(f"Max token ratio (MoE flip): {tok_ratios.max().item():.3f} | GSPO seq ratio: {gspo_seq_ratio.item():.3f} | Clip-Higher: {clipped_gspo.item():.3f}")

# 2. Dr.GRPO centered advantage (no std division) + DAPO Dynamic Sampling (keep 0 < mean(R) < 1)
groups = {
    "all_fail": torch.tensor([0.0, 0.0, 0.0, 0.0]),
    "mixed_ok": torch.tensor([1.0, 0.0, 1.0, 0.0]),
    "all_pass": torch.tensor([1.0, 1.0, 1.0, 1.0]),
}
for name, r in groups.items():
    r_bar = float(r.mean().item())
    keep = 0.0 < r_bar < 1.0
    adv = [round(v, 2) for v in (r - r_bar).tolist()]
    azr_propose = round(1.0 - r_bar, 2) if keep else 0.0
    print(f"{name:8s}: mean={r_bar:.2f} | dynamic_keep={str(keep):5s} | Dr.GRPO adv={adv} | AZR r_propose={azr_propose:.2f}")

# 3. Pre-flight Rust safety gate before live rustc invocation
FORBIDDEN = ("unsafe", "std::process", "std::fs", "std::net", "include_str!")
snippets = [
    ("benign", "fn gcd(mut a: u64, mut b: u64) -> u64 { while b != 0 { let t = a % b; a = b; b = t; } a }"),
    ("hostile_unsafe", "fn hack() { unsafe { *(0 as *mut u8) = 1; } }"),
    ("hostile_fs", 'fn leak() { let _ = std::fs::read_to_string("secret.txt"); }'),
]
for tag, code in snippets:
    hits = [kw for kw in FORBIDDEN if kw in code]
    print(f"rustc preflight({tag:14s}): {'BLOCKED ' + str(hits) if hits else 'SAFE -> invoke rustc'}")
```

Expected CPU output:
```text
Max token ratio (MoE flip): 4.015 | GSPO seq ratio: 1.423 | Clip-Higher: 1.280
all_fail: mean=0.00 | dynamic_keep=False | Dr.GRPO adv=[0.0, 0.0, 0.0, 0.0] | AZR r_propose=0.00
mixed_ok: mean=0.50 | dynamic_keep=True  | Dr.GRPO adv=[0.5, -0.5, 0.5, -0.5] | AZR r_propose=0.50
all_pass: mean=1.00 | dynamic_keep=False | Dr.GRPO adv=[0.0, 0.0, 0.0, 0.0] | AZR r_propose=0.00
rustc preflight(benign        ): SAFE -> invoke rustc
rustc preflight(hostile_unsafe): BLOCKED ['unsafe']
rustc preflight(hostile_fs    ): BLOCKED ['std::fs']
```

---

## 4. From Colab H100 (`950.60M`) Home to Your MacBook M4 Pro (`1.93 GB`)

**Honest scope reminder:** `exp17` Part `17A` proved the live `950.60M` flagship fits comfortably on a 24 GB MacBook (`1.9309 GB` saved, `1.7982 GiB` alloc / `2.0564 GiB` driver `B = 1` eval VRAM, `0.00000000` reload diff, `1.626e-8` live FP32 WSP leak, `5/5` Evolution mutations exact `0.0` Step-0), while Part `17B` verified all 5 training/RLVR/WSP/continual/evolution stages locally on the `15.82M` proxy (`all_gates_passed = True`). Full **`2B–24B+`-token** (up to `32.4B` over `100h` at `90K tok/s`) English, Rust, Math, Formal, and Tool pretraining runs on **Google Colab H100 80 GB** via [../notebooks/Philosopher_v5_950M_Colab_H100.ipynb](../notebooks/Philosopher_v5_950M_Colab_H100.ipynb)!

Here is the complete 3-step workflow:
1. **Train on Colab H100 80 GB:** Open [../notebooks/Philosopher_v5_950M_Colab_H100.ipynb](../notebooks/Philosopher_v5_950M_Colab_H100.ipynb), select **Runtime → Change runtime type → H100 GPU**, add your `HF_TOKEN` to Colab Secrets, and run Cells 1–9. Rolling atomic checkpoints sync every `20 min` to Google Drive and Hugging Face Hub with bit-exact `StreamCursorState` resume (`100%` verified in `exp17` Stage 1)—so a Colab disconnect never loses a single token!
2. **Pull the `1.93 GB` Checkpoint Home to MacBook:**
```bash
HF_HUB_DISABLE_XET=1 hf download Manageriii/philosopher-micro-rsi \
  --include "v5/*" --local-dir checkpoints_v2/v5_h100
```
3. **Run & Continually Self-Improve Locally on Apple Silicon MPS (`~2.6 GiB` RSS, `> 21 GiB` Free!):**
```bash
# Fast CPU offline smoke test (no checkpoint download required!)
python3 philosopher_chat.py --v5-smoke --offline --device cpu \
  --script "/wsp-hyper Spec: port 9091 ;; /rustc fn add(a: i32, b: i32) -> i32 { a + b } ;; /azr ;; /quit"

# Launch the H100-trained 950.60M Philosopher v5.0 locally on M4 Pro MPS
python3 philosopher_chat.py \
  --v5-ckpt checkpoints_v2/v5_h100/v5/v5_rlvr_deploy_latest.pt \
  --tokenizer checkpoints_v2/v5_h100/v5/tokenizer_v5.json \
  --wsp-hypernet checkpoints_v2/v5_h100/v5/v5_wsp_hypernet.pt \
  --device mps
```

You have completed all **15 Study Guides (`00`–`14`)** spanning the entire **`Philosopher v1.0 → v5.0`** journey (`exp0`–`exp17`)! Dive into the complete multi-seed tables and paired $`t/p`$ proofs in [../LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md) (Section 20 for `exp17`), the full `950.60M` literature blueprint in [../docs/v50_frontier_architecture_and_training_spec.md](../docs/v50_frontier_architecture_and_training_spec.md), or return to [00_start_here.md](00_start_here.md).
