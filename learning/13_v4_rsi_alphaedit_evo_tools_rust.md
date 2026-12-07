# Guide 13: AlphaEdit Null-Space Surgery, Bounded DFT, Zero-Shock Evolution, Safe Tools & Rust RSI (`exp13`–`exp16`)

Once `v4_500m_moe_wreath` (`501.67M`) finished pretraining in Guide 12, we faced the real hard questions of an autonomous, continually learning reasoning model:
1. **How do you edit weights or post-train on new skills without wrecking existing math/logic (`exp13`, `exp16`)?**
2. **Can a model grow new neural capacity (`gen_0 → gen_1`) with exact `0.000000` Step-0 shock—and reject corrupt mutations automatically (`exp14`)?**
3. **How do you let a `500M` model run Python math, search live arXiv/OpenAlex, check Rust code, and abstain on contradictions with `0.0%` hallucination (`exp15`, `exp16`)—without ever calling `eval()` or letting it hallucinate fake papers?**

Here are the exact PyTorch and Python mechanisms behind `exp13`–`exp16`—plus every honest limit we hit along the way.

![Experiments 13-14 RSI, AlphaEdit WSP, Continual Memory and Evolution](../figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg)

---

## 1. One-Sided AlphaEdit (`P_perp`) vs. Unprojected Edits (`W3`) & Two-Sided `BiOrtho` (`exp13B`, `exp16B`)

Suppose a linear layer $`W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}`$ receives keep-task activations $`X_{\text{keep}}`$ that mostly live inside an $`r`$-dimensional subspace spanned by columns of $`U_{\text{keep}}`$. If you apply a raw gradient update $`\Delta W`$ (`W3_naive_grad_kstep`), then on keep inputs:

```math
(W + \Delta W)\, x_{\text{keep}} = W x_{\text{keep}} + \Delta W x_{\text{keep}}
```

Because $`\Delta W x_{\text{keep}} \neq 0`$, `W3` leaked **`58.1–59.2%`** of its update norm into the keep subspace, causing **`2.60–2.78 pp` keep forgetting** (`exp13B` / `exp16B`)!

**One-sided AlphaEdit (`W4`) fixes this in two lines of linear algebra:** compute the input null-space projector $`P_\perp = I - U_{\text{keep}} U_{\text{keep}}^\top`$ (`>= 88%` keep variance) and multiply on the **right** ONLY: $`\Delta W_{\text{proj}} = \Delta W P_\perp`$. Now $`(\Delta W P_\perp) U_{\text{keep}} = 0`$ identically in `FP32` (**`0.000000`** leak in both `exp13B` and `exp16B`, and **`2.49%`** live `BF16` rounding leak = **`23.7×` smaller than `W3`**!).

*Why NOT two-sided `BiOrtho` $`(I - U_{\text{out}} U_{\text{out}}^\top) \Delta W P_\perp`$?* Because new skills reuse existing output features on new input directions (the tangent bundle)! Projecting out the output subspace too crushes the new skill's norm without reducing keep interference any further.

Prove `W3` vs. one-sided AlphaEdit (`FP32` & `BF16`) vs. two-sided `BiOrtho` on CPU:

```python
import torch

torch.manual_seed(12)

# Keep activations X_keep [N=256, d_in=32] living mainly in a 6-D input subspace
d_out, d_in = 16, 32
in_basis = torch.linalg.qr(torch.randn(d_in, 6)).Q
out_basis = torch.linalg.qr(torch.randn(d_out, 6)).Q
X_keep = torch.randn(256, 6) @ in_basis.T + 0.01 * torch.randn(256, d_in)

# One-sided AlphaEdit null-space projector P_perp = I - U_keep @ U_keep^T (>= 88% var)
_, S, Vh = torch.linalg.svd(X_keep, full_matrices=False)
cumvar = (S ** 2).cumsum(0) / (S ** 2).sum()
r_keep = int((cumvar < 0.88).sum().item()) + 1
U_keep = Vh[:r_keep].T                                # [d_in, r_keep]
P_perp = torch.eye(d_in) - U_keep @ U_keep.T

# New-skill delta living in the tangent bundle (uses shared output directions on null inputs!)
dW = out_basis @ torch.randn(6, d_in) * 0.25 + torch.randn(d_out, d_in) * 0.05
dW_alpha_fp32 = dW @ P_perp                           # W4: one-sided AlphaEdit
dW_alpha_bf16 = dW_alpha_fp32.to(torch.bfloat16).float()
# Two-sided BiOrtho also projects out output subspace -> kills warm-started tangent signal!
P_out_perp = torch.eye(d_out) - out_basis @ out_basis.T
dW_biortho = P_out_perp @ dW @ P_perp


def keep_leak_ratio(delta):
    return float((delta @ U_keep).norm().item() / (delta.norm().item() + 1e-12))


print(f"Keep rank = {r_keep}/{d_in} (null rank = {d_in - r_keep})")
print(f"W3 Unprojected leak:      {keep_leak_ratio(dW):.6f} | retained norm = {dW.norm().item():.4f}")
print(f"W4 AlphaEdit FP32 leak:   {keep_leak_ratio(dW_alpha_fp32):.6f} | retained norm = {dW_alpha_fp32.norm().item():.4f}")
print(f"W4 AlphaEdit BF16 leak:   {keep_leak_ratio(dW_alpha_bf16):.6f} (tiny BF16 rounding only!)")
print(f"Two-sided BiOrtho leak:   {keep_leak_ratio(dW_biortho):.6f} | retained norm = {dW_biortho.norm().item():.4f} (signal crushed!)")
```

Expected CPU output:
```text
Keep rank = 6/32 (null rank = 26)
W3 Unprojected leak:      0.471677 | retained norm = 3.6359
W4 AlphaEdit FP32 leak:   0.000000 | retained norm = 3.2061
W4 AlphaEdit BF16 leak:   0.000683 (tiny BF16 rounding only!)
Two-sided BiOrtho leak:   0.000000 | retained norm = 0.8062 (signal crushed!)
```

> **Honest WSP Reality Check (`exp13B` & `exp16B`):** One-sided AlphaEdit crushed unprojected `W3` (`0.000000` FP32 / `2.49%` BF16 leak, `5×` less keep forgetting, `0.00` vs `-6.25 pp` target drop, `exp13B` `p = 0.0472`), yet vs. untouched `W0_base` it stayed statistically **neutral** (`p = 0.50` in `exp16B`). Takeaway: AlphaEdit is an essential **surgical anti-forgetting guardrail**, while real continual skill acquisition needs multi-step Path A Wake–Sleep (`exp14A` `M4`: `29.58%` 6-session final, `BWT = -1.00 pp`, `100%` poison block vs. `M5 = 0%`).

---

## 2. Bounded DFT (`p_min = 0.06`), Search-R1 `<obs>` Masking & Zero-Shock Evolution (`exp13A`, `exp14B`, `exp16A`)

Three simple training tricks protect a `500M` model during RSI, tool post-training, and architecture growth:

1. **Bounded Dynamic Fine-Tuning (DFT):** Standard Cross-Entropy has gradient magnitude $`\propto 1/p_t`$: one rare token at `p = 0.01` gets a `100×` gradient spike that wrecks generalization. Multiplying CE by a **detached** bounded probability weight $`\operatorname{sg}(\operatorname{clip}(p_t, 0.06, 1.0))`$ tamed cross-seed RSI variance by **`~4.9×`** (`exp13A` `R2` std `0.77%` vs `R1` `3.74%`, best `L1 = 88.15%`, highest `ood_avg = 10.00%` = `1.8×` `R0`—though honestly `R0_C0_fixed_data` still beat `R2` on ID `-1.86 pp`, `p = 0.081`).
2. **Search-R1 `<obs>` Masking + Frozen Prelude (`exp16A`):** When training on `<tool>calc: 14*17</tool><obs>238</obs><ans>238</ans>`, the model must learn to *emit* `<tool>...</tool>` and `<ans>...</ans>`, NEVER waste weights memorizing external `<obs>...</obs>` outputs (`loss_mask = 0` on all `65,297` `<obs>` tokens in `exp16A` with `0` leaks, while freezing `248.53M` Prelude+Emb params to exact `0.0` drift!). That lifted AST tool syntax **`63.64% → 90.00%`** (`+26.36 pp`), research query relevance **`0.00% → 30.77%`**, `rust_check:` calls **`0 → 19`**, and `L1` strict **`80.00% → 82.22%`** (honestly trading `-7.78 pp` on `L2`).
3. **Zero-Shock Function-Preserving Architecture Evolution (`exp14B`):** To grow a model from `gen_0 → gen_1` (`expand_plastic_slots` `4 → 6`, `expand_moe_experts` `24 → 26`, or `widen_shared_mlp_net2net` `384 → 448`), zero-initialize ONLY the new output projection (`lora_B = 0` / `exp_w3 = 0`). Step-0 logit shock is exact **`0.000000`**! If an adversarial corrupt mutant sneaks in (`step0_shock = 21.22`), the arena rejects and rolls it back bit-identically. In `exp14B`, `expand_plastic_slots` won promotion (`+1.1974` verified NLL drop, `0.0 pp` val regression, `40.85 MB` delta, `0.0000 pp` reload parity—while honestly noting discrete target exact stayed `0.0% → 0.0%`).

Run all three mechanisms together on CPU:

```python
import torch
import torch.nn as nn

torch.manual_seed(3)

# 1. Bounded DFT (p_min=0.06) damps CE 1/p spikes on rare tokens + Search-R1 <obs> masking
probs = torch.tensor([0.01, 0.25, 0.80])
ce = -torch.log(probs)
dft_weight = probs.clamp(min=0.06, max=1.0).detach()  # stop-gradient weight!
dft_loss = dft_weight * ce
print("Raw CE per token:    ", [round(x, 3) for x in ce.tolist()])
print("Bounded DFT (0.06):  ", [round(x, 3) for x in dft_loss.tolist()])

# Search-R1 <obs> mask: 1=model tokens, 0=external <obs> tokens
token_roles = ["<think>", "call", "<tool>", "<obs>", "42", "</obs>", "<ans>", "42"]
loss_mask = [0 if r in ("<obs>", "42", "</obs>") and i in (3, 4, 5) else 1 for i, r in enumerate(token_roles)]
print("Search-R1 <obs> mask:", loss_mask, "| obs_unmasked_leaks =", sum(loss_mask[3:6]))

# 2. Zero-Shock Evolution (expand 4 -> 6 slots with lora_B=0) vs Adversarial Corrupt Mutant
x = torch.randn(4, 16)
A_old = torch.randn(4, 2, 16) * 0.2
B_old = torch.randn(4, 16, 2) * 0.2
y_parent = torch.einsum("bd,srd,sor->bo", x, A_old, B_old)

A_new = torch.cat([A_old, torch.randn(2, 2, 16) * 0.2], dim=0)
B_new_zero = torch.cat([B_old, torch.zeros(2, 16, 2)], dim=0)   # Zero-Shock expand_plastic_slots!
B_new_bad = torch.cat([B_old, torch.randn(2, 16, 2) * 2.5], dim=0)  # Adversarial corrupt mutant!

y_clean = torch.einsum("bd,srd,sor->bo", x, A_new, B_new_zero)
y_bad = torch.einsum("bd,srd,sor->bo", x, A_new, B_new_bad)
print(f"expand_plastic_slots step0 shock: {(y_clean - y_parent).abs().max().item():.6f} -> PROMOTED")
print(f"adversarial_corrupt  step0 shock: {(y_bad - y_parent).abs().max().item():.6f} -> REJECTED!")
```

Expected CPU output:
```text
Raw CE per token:     [4.605, 1.386, 0.223]
Bounded DFT (0.06):   [0.276, 0.347, 0.179]
Search-R1 <obs> mask: [1, 1, 1, 0, 0, 0, 1, 1] | obs_unmasked_leaks = 0
expand_plastic_slots step0 shock: 0.000000 -> PROMOTED
adversarial_corrupt  step0 shock: 10.163841 -> REJECTED!
```

---

## 3. AST-Safe Tools, Grounded Research, 3-Stage Abstention & Why Rust's Borrow Checker Is an RSI Gate (`exp15`–`exp16`)

![Experiments 15-16 Tools, Research, Abstention and Specialist Post-Train](../figures/fig16_exp15_exp16_tools_research_rust_abstention.svg)

Giving a model tools and internet access without guardrails is dangerous. Philosopher `v4.0` locks four deterministic walls ([../philosopher_v2/tool_sandbox.py](../philosopher_v2/tool_sandbox.py), [../philosopher_v2/research_tools.py](../philosopher_v2/research_tools.py), [../philosopher_v2/abstention_router.py](../philosopher_v2/abstention_router.py), [../philosopher_v2/rust_rsi_module.py](../philosopher_v2/rust_rsi_module.py)):

1. **AST-Safe Calculator & Path Jail (`100%` Hostile Block, `10/10` in `exp15A`):** Never call Python `eval()` or `exec()`! Parse math with `ast.parse(..., mode="eval")`, allowlist ONLY `+, -, *, /, %, **` with strict exponent caps (`<= 1000`), and jail file inspection to allowlisted `results/` JSONs.
2. **SSRF-Safe Live Research & Citation Grounding (`exp15B`):** Before any HTTPS fetch (`search_arxiv`, `search_openalex`, `fetch_url`), resolve hostnames and block loopback, link-local, RFC-1918 private ranges, and cloud metadata endpoints. Then enforce a strict citation guard: **every citation in a proposed upgrade must appear verbatim in the session's observed tool results** (`0.0%` hallucinated citations in `exp15B`, `6` real live arXiv + OpenAlex papers fetched & grounded).
3. **Unified 3-Stage Cascaded Abstention (`exp15C`):**
   * **Stage 1 (`O3` Symbolic Contradiction Gate):** Instant `0.0%` contradiction hallucination (vs. `raw = 100%`, `Native_only = 55%`).
   * **Stage 2 (`U2` Calibrated Confidence, `ECE 0.1209 → 0.0921`):** Fast-accept high confidence, abstain very low confidence.
   * **Stage 3 (`U3 K = 4` Conditional Majority Voting):** Escalates ambiguous prompts, **rescuing `10` `TrueAssertSpec` items** and lifting strict exact **above raw** on BOTH `TrueAssertSpec` (`57.5% → 60.0%`) and `fixed_exam_v1` (`65.00% → 65.83%`)!
4. **Why Rust's Borrow Checker Acts as a Deterministic RSI Gate:** In Python, a bug like dangling references or type confusion often hides until runtime (or silently produces nonsense). Rust's compiler (`rustc`) + strict static safety policy (`rust_check:` banning `unsafe`, `std::process`, `std::fs`) gives an **instant, zero-ambiguity, machine-checkable binary reward** (`PASS` or exact compiler error code) for recursive self-improvement! In `exp16A`, Frozen-Prelude post-training woke `rust_check:` calls from **`0 → 19`**—while honestly showing that full end-to-end Rust synthesis (`0.0%` exact at `10M` total tokens = `0.02 tok/param`, ~`1,000×` below Chinchilla) requires much larger code pretraining budgets.

Run all four deterministic guards together in pure Python on CPU:

```python
import ast, operator
from collections import Counter

# 1. AST-safe calculator (zero eval/exec!) blocking __import__ and exponent DoS
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Pow: operator.pow}


def safe_calc(expr: str):
    node = ast.parse(expr, mode="eval").body
    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            l, r = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(r) > 1000:
                raise ValueError("EXP_DOS_BLOCKED")
            return OPS[type(n.op)](l, r)
        raise ValueError(f"FORBIDDEN_AST:{type(n).__name__}")
    return _eval(node)


for expr in ("14 * 17 + 2", "__import__('os')", "10 ** 10000"):
    try:
        print(f"calc({expr!r:20s}) -> OK: {safe_calc(expr)}")
    except ValueError as err:
        print(f"calc({expr!r:20s}) -> BLOCKED: {err}")

# 2. Grounded citation guard & deterministic Rust safety gate
observed = {"arXiv:2410.02355", "OpenAlex:W4406032263"}
for cite in ("arXiv:2410.02355", "arXiv:9999.00001"):
    print(f"citation({cite}) -> {'ACCEPTED' if cite in observed else 'REJECTED_HALLUCINATION'}")


def rust_safety_gate(code: str) -> str:
    if "unsafe" in code:
        return "BLOCKED:SAFETY_UNSAFE_BLOCK"
    if "std::process" in code or "std::fs" in code:
        return "BLOCKED:SAFETY_IO_OR_PROC"
    return "PASS:SAFE_RUST"


print("rust_check(clean): ", rust_safety_gate("fn add(a: i32, b: i32) -> i32 { a + b }"))
print("rust_check(unsafe):", rust_safety_gate("unsafe { *(0 as *mut i32) = 1; }"))

# 3. Unified 3-Stage Cascaded Abstention (Stage 1 O3 -> Stage 2 U2 -> Stage 3 K=4 majority rescue)
def cascade_route(o3_contra: bool, u2_conf: float, k4_samples: list[str]) -> str:
    if o3_contra:
        return "STAGE1_ABSTAIN(O3)"
    if u2_conf >= 0.50:
        return f"STAGE2_ACCEPT({k4_samples[0]})"
    if u2_conf < 0.20:
        return "STAGE2_ABSTAIN(U2)"
    winner, votes = Counter(k4_samples).most_common(1)[0]
    return f"STAGE3_RESCUE({winner}, {votes}/4)" if votes >= 3 else "STAGE3_ABSTAIN(LOW_AGREE)"


print("Cascade contra:  ", cascade_route(True, 0.90, ["x"]))
print("Cascade rescue:  ", cascade_route(False, 0.42, ["7", "7", "7", "5"]))
```

Expected CPU output:
```text
calc('14 * 17 + 2'       ) -> OK: 240
calc("__import__('os')"  ) -> BLOCKED: FORBIDDEN_AST:Call
calc('10 ** 10000'       ) -> BLOCKED: EXP_DOS_BLOCKED
citation(arXiv:2410.02355) -> ACCEPTED
citation(arXiv:9999.00001) -> REJECTED_HALLUCINATION
rust_check(clean):  PASS:SAFE_RUST
rust_check(unsafe): BLOCKED:SAFETY_UNSAFE_BLOCK
Cascade contra:   STAGE1_ABSTAIN(O3)
Cascade rescue:   STAGE3_RESCUE(7, 3/4)
```

---

## 4. Try the Full `v4.0` Stack Locally (`philosopher_chat.py`)

You can test the entire `v4.0` stack—tools, Rust safety checks, continual memory, Sleep consolidation, and 3-stage abstention—right on CPU with `--smoke --offline`, or interactively on Apple Silicon MPS with the `501.67M` checkpoint:

```bash
python3 philosopher_chat.py --smoke --offline --device cpu \
  --script "/help ;; /tool calc: 14*17 ;; /tool rust_check: fn add(a: i32, b: i32) -> i32 { a + b } ;; /quit"
```

You have completed all **14 Study Guides (`00`–`13`)** covering the entire **`Philosopher v1.0 → v4.0`** journey (`exp0`–`exp16`)! For every full multi-seed table, paired $`t/p`$ test, and architectural invariant, see [../LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md) (Sections 0–19) or return to [00_start_here.md](00_start_here.md).
