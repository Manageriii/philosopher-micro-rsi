# Guide 11: Continual Test-Time Memory on a Frozen `500M` MoE Model (`exp11`, `v3.5`)

Imagine you just trained a **`500,800,000`-parameter** reasoning model (`v3_500m_moe_wreath_latest.pt` from Guide 10) on your laptop. You ask it a brand-new project fact:

> `"fact: Lookup assigned port for Project Cobalt ->"`

A static model (`M0_frozen_base`) scores **`0.00%`**—its weights are frozen in stone after pretraining, so it cannot learn a single new fact during use.

*"Easy!"* you might think. *"Just run normal PyTorch SGD on the `500M` weights every time the user teaches a new fact!"*

That is our **`M1_naive_online_sgd`** control in Experiment 11 ([../exp11_path_a_moe_continual_memory.py](../exp11_path_a_moe_continual_memory.py), core engine in [../philosopher_v2/continual_memory.py](../philosopher_v2/continual_memory.py)). Watch what happened when `M1` trained sequentially across four sessions (`S1` new facts → `S2` new 4-op rules → `S3` unseen filler idioms → `S4` multi-hop corrections):
* Yes, mutating all `500.80M` weights let `M1` jump to **`86.11%`** on `S3` filler idioms—
* **BUT** by the end of `S4`, `M1` **completely wiped `S1_facts` back to `0.00%`**, dropped **`-5.92 pp`** on core `L1–L3` reasoning (`55.92% → 50.00%`), dropped **`-3.06 pp`** on `16-op` long-horizon extrapolation (`22.50% → 19.44%`), burned `3.18 GB` VRAM, and forced saving a whole **`966 MB`** mutated checkpoint copy!

In **Philosopher `v3.5` (Path A)**, we built a much smarter design: keep all **`500.80M` base weights bit-for-bit frozen (`0.0` drift)**, attach an **`8.95M` (`1.787%`) continual-memory overlay** strictly above the locked Wreath gears, guard every live write with our `O3` + deterministic verifier gate, consolidate memories offline during **Sleep**, and save ONLY a **`43.28 MB`** `weights_only=True` delta file!

![Experiment 11 Path A Continual Memory on 500.80M MoE+Wreath](../figures/fig13_exp11_path_a_continual_memory.svg)

---

## 1. Fix 0: Zero-Drop MoE Micro-Chunking (`#268` Traffic-Jam Fix)

Remember the Sparse MoE traffic jam from Guide 10? During cached 1-token decoding, every prompt in a batch emits `<think>` on the exact same step, piling onto the same experts:
* At `bs = 16`, legacy fixed-capacity dispatch set `cap = 4` tokens per expert—dropping up to `75%` of synchronized tokens and crashing `L1` accuracy (`n = 90`) to **`45.56%`**!
* At `bs = 32`, `cap = 16` still dropped overflow tokens, scoring **`66.67%`**.

**The fix (`zero_drop_sparse_moe_forward` in [../philosopher_v2/continual_memory.py](../philosopher_v2/continual_memory.py)):** Instead of capping how many tokens an expert can accept, slice any decode batch `N <= 64` into static **`8`-token micro-chunks** (`index_select` + `torch.bmm`, padded to a multiple of `8` so Apple MPS compiles just one static kernel shape) and use bucketed max-load dispatch for large prefills `N > 64`. Result on the **exact same frozen checkpoint**: **`L1 = 73.33%`** at **both** `bs = 16` and `bs = 32` (**`0.0000 pp`** batch difference, **`+27.77 pp`** over legacy `bs = 16`, **`+6.66 pp`** over legacy `bs = 32`)!

Prove zero-drop micro-chunking vs. legacy `cap = 4` dropping on your CPU in 30 lines:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)

# Toy Sparse MoE (E=16 experts, top-2) with synchronized tokens hitting the same experts
E, K, D = 16, 2, 16
W_exp = torch.randn(E, D, D) * 0.25
x = torch.randn(16, D)                       # bs=16 synchronized <think> step
# Force most prompts in the batch onto experts 3 and 7 (like synchronized <think>!)
logits = torch.full((16, E), -4.0)
logits[:, 3] = 2.0
logits[:, 7] = 1.5
probs = F.softmax(logits, dim=-1)
top_w, top_idx = torch.topk(probs, k=K, dim=-1)
top_w = top_w / top_w.sum(dim=-1, keepdim=True)


def run_chunk(xc, idx_c, wc):
    nc = xc.shape[0]
    w_sel = W_exp.index_select(0, idx_c.reshape(-1))             # [nc*K, D, D]
    x_rep = xc.unsqueeze(1).expand(nc, K, D).reshape(nc * K, 1, D)
    y_sel = torch.bmm(x_rep, w_sel).squeeze(1).view(nc, K, D)
    return (y_sel * wc.unsqueeze(-1)).sum(dim=1)


# 1. Exact reference (1 prompt at a time -> 0 drops)
y_exact = torch.cat([run_chunk(x[i:i+1], top_idx[i:i+1], top_w[i:i+1]) for i in range(16)], dim=0)

# 2. Legacy fixed-capacity bs=16 (cap=4 per expert -> drops 12/16 tokens on expert 3 & 7!)
y_legacy = torch.zeros_like(x)
dropped = 0
for e in range(E):
    toks, slots = (top_idx == e).nonzero(as_tuple=True)
    kept = toks[:4]
    dropped += max(0, len(toks) - 4)
    if len(kept) > 0:
        w_e = top_w[kept, slots[:4]].unsqueeze(-1)
        y_legacy[kept] += (x[kept] @ W_exp[e]) * w_e

# 3. Path A zero-drop static 8-token micro-chunking (zero drops at ALL batch sizes!)
y_micro = torch.cat([run_chunk(x[s:s+8], top_idx[s:s+8], top_w[s:s+8]) for s in range(0, 16, 8)], dim=0)

print(f"Legacy bs=16 (cap=4):  dropped={dropped:2d} assignments | max_err vs exact = {(y_legacy - y_exact).abs().max().item():.4f}")
print(f"Zero-Drop micro-chunk: dropped= 0 assignments | max_err vs exact = {(y_micro - y_exact).abs().max().item():.2e}")
```

Expected CPU output:
```text
Legacy bs=16 (cap=4):  dropped=24 assignments | max_err vs exact = 2.2933
Zero-Drop micro-chunk: dropped= 0 assignments | max_err vs exact = 0.00e+00
```

---

## 2. Plastic-Below-Titans Geometry, Cosine Prefix Routing & Trust-Region Cap

Where should continual memory plug into our `16`-layer `500.80M` MoE+Wreath backbone? Think of the network as a **3-story building**:

| Floor (Layers) | What Lives Here | Path A Rule & Why |
| :---: | :--- | :--- |
| **Ground Floor (`L0–L5`)** | Locked Wreath v1.2 gears (`L1` CRT Clock $`\mathbb{Z}_4 \times \mathbb{Z}_3`$, `L2`/`L5` Swap-Box $`S_4`$) | **DO NOT TOUCH!** Perturbing hidden states entering `L1/L2/L5` risks pushing Wreath gates out of their `5%` dead-zones. |
| **Middle Floor (`L7, L9, L11, L13`)** | **`PlasticMoELoRAMemory`** (`6.58M` = `1.314%` of base): `+4` plastic SwiGLU experts + `4`-slot orthogonal O-LoRA bank | Sits strictly **above** Wreath and strictly **below** Titans so fast-weight updates in Titans can never shift the keys feeding the Plastic router! |
| **Top Floor (`L13, L14, L15`)** | **`TitansMemoryBlock`** (`2.37M` = `0.473%` of base): FP32 2-layer SwiGLU fast-weight memory updated by surprise momentum | Fast episodic scratchpad near the output logits (`8.95M` = `1.787%` combined add-on!). |

Four tiny PyTorch tricks make `PlasticMoELoRAMemory` work **autonomously with zero task IDs at test time**:

1. **Zero-Init ONLY the Final Output Matrix (`exp_w3 = 0`, `lora_B = 0`, `mem_w_down = 0`):** Keeping input projections non-zero (`lora_A` mutually orthogonal across all `4` slots!) guarantees exact **`0.0000 pp` Step-0 output diff** while giving **immediate non-zero Step-1 gradients**!
2. **Causal Running Prefix-Mean Cosine Keys (`h_sum / h_cnt`, L2-normalized):** Instead of routing each single token in isolation (which causes routing bleed across topics!), we average the hidden states seen *so far* up to token `t` (`cumsum(h) / count`), normalize to unit length, and take its cosine similarity with learned session prototypes (`slot_prototypes` vs. `core_prototype`). Even better: storing just `(h_sum[:, -1:], h_cnt[:, -1:])` makes **cached 1-token decoding match full-sequence training bit-for-bit**!
3. **Per-Slot Isolated Sigmoid Gates (`g_slots`) + O-LoRA Orthogonality:** Each session gets its own gate row and its own orthogonal subspace $`A_s`$ (`sum_{i != j} ||A_i A_j^T||_F^2`), and once a slot is consolidated, its gradients are zeroed (`old_scale = 0.0`) when future sessions learn!
4. **Smooth Residual Trust-Region Cap:** Wrapping the combined plastic residual in $`\Delta_{\text{safe}} = 1.5 \tanh(\Delta / 1.5)`$ keeps small updates linear while physically blocking any exploding residual from wrecking base logits!

Run all four tricks together on CPU right now:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

D, S, r = 16, 4, 4  # hidden width, 4 session slots, rank-4 O-LoRA
# Orthogonal A slots + EXACT zero-init B -> 0.0000 step-0 diff + live step-1 grads!
Q = torch.empty(S * r, D)
nn.init.orthogonal_(Q)
lora_A = nn.Parameter(Q.view(S, r, D))
lora_B = nn.Parameter(torch.zeros(S, D, r))
slot_protos = F.normalize(torch.randn(S, D), dim=-1)


def plastic_forward(h, prefix_state=None):
    # Causal running prefix-mean cosine key (matches cached 1-token decode bit-for-bit!)
    h_sum = h.cumsum(dim=1)
    h_cnt = torch.arange(1, h.shape[1] + 1, dtype=h.dtype).view(1, -1, 1)
    if prefix_state is not None:
        h_sum = h_sum + prefix_state[0]
        h_cnt = h_cnt + prefix_state[1]
    next_state = (h_sum[:, -1:, :].detach(), h_cnt[:, -1:, :].detach())
    h_key = F.normalize(h_sum / h_cnt, dim=-1, eps=1e-6)

    slot_probs = F.softmax(10.0 * (h_key @ slot_protos.T), dim=-1)  # [B, T, S]
    low = torch.einsum("btd,srd->btsr", h, lora_A)
    y_s = torch.einsum("btsr,sdr->btsd", low, lora_B)
    raw_delta = (y_s * slot_probs.unsqueeze(-1)).sum(dim=2)
    # Smooth trust-region cap: 1.5 * tanh(delta / 1.5) prevents residual blowup!
    delta = 1.5 * torch.tanh(raw_delta / 1.5)
    return delta, next_state


x = torch.randn(1, 5, D)
# Check 1: Exact Step-0 identity + non-zero Step-1 gradient into lora_B
d0, _ = plastic_forward(x)
loss = (d0 - 0.5).pow(2).mean()
loss.backward()
print(f"Step-0 max |delta| = {d0.abs().max().item():.1f} | Step-1 |grad(lora_B)| mean = {lora_B.grad.abs().mean().item():.4f} (LIVE!)")

# Check 2: Activate lora_B & verify full-sequence == cached 1-token decode + trust-region cap
with torch.no_grad():
    lora_B.copy_(torch.randn_like(lora_B) * 2.0)  # huge weights to test 1.5*tanh cap
    d_full, _ = plastic_forward(x)
    st, step_outs = None, []
    for t in range(x.shape[1]):
        dt, st = plastic_forward(x[:, t:t+1, :], prefix_state=st)
        step_outs.append(dt)
    d_cached = torch.cat(step_outs, dim=1)
    gram = torch.einsum("sid,tjd->stij", F.normalize(lora_A, dim=-1), F.normalize(lora_A, dim=-1))
    off_diag = (gram.pow(2) * (1.0 - torch.eye(S).view(S, S, 1, 1))).sum().item()

print(f"Full vs cached 1-token max diff = {(d_full - d_cached).abs().max().item():.2e}")
print(f"Trust-region cap max |delta|    = {d_full.abs().max().item():.4f} (strictly <= 1.5000)")
print(f"O-LoRA cross-slot overlap       = {off_diag:.2e} (mutually orthogonal subspaces!)")
```

Expected CPU output:
```text
Step-0 max |delta| = 0.0 | Step-1 |grad(lora_B)| mean = 0.0074 (LIVE!)
Full vs cached 1-token max diff = 6.56e-07
Trust-region cap max |delta|    = 1.5000 (strictly <= 1.5000)
O-LoRA cross-slot overlap       = 4.77e-13 (mutually orthogonal subspaces!)
```

---

## 3. Verifier-Gated Wake–Sleep (`O3` + Reverse-KL + `43.28 MB` Persistence) vs. `M5` Poisoning

Even with clean modular memory layers, two real-world dangers remain:
1. **Cross-session forgetting:** In `M3_plastic_experts_lora` (Wake only, no Sleep), `S1_facts` started strong at `43.75%` right after Session 1, then faded to **`8.33%`** after `S2 → S3 → S4` (`BWT = -19.68 pp`).
2. **Self-poisoning collapse:** What if a user feeds a contradictory claim (`assert a==5` when `a` is `4`), or the model trains on its own wrong generations? When we turned OFF our verification gate in **`M5_unverified_poison_control`**, `0/72` poison items were blocked—and the model **collapsed**: `S_final` plunged to **`8.34%`** (`S1 = 0.00%`, `S2 = 0.00%`), core `L1–L3` crashed **`-17.16 pp`** to **`38.76%`**, and `16-op` fell **`-5.00 pp`** to `17.50%`!

**`WakeSleepMemoryEngine` (`M4_path_a_full_wake_sleep`) stops both failure modes in three steps:**
1. **3-Tier Wake Gate (`O3` + Deterministic Verifier):** Before writing a single gradient during live use, `check_o3_and_verifier_gate` verifies that (a) prompt-only **`O3`** finds **zero logical contradiction** AND (b) either `verify_trace` proves the trace exact or the interaction is explicitly `user_verified`. In `exp11`, `M4` accepted **`576/576` (`100.0%`)** clean items and blocked **`72/72` (`100.0%`)** poison items!
2. **Offline Sleep Consolidation (`sleep_consolidate`):** Between sessions, Sleep replays **`50%` core reasoning anchors + `50%` accumulated verified episodic buffer** from all prior sessions, penalizes drift on core rows using bounded **Schulman reverse-KL** ($`e^{\Delta} - \Delta - 1`$, clipped at `max_delta = 3.0`) computed against the **exact same frozen base model with `use_memory = False`** (zero extra `500M` RAM copy → **`2.26 GB`** peak MPS VRAM!), resets Titans momentum, and rolls back automatically if `val_exam_v2` drops `> 1.5 pp`. That cut `BWT` by **`+11.34 pp`** vs. `M3` (`-8.34` vs. `-19.68 pp`) and saved `S1_facts` at **`52.08%`**!
3. **SHA-256 Bound `weights_only=True` Persistence (`43.28 MB`):** `save_memory_state` saves ONLY the `8.95M` add-on weights and privacy-clean episodic metadata (`43.28 MB` vs. `966 MB` frozen base) along with the frozen base model's SHA-256 hash—reloading with exact **`0.0000 pp`** parity (`9/9` live MPS reloads) and refusing to mount if the base checkpoint ever changes!

Test the Wake gate, bounded Schulman KL, Titans low-forgetting momentum (`alpha = 0.01`), and SHA-256 `weights_only=True` reload guard on CPU:

```python
import hashlib, io, torch

torch.manual_seed(7)


# 1. Tiny 3-tier Wake write gate (mirrors check_o3_and_verifier_gate in continual_memory.py)
def wake_write_gate(verifier_ok: bool, user_verified: bool, o3_contradiction: bool, o3_enabled: bool = True) -> bool:
    if o3_enabled and o3_contradiction:
        return False                           # O3 blocks contradictions even if user says "verified"!
    return bool(verifier_ok or user_verified)  # Must pass formal verifier OR explicit user verification


print("M4 (gate ON):  clean_fact =", wake_write_gate(False, True, False, True),
      "| poison_contradiction =", wake_write_gate(False, True, True, True))
print("M5 (gate OFF): clean_fact =", wake_write_gate(False, True, False, False),
      "| poison_contradiction =", wake_write_gate(False, True, True, False))

# 2. Bounded Schulman reverse-KL (used in Sleep against the SAME frozen base with use_memory=False)
delta_logp = torch.tensor([0.1, -0.5, 2.5, 20.0])  # raw exp(20) = 4.85e+08 explodes!
d_safe = delta_logp.clamp(-3.0, 3.0)
kl_schulman = torch.exp(d_safe) - d_safe - 1.0
print("Bounded Schulman KL (max_delta=3.0):", [round(v, 3) for v in kl_schulman.tolist()])

# 3. Titans anchored momentum update (alpha <= 0.01 keeps S1 alive through S4!)
M0 = torch.zeros(4, 4)
M, S = M0.clone(), torch.zeros(4, 4)
eta, theta, alpha = 0.80, 0.028, 0.01
for step in range(4):
    grad = torch.ones(4, 4) * (-1.0 if step == 0 else 0.0)  # surprise signal at session S1
    S = eta * S - theta * grad
    M = (1.0 - alpha) * (M - M0) + M0 + S
print(f"Titans memory mean after S1 + 3 quiet steps (alpha=0.01): {M.mean().item():.4f} (retained!)")

# 4. Lightweight weights_only=True delta save/reload bound by base SHA-256
base_weight = torch.randn(32, 32)
base_sha = hashlib.sha256(base_weight.numpy().tobytes()).hexdigest()
buf = io.BytesIO()
torch.save({"base_sha256": base_sha, "memory_M": M}, buf)
buf.seek(0)
loaded = torch.load(buf, map_location="cpu", weights_only=True)
reloaded_diff = (loaded["memory_M"] - M).abs().max().item()
tampered_sha = hashlib.sha256((base_weight + 1e-4).numpy().tobytes()).hexdigest()
print(f"weights_only=True reload diff = {reloaded_diff:.1f} | Base hash match: clean={loaded['base_sha256'] == base_sha}, tampered={loaded['base_sha256'] == tampered_sha}")
```

Expected CPU output:
```text
M4 (gate ON):  clean_fact = True | poison_contradiction = False
M5 (gate OFF): clean_fact = True | poison_contradiction = True
Bounded Schulman KL (max_delta=3.0): [0.005, 0.107, 8.682, 16.086]
Titans memory mean after S1 + 3 quiet steps (alpha=0.01): 0.0812 (retained!)
weights_only=True reload diff = 0.0 | Base hash match: clean=True, tampered=False
```

---

## 4. Brutally Honest 3-Seed Verdict (`exp11`, Seeds `42, 123, 2026`)

| Arm (`500.80M` Base) | Add-On | `S_imm` (%) | `S_final` (%) | `S1_facts` (%) | `avg(L1–L3)` (%) | `16-op` (%) | Base Drift | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `M0` Frozen (Zero-Drop) | `0` | `16.67` | `16.67` | `0.00` | `55.92` | `22.50` | **`0.0`** | Zero-drop `#268` fix gives `73.33%` `L1`, but can't learn. |
| `M1` Naive Online SGD | `500.8M` | `29.51` | `31.25` | **`0.00`** | `50.00` (`-5.92`) | `19.44` (`-3.06`) | **MUTATED** | Hits `86.11%` on `S3` idioms, but **erases `S1_facts`** & mutates base! |
| `M2` Titans Only | `2.37M` | `18.40` | `15.63` | `0.00` | **`57.90`** (**`+1.98`**) | `22.22` | **`0.0`** | Surprising **`+1.98 pp` positive forward transfer**, but low fact retention. |
| `M3` Plastic Only | `6.58M` | `30.73` | `15.97` | `8.33` | `51.23` (`-4.69`) | `20.00` | **`0.0`** | Learns fast (`S_imm = 30.7%`), then fades without Sleep (`BWT = -19.7 pp`). |
| **`M4` Full Path A** | **`8.95M`** | **`38.37`** | **`32.12`** | **`52.08`** | `52.47` (`-3.45`) | **`21.66`** | **`0.0`** | **`#1 S_imm` & `#1 S_final`**, beats `M0/M2/M3/M5` ($`p \le 0.024`$), `100%` poison block, `43.28 MB`! |
| `M5` Unverified Poison | `8.95M` | `9.72` | `8.34` | `0.00` | `38.76` (`-17.16`) | `17.50` (`-5.00`) | `0.0` | Turning off `O3`/verifier causes total continual collapse! |

**Three Honest Caveats to Remember:**
1. **`M4` vs. `M1` overall `S_final` is statistically tied (`+0.87 pp`, $`p = 0.6786`$):** `M1` permanently mutated `500.80M` weights to score `86.11%` on `S3` unseen filler idioms (`paraphrase = False`, `4–6` ops), offsetting its `0.00%` wipeout on `S1_facts`—where `M4` beat `M1` by **`+52.08 pp`** ($`p = 0.00160`$) and also beat `M1` on `16-op` by **`+2.22 pp`** ($`p = 0.01554`$) with exact **`0.0` base drift** and `43.28 MB` checkpoints.
2. **`M4` pays a real `-3.45 pp` `L1–L3` stability tax vs. zero-drop `M0` (`52.47%` vs. `55.92%`):** It still stays **`+1.73 pp` above `exp9`'s legacy `bs = 32` score (`50.74%`)**, and `16-op` stays near-intact (`21.66%`, `-0.84 pp`), but continual plasticity is not yet 100% free.
3. **Facts (`S1`) and idioms (`S3`) are far easier for `1.79%` adapters than brand-new algorithmic rules (`S2`, `S4`):** `S2_ood_induce` (`6.94%` on unseen 4-op rules) and `S4_multihop_corrections` (`30.56%`) remain modest—an open frontier for `v4.0`!

---

## Check Yourself

1. Why does `PlasticMoELoRAMemory` (`L7, L9, L11, L13`) sit strictly **above** Wreath (`L1, L2, L5`) and strictly **below** `TitansMemoryBlock` (`L13, L14, L15`)? *(Keeping both modules above `L5` leaves Wreath's `5%` dead-zone gears undisturbed; putting Plastic below Titans stops fast-weight Titans updates from shifting the prefix-mean cosine keys read by the Plastic router!)*
2. Why did `M4` beat `M3` by `+16.15 pp` on `S_final` ($`p = 0.0014`$) and `+43.75 pp` on `S1_facts` (`52.08%` vs. `8.33%`)? *(Offline Sleep replayed 50% core anchors + 50% accumulated verified episodic memories with bounded Schulman reverse-KL, slashing cross-session backward forgetting `BWT` by `+11.34 pp`!)*
3. Why did `M5_unverified_poison_control` crash `-17.16 pp` on `L1–L3` even though its `500.80M` base weights never changed? *(With the `O3`/verifier gate turned off, `72/72` contradictory and wrong-trace poison items trained the `8.95M` memory overlay to inject corrupted residuals on top of the frozen base!)*

You have now finished **all `11` hands-on study guides** from `Philosopher v1.0 → v3.5` (`exp0`–`exp11`)! Return to [00_start_here.md](00_start_here.md), read the full multi-seed tables in [../LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md), or explore the `42`-reference continual-memory & `v4.0` research brief in [../docs/v35_architecture_and_memory_research.md](../docs/v35_architecture_and_memory_research.md).
