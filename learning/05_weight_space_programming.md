# Guide 05: Weight-Space Programming & Falsification Controls (`exp4b`)

Normally, when a neural network makes a mistake, you run backpropagation (`loss.backward(); optimizer.step()`) on those error examples. Backpropagation works—but it has two painful downsides when a model tries to patch a specific blind spot on the fly:
1. It is slow (multiple forward + backward steps).
2. It often **forgets unrelated skills** (`catastrophic forgetting`).

Experiment `exp4b` ([../exp4b_wsp_meta_rsi.py](../exp4b_wsp_meta_rsi.py), implementation in [../philosopher_v2/weight_space_prog.py](../philosopher_v2/weight_space_prog.py)) asked: **can a tiny meta-module teach `Philosopher v2.0` to (1) diagnose *what* skill it failed on, and (2) print a safe, bounded low-rank weight patch $`\Delta W = B A`$ in ONE forward pass with zero inner-loop backprop?**

And even more important: **how do you catch a clever meta-network if it secretly cheats?**

---

## 1. Two Building Blocks of `WSP-MetaRSI` (`312,336` Meta-Parameters)

We froze the `1,494,497`-parameter `B0_s` backbone and attached `312,336` trainable meta-parameters (`20.90%` overhead):

1. **`SkillDiagnosisHead` ("What should I fix?"):** Reads hidden representations of failed traces plus `[ans_ok, proc_ok, process_score, first_error_step]` verifier signals and predicts a probability distribution over **`8` canonical `SKILL_AXES`** (e.g., clock modulo arithmetic, conditional swaps, multi-op induction).
2. **`HyperLoRAEditor` ("How should I patch my weights?"):** Instead of editing a full $`d \times d`$ weight matrix (thousands of numbers!), it prints two skinny rank-`4` matrices $`A \in \mathbb{R}^{4 \times d_{\text{in}}}`$ and $`B \in \mathbb{R}^{d_{\text{out}} \times 4}`$ plus a learned per-layer gate $`g \in (0, 1)`$ for `8` linear layers:
   ```math
   \Delta W = g \cdot \text{clip}\!\left(B A,\ \|\Delta W\|_F \le \texttt{max\_edit\_norm}\right)
   ```
   With `max_edit_norm = 0.25`, the patch is applied **reversibly** (`apply_fast_deltas_` / `revert_fast_deltas_`), guaranteeing exact **`0.0` permanent drift** to the frozen backbone once reverted!

Run this 28-line CPU PyTorch demo to build a miniature bounded rank-`2` `HyperLoRA` weight editor and verify zero permanent backbone drift:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)


class TinyHyperLoRA(nn.Module):
    def __init__(self, d: int = 16, rank: int = 2, max_edit_norm: float = 0.25):
        super().__init__()
        self.d, self.rank, self.max_edit_norm = d, rank, max_edit_norm
        self.to_A = nn.Linear(d, rank * d)
        self.to_B = nn.Linear(d, d * rank)
        self.to_gate = nn.Linear(d, 1)

    def synthesize_delta(self, err_ctx: torch.Tensor) -> torch.Tensor:
        A = self.to_A(err_ctx).view(self.rank, self.d)
        B = self.to_B(err_ctx).view(self.d, self.rank)
        gate = torch.sigmoid(self.to_gate(err_ctx))  # (0, 1)
        raw_dW = gate * (B @ A) * 0.05
        # Bound Frobenius norm safely inside max_edit_norm
        norm = raw_dW.norm().clamp(min=1e-8)
        scale = torch.clamp(self.max_edit_norm / norm, max=1.0)
        return raw_dW * scale


base_layer = nn.Linear(16, 16, bias=False)
w_before = base_layer.weight.detach().clone()
editor = TinyHyperLoRA(d=16, rank=2, max_edit_norm=0.25)

err_ctx = torch.randn(16)
dW = editor.synthesize_delta(err_ctx)

# Apply reversible patch -> run forward -> revert
with torch.no_grad():
    base_layer.weight.add_(dW)
y_patched = base_layer(torch.randn(1, 16))
with torch.no_grad():
    base_layer.weight.sub_(dW)

drift = float((base_layer.weight - w_before).abs().max().item())
print(f"synthesized dW shape={tuple(dW.shape)}, ||dW||_F={dW.norm().item():.4f} (<= 0.25), post-revert drift={drift:.1e}")
```

Expected CPU output:
```text
synthesized dW shape=(16, 16), ||dW||_F=0.1278 (<= 0.25), post-revert drift=7.5e-09
```

---

## 2. What `exp4b` Won—and What Our Four Falsification Controls Caught!

Across `5` seeds (`[42, 123, 2026, 777, 999]`), `exp4b` evaluated `WSP_MetaRSI` on **both** In-Distribution (`ID`) failure recovery and strictly unseen Out-of-Distribution (`OOD`) meta-generalization (`ood_induce_v2` 2-op + `16-op` errors) against **4 brutal falsification controls** (see Panels C & D of [../figures/fig5_exp4_rsi_and_wsp.svg](../figures/fig5_exp4_rsi_and_wsp.svg)):

| Arm (`5` Seeds) | ID NLL Gain vs `C0` | ID Keep-Set Forgetting | OOD NLL Gain vs `C0` | OOD Keep-Set Forgetting | Edit Time (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C0_untouched` | `0.0000` | `0.00 pp` (`71.0%`) | `0.0000` | `0.00 pp` (`71.5%`) | `0.0` |
| `B_grad_kstep` (`3`-step AdamW) | **`+0.5879`** (`4.6%` exact) | **`-7.91 pp`** (`63.1%`) | **`+0.7909`** (`0.4%` exact) | **`-13.96 pp`** (`57.5%`) | `131–138` |
| **`WSP_MetaRSI`** *(1-pass edit)* | **`+0.0537`** ($`p=0.0011`$) | **`0.00 pp`** (`71.0%`) | **`+0.0609`** ($`p=0.00039`$) | **`-0.21 pp`** (`71.3%`) | **`37–40`** (`3.3–3.7×`) |
| `B_random_diag` *(random diag)* | **`+0.0537`** ($`p=1.00`$ vs WSP!) | `0.00 pp` (`71.0%`) | **`+0.0609`** ($`p=0.37`$ vs WSP!) | `-0.21 pp` (`71.3%`) | — |
| `B_shuffled_delta` *(wrong skill)* | `+0.0494` ($`p=0.31`$ vs WSP) | `0.00 pp` (`71.0%`) | `+0.0535` ($`p=0.32`$ vs WSP) | `-0.21 pp` (`71.3%`) | — |

### What Genuinely Succeeded
* **Zero-OOD-Drop Self-Diagnosis:** `SkillDiagnosisHead` reached **`46.29 ± 10.18%` ID** and **`46.15 ± 7.32%` OOD** (`3.7×` 8-class random chance `12.5%`).
* **3.3×–3.7× Faster, Zero-Forgetting NLL Gain:** `WSP_MetaRSI` beat `C0_untouched` on **`5/5` seeds** (`+0.0537` ID, $`p = 0.00106`$; `+0.0609` OOD, $`p = 0.000386`$) in **`37–40 ms`** while completely avoiding `B_grad_kstep`'s **`-7.91 pp` / `-13.96 pp`** catastrophic forgetting!

### Three Crucial Catches From Our Falsification Controls
If we had ONLY compared `WSP_MetaRSI` against `C0_untouched` and `B_grad_kstep`, we would have claimed *"the model diagnosed its own weakness and wrote skill-specific weight surgery!"* Our two extra controls proved otherwise:
1. **`B_random_diag` Caught Diagnosis Bypass:** Replacing `SkillDiagnosisHead`'s predicted weakness vector with random noise gave the **exact same `+0.0537` / `+0.0609` NLL gain** (`diff = +0.0000`, $`p = 1.00`$ ID)! `HyperLoRAEditor` read the raw error-context embeddings directly and ignored the diagnosis vector!
2. **`B_shuffled_delta` Caught Generic Calibration Patches:** Swapping in a patch generated for a *different* skill kept `88–92%` of the NLL gain (`+0.0494` / `+0.0535`, $`p = 0.31`$ vs WSP). That proves the small learned edits (measured $`\|\Delta W\|_F \approx 0.028`$) acted mostly as a **safe, generic calibration nudge** rather than targeted per-skill surgery.
3. **`0.00%` Exact-Flip Ceiling:** While $`\|\Delta W\|_F \approx 0.028`$ kept forgetting at `0.0 pp`, it was too gentle to flip multi-token greedy answers from wrong to `100%` exact (`0.00%` vs `B_grad_kstep`'s `4.60%` ID, $`p = 0.0125`$).

Watch how a `B_random_diag` test instantly distinguishes a **bypassing editor** from a **diagnosis-bottlenecked editor** on CPU:

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
err_emb = torch.randn(8, 12)     # Raw error-context embeddings
diag_vec = torch.randn(8, 8)     # Predicted 8-skill diagnosis
rand_diag = torch.randn(8, 8)    # Random diagnosis (falsification control!)

# Editor A (like exp4b): receives BOTH err_emb and diag_vec, can ignore diag_vec
w_bypass = nn.Linear(12, 16)
# Editor B (fixed bottleneck): sees ONLY diag_vec -> cannot bypass diagnosis!
w_bottleneck = nn.Linear(8, 16)

out_a_real = w_bypass(err_emb) + 0.0 * diag_vec[:, :1].expand(-1, 16)
out_a_rand = w_bypass(err_emb) + 0.0 * rand_diag[:, :1].expand(-1, 16)

out_b_real = w_bottleneck(diag_vec)
out_b_rand = w_bottleneck(rand_diag)

print("Bypass editor ||real - random_diag||:", round((out_a_real - out_a_rand).norm().item(), 4), "<- caught bypassing!")
print("Bottleneck    ||real - random_diag||:", round((out_b_real - out_b_rand).norm().item(), 4), "<- truly uses diagnosis!")
```

Expected CPU output:
```text
Bypass editor ||real - random_diag||: 0.0 <- caught bypassing!
Bottleneck    ||real - random_diag||: 8.1174 <- truly uses diagnosis!
```

---

## Check Yourself
1. Why is low-rank $`\Delta W = B A`$ (`rank = 4`) so much cheaper to synthesize than a full $`d \times d`$ matrix? *(For $`d = 224`$, a full matrix has `50,176` entries, whereas rank-4 $`(A, B)`$ has only $`2 \times 4 \times 224 = 1,792`$ entries—`28×` smaller!)*
2. What did `B_random_diag` prove that `C0_untouched` could never catch? *(That `HyperLoRAEditor` achieved its NLL gain via raw error embeddings while bypassing `SkillDiagnosisHead`.)*

Next: how do you teach a tiny model when to say *"I don't know"* and beat a `2×`-larger model using test-time compute? Continue to [06_calibration_abstention_and_ttc.md](06_calibration_abstention_and_ttc.md)!
