# Start Here: From 5-Line PyTorch to `Philosopher v5.0`

If you know Python `for` loops, `%` modulo, `def`/`if`, `[B, L, d]` tensor shapes, `nn.Linear`, `torch.sigmoid`, `.clamp()`, and the 5-line PyTorch training loop, you already have every building block needed to understand `Philosopher v1.0 → v5.0`.

These study guides explain every real finding from this project—including the bugs we caught, the ideas that won, and the ideas that failed—using short PyTorch scripts you can run on any CPU in under one second.

---

## Study Roadmap

| Guide | Topic & Experiment | What You Will Build & Test | Link |
| :---: | :--- | :--- | :--- |
| **00** | **Start Here** | Toolkit glossary, repo map, and a runnable 20-line PyTorch sanity check | *(you are here)* |
| **01** | **Catching Fake Thinking** (`exp0`) | Jacobian sequence-mixing tests, causal `<think>` ablations, and catching `max(len)` reward hacking | [01_catching_fake_thinking.md](01_catching_fake_thinking.md) |
| **02** | **Weight Sharing & Muon** (`exp1`, `exp2`) | Looped `2x4` vs unshared `4L`, atomic tokenizers, dense probes, Newton-Schulz Muon, and why Goldilocks SFT was null | [02_weight_sharing_and_muon.md](02_weight_sharing_and_muon.md) |
| **03** | **Wreath `v1.2` & Diffusion vs. AR** (`exp3`) | Prime-Power CRT $`\mathbb{Z}_4 \times \mathbb{Z}_3`$ clocks, unsigned Householder swap-boxes, why naive looping broke Wreath, and why AR made `<think>` causal | [03_wreath_v12_and_diffusion_vs_ar.md](03_wreath_v12_and_diffusion_vs_ar.md) |
| **04** | **Genuine RSI & GRPO/SimPO** (`exp4`, `exp4c`) | Why `C0_fixed_data` catches fake RSI, RLOO + Schulman KL, SimPO, replay anti-collapse, and `v1.0` vs `v2.0` curated traces | [04_genuine_rsi_and_grpo.md](04_genuine_rsi_and_grpo.md) |
| **05** | **Weight-Space Programming** (`exp4b`) | `SkillDiagnosisHead`, bounded `HyperLoRAEditor` (`ΔW = B @ A`), zero-forgetting edits, and `B_random_diag` falsification controls | [05_weight_space_programming.md](05_weight_space_programming.md) |
| **06** | **Calibration, Abstention & Test-Time Compute** (`exp5`) | AUROC vs ECE, temperature scaling (`0.0` drift), why `<ans>`-copy broke `U1_min_ans`, and how `1.5M self_verify@K` beat `3.0M @ K=1` | [06_calibration_abstention_and_ttc.md](06_calibration_abstention_and_ttc.md) |
| **07** | **Scaling `10M–50M` & Saturated RSI** (`exp6`) | `1.5M→50M` scaling laws & `tok/param`, `BF16` + gradient accumulation memory math, saturated `B0` vs frontier discovery volume, and `12M` reliability (`0.937` AUROC / `0.134` ECE) | [07_scaling_10m_50m_and_saturated_rsi.md](07_scaling_10m_50m_and_saturated_rsi.md) |
| **08** | **Targeted WSP v2.0 & Formal Ontology** (`exp8`, `exp10`) | `ContrastiveSkillHyperLoRA` (`M=8` skill-basis bank, `16/16` NLL wins, `75×–78×` less forgetting), why `O1` hit GOFAI brittleness while `O2` Skill-DAG RSI & `O3` consistency (`0.974` AUROC) won `5/5` | [08_targeted_wsp_v2_and_ontology.md](08_targeted_wsp_v2_and_ontology.md) |
| **09** | **Stepping-Stone Genuine RSI & Native Abstention** (`exp7`) | `90.2` discoveries/sess (`18×` `exp6`) solving Unsolved #1 `5/5`, safe bounded KL & replay-only KL (`+9.3 pp` `L2` gain!), and why `attn_window=24` created `12M`'s `~50%` abstention ceiling | [09_genuine_stepping_stone_rsi_and_abstention.md](09_genuine_stepping_stone_rsi_and_abstention.md) |
| **10** | **Training `500M` on a 24 GB Mac** (`exp9`) | Pure `BF16` + single-buffer `BF16-Muon` bitwise stochastic rounding (`5.24–7.14 GB` VRAM), `65M→503M` Net2Net upcycling (`55%/53%` `16-op`, `3%/2%` `64-op`), Sparse MoE `bs<=8` zero-drop congestion, `O3` `1.67%` hallucination, and `curated_verifiable` forensic wall | [10_training_500m_on_24gb_mac.md](10_training_500m_on_24gb_mac.md) |
| **11** | **Path A Continual Memory on `500M` MoE** (`exp11`, `v3.5`) | Zero-drop MoE micro-chunking (`45.6/66.7% → 73.3%`), Plastic-below-Titans geometry (`8.95M` above Wreath `L1/2/5`), cosine prefix-mean prototype routing + `1.5*tanh` cap, `O3`/verifier-gated Wake–Sleep (`43.28 MB`, `0.0` drift, `100%` poison block) vs. `M5` collapse | [11_path_a_continual_memory_on_500m_moe.md](11_path_a_continual_memory_on_500m_moe.md) |
| **12** | **`v4.0` Huginn, DeltaProduct, Aux-Free MoE & MTP** (`exp12`) | Prelude-Firewalled Huginn depth (`R1→R2 +6.67 pp`), DeltaProduct rank-2 Householder WY stability, Aux-Loss-Free MoE (`E = 24`), per-row Dynamic YaRN (`s = 1.0` guard), and ReplaySSM lossless MTP `D = 2` + PromptLookup (`1.3486×` `B = 1` MPS speedup) | [12_v4_huginn_deltaproduct_auxfree_mtp.md](12_v4_huginn_deltaproduct_auxfree_mtp.md) |
| **13** | **`v4.0` RSI, AlphaEdit, Evolution, Tools & Rust** (`exp13`–`exp16`) | One-sided AlphaEdit $`P_\perp`$ vs. `BiOrtho` (`0.000000` FP32 / `23.7×` lower BF16 leak), Bounded DFT + Search-R1 `<obs>` masking, zero-shock Architecture Evolution (`gen_0 → gen_1`), AST/SSRF/citation guards, 3-stage cascaded abstention (`0.0%` hallucination), and Rust's borrow checker as an RSI gate | [13_v4_rsi_alphaedit_evo_tools_rust.md](13_v4_rsi_alphaedit_evo_tools_rust.md) |
| **14** | **`v5.0` `950.60M` Engram, KDA, Hyper-WSP & H100** (`exp17`) | DeepSeek `Engram` `O(1)` prime-hash memory, `MIRAS-Yaad` Huber LMM, `KDA` diagonal decay, `Gated Attn` + `Block AttnRes`, `NorMuon` `RMS(O_t)` calibration fix, **FP32 Factor-Space `V5HyperAlphaEditWSP`** (`62.50%` vs `12.50%`, `<= 1.60e-8` leak = `1.56M×` < `exp16B`), `GSPO-Dr` + live `rustc` `AZR` RLVR, and Colab H100 → MacBook deployment | [14_v5_950m_engram_kda_hyper_wsp_h100.md](14_v5_950m_engram_kda_hyper_wsp_h100.md) |
| **Log** | **Full Research Lab Notebook** | Every multi-seed table (`mean ± std [min, max]`), paired $`t/p`$ test, executive synthesis, and negative result (`exp0`–`exp17`) | [../LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md) |

---

## Glossary Bridge: Your 7 Primitives → `philosopher_v2/`

| What You Already Know | How `Philosopher v2.0` Uses It | Where to Read the Real Code |
| :--- | :--- | :--- |
| `[B, L, d]` tensor | `B` = batch of puzzles, `L` = token sequence length, `d` = hidden width (e.g., `d_model = 224` in `exp1`'s winning `1.5M_looped_2x4`) | [../philosopher_v2/models.py](../philosopher_v2/models.py) (`PhilosopherV2Model`) |
| `nn.Linear(in_f, out_f)` | Projects token vectors into queries/keys/values, SwiGLU gates, and Householder mirror normals | [../philosopher_v2/blocks.py](../philosopher_v2/blocks.py) (`SwiGLU`, `CausalAttentionBlock`) |
| `for` loop | Runs recursive depth (`for rep in range(loop_repeats)`), steps through tokens in state scans, and runs 5 Newton-Schulz iterations in Muon | [../philosopher_v2/optimizers.py](../philosopher_v2/optimizers.py), [../philosopher_v2/wreath_gears.py](../philosopher_v2/wreath_gears.py) |
| `%` modulo | Tracks `12`-hour clocks (`(clk + dt) % 12`) and `mod 8` array updates; inside Wreath, 2D rotations replace `% 12` with cliff-free geometry | [../philosopher_v2/wreath_gears.py](../philosopher_v2/wreath_gears.py) (`WreathV2Layer`) |
| `def` / `if` | Deterministic sandbox verification of `<think>` and `<ans>` (zero `eval()`/`exec()`), plus adaptive lock schedules | [../philosopher_v2/process_verifier.py](../philosopher_v2/process_verifier.py) (`verify_trace`) |
| `torch.sigmoid(x)` | Squashes raw logits into `(0, 1)` for memory write gates (`beta`), retention gates (`alpha`), and SwiGLU gating (`x * sigmoid(x)`) | [../philosopher_v2/wreath_gears.py](../philosopher_v2/wreath_gears.py) (`apply_deadzone_gate`) |
| `.clamp(0.0, 1.0)` | Turns leaky sigmoid tails (`< 0.05` or `> 0.95`) into exact `0.0` / `1.0` flat shelves so filler words cannot erode memory | [../philosopher_v2/wreath_gears.py](../philosopher_v2/wreath_gears.py) (`apply_alpha_gate`) |
| 5-line training loop | `opt.zero_grad() → out = model(x) → loss → loss.backward() → opt.step()` (with Muon on 2D matrices and AdamW on 1D params) | [../exp2_token_efficiency.py](../exp2_token_efficiency.py), [../exp3_wreath_and_decoding.py](../exp3_wreath_and_decoding.py) |

---

## How to Read the Experiments Like a Scientist

Every result in [../LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md) follows four strict rules:

1. **Always check multi-seed error bars (`mean ± std [min, max]`):** A single lucky seed can look like a breakthrough. Headline experiments run `5` seeds (`[42, 123, 777, 999, 2026]`) and compute paired $`t`$ and $`p`$ values across the exact same seeds.
2. **Always check causal ablations on the exact same checkpoint:** Printing a pretty `<think>` block proves nothing. In Guide 01 and Guide 03, you will test whether corrupting `<think>` actually changes `<ans>`.
3. **Never leak exam answers into training data:** Every training run calls `audit_zero_leakage` against `vault/fixed_exam.json` and `ood_induce_v2` before training starts.
4. **Report negative and null results openly:** In this repo, `3.0M` models under-trained at `1.0M` tokens (`exp1`), Goldilocks SFT sampling was statistically null (`p = 0.407`, `exp2`), Semi-AR diffusion kept `<think>` epiphenomenal (`exp3`), and naive Wreath looping dropped accuracy by `-9.34 pp` (`exp3`). Every failure teaches a rule you would miss if you only read winners.

---

## Warm-Up Snippet: Dead-Zone Gate + 5-Line Loop on CPU

Run this snippet from the repo root (`python3 -c "..."` or paste into a scratch file). It uses every primitive in your toolkit to show how `.clamp()` turns a leaky `sigmoid` write gate into an exact `0.0` silence shelf on filler tokens:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def deadzone_gate(raw_u: torch.Tensor, zone: float = 0.05) -> torch.Tensor:
    b = torch.sigmoid(raw_u)
    return torch.clamp((b - zone) / (1.0 - 2.0 * zone), 0.0, 1.0)


# Tiny [B, L, d] block predicting a mod-4 parity target
emb = nn.Embedding(8, 16)
to_gate = nn.Linear(16, 1)
head = nn.Linear(16, 4)
opt = torch.optim.AdamW(list(emb.parameters()) + list(to_gate.parameters()) + list(head.parameters()), lr=1e-2)

x_ids = torch.tensor([[1, 0, 2, 0, 3, 0], [2, 0, 1, 0, 1, 0]])  # [B=2, L=6]
target = x_ids.sum(dim=1) % 4                                  # [2]

# Compare raw sigmoid vs dead-zone on a strong "ignore filler" logit (-3.5)
raw_logit = torch.tensor([-3.5, 0.0, 3.5])
print("raw sigmoid:  ", [round(v, 4) for v in torch.sigmoid(raw_logit).tolist()])
print("deadzone 5%:  ", [round(v, 4) for v in deadzone_gate(raw_logit).tolist()])

# Classic 5-line PyTorch training step
opt.zero_grad()
h = emb(x_ids)                                                 # [2, 6, 16]
beta = deadzone_gate(to_gate(h))                               # [2, 6, 1]
pooled = (h * beta).sum(dim=1)                                 # [2, 16]
loss = F.cross_entropy(head(pooled), target)
loss.backward()
opt.step()
print("step loss:    ", round(float(loss.item()), 4))
```

Expected CPU output:
```text
raw sigmoid:   [0.0293, 0.5, 0.9707]
deadzone 5%:   [0.0, 0.5, 1.0]
step loss:     2.729
```

Notice how `sigmoid(-3.5) = 0.0293` leaks a ~3% write on every filler word, while `deadzone_gate` clamps it to exact **`0.0`**!

Ready to see how we exposed seven real bugs inside `Philosopher v1.0`? Continue to [01_catching_fake_thinking.md](01_catching_fake_thinking.md).
