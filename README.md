# Philosopher (`v1.0 → v3.0`): From `1.52M` Forensic Audit to `500M` Reasoning, Genuine RSI, WSP v2 & Neuro-Symbolic Ontology on a 24 GB Laptop

**An open, end-to-end, rigorously falsified research codebase exploring how far compact-to-`500M` from-scratch PyTorch reasoning models can go on a single 24 GB Apple Silicon laptop—complete with multi-seed statistical tests (`exp0`–`exp10`), `12` Chrome-verified vector figures, `11` beginner-friendly PyTorch study guides, and `61/61` automated verification tests.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release: v3.0](https://img.shields.io/badge/Release-Philosopher%20v3.0-blueviolet.svg)](LAB_NOTEBOOK.md)
[![Scale: 0.5M–503.18M](https://img.shields.io/badge/Scale-0.5M%20to%20503.18M%20%2824GB%20Mac%29-orange.svg)](#500m-flagship-checkpoints-hugging-face)
[![Tests: 61/61 Passing](https://img.shields.io/badge/Pytest-61%2F61%20Passing%20%28CPU%2BMPS%29-brightgreen.svg)](results/verification_summary.json)
[![Hugging Face: Weights](https://img.shields.io/badge/Hugging%20Face-Manageriii%2Fphilosopher--micro--rsi-yellow.svg)](https://huggingface.co/Manageriii/philosopher-micro-rsi)

> **Honest Scope (Zero Hype):** Philosopher is **not** a general-purpose chat LLM trained on web trillions. It is an open, fully reproducible from-scratch reasoning & recursive self-improvement (RSI) research suite built on a single 24 GB M4 Pro laptop (`0.5M → 503.18M` parameters) under strict deterministic verification, zero-leakage audits, multi-seed paired `t`-tests, and explicit reporting of every null result, capacity wall, and architectural failure. See [Manageriii/wreath-deltanet](https://github.com/Manageriii/wreath-deltanet) for the companion algebraic proofs and `682×` state-tracking extrapolation suite.

<p align="center">
  <img src="figures/fig12_exp9_scale_500m_v3.svg" alt="Philosopher v3.0 500M Laptop Scaling Summary (exp9)" width="100%" />
</p>

---

## Release Highlights (`v1.0 → v3.0`)

Every headline number below is programmatically verified against [results/verification_summary.json](results/verification_summary.json) and [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) with **`0.0000 pp`** live checkpoint reload parity (`weights_only=True`) and **`0.0`** frozen-backbone drift across `36` calibrated/post-trained checkpoints:

1. **Real `500M` Training on a 24 GB Laptop (`exp9`):** Using pure `BF16` weights + single-buffer `BF16MuonAdamW` (bitwise IEEE-754 stochastic rounding) + per-block gradient checkpointing + Full Causal RoPE (`attn_window = None`) + `V = 4096` `superbpe_op_atomic_v3`, we trained two contrasting `500M` models locally in **`5.24–7.14 GB` MPS driver VRAM**:
   * **`v3_500m_dense` (`503.18M` dense, Net2Net upcycled from `65.32M` seed):** `7.14 GB` MPS driver VRAM (`2.96 GB` active, `1.63 GB` RSS); **`72.22%` avg `L1–L3`** (`78.89 / 74.44 / 63.33%`, `n = 1`); smashed all-time long-horizon extrapolation records (**`py_16op = 55.0%`**, **`story_16op = 53.0%`**, **`py_32op = 12.0%`**, **`story_32op = 16.0%`**, **`py_64op = 3.0%` / `story_64op = 2.0%`**); **`-75.00 pp`** causal `<think>`; exact **`0.00 pp`** `FP8 E4M3` quantization drop (`n = 60`).
   * **`v3_500m_moe_wreath` (`500.80M` total / `82.42M` active, `16` experts top-2 + Wreath v1.2):** **`5.24 GB`** MPS driver VRAM (`2.92 GB` active, `1.87 GB` RSS — *less VRAM than `exp6` `50M`'s `6.92 GB`!*); **`0/256` dead experts** (`min_load = 0.02908`, `CV = 0.1972`, `norm_entropy = 0.9918`, train/health `drop_rate = 0.0`); Wreath v1.2 gears **`100%` locked** (`swap_neg = 0.0`, `crt_valley = 0.02019`); `50.74%` avg at logged `bs = 32` (`66.67 / 46.67 / 38.89%`), `58.33%` `unseen_fillers`, `90.83%` JSON validity / `35.00%` schema match; independent reload audit also discovered that zero-drop cached decoding at **`bs <= 8`** jumps `L1` to **`73.33%`** (`+6.66 pp` over `bs = 32` congestion).
   * **`philosopher_v3_500m_flagship` (`503.18M` calibrated abstention checkpoint):** Full `attn_window = None` more than doubled native `induce:` contradiction abstention (`9.0%` on `12M` `attn_window = 24` → **`20.0%`** on `500M`; `30.0%` overall), and zero-simulator `O3` overlay slashed contradiction hallucination to **`1.67%`** with **`0.00 pp`** added false-abstention on `TrueAssertSpec` (`33.33% → 33.33%`) and **`0.0`** frozen-`U2` drift *(see honest `-17.77 pp` procedural forgetting caveat below)*.
2. **Genuine Recursive Self-Improvement Solved Twice (`5/5` Seeds, `p < 0.05`):**
   * **`exp7` Part 7A (`12M` saturated `B0_sat`, `512` matched steps):** Stepping-stone rungs + hindsight prefix/residual chaining harvested **`90.23 ± 4.65`** novel beyond-L1 discoveries/session (`~18×` `exp6`). `R1_stepping_stone_sft` rigorously beat step-matched `C0_fixed_data` on **`5/5` seeds** on both `mean(L1..L3)` (**`+1.85 pp`**, `41.85%` vs `40.00%`, `t = +2.84`, `p = 0.04688`) and beyond-L1 `mean(L2..L3)` (**`+3.45 pp`**, `16.23%` vs `12.78%`, `t = +3.12`, `p = 0.03539`).
   * **`exp10` Part 10B (`1.4M`, `480` matched steps, `4,608` matched rollouts):** `O2_OntologySkillDAG_RSI` beat **both** `C0_fixed_data` (**`+1.78 pp`**, `24.22%` vs `22.44%`, `t = +4.95`, `p = 0.00776`, `5/5`) and unguided `A2_unguided_goldilocks` (**`+1.55 pp`**, `24.22%` vs `22.67%`, `t = +7.20`, `p = 0.00197`, `5/5`).
3. **Targeted Weight-Space Programming v2.0 (`16/16` Falsification Controls Passed, `exp8`):**
   * `ContrastiveSkillHyperLoRA` (`M = 8` skill-basis bank, zero gold traces at synthesis time, `||ΔW||_F <= 1.25`) passed **all `16/16` paired 5-seed Target NLL falsification controls** (`5/5` wins, `p <= 0.0107`) beating `C0`, `B_random_diag`, `B_shuffled_delta`, AND gold-oracle `B_grad_kstep` across `1.5M` & `12M` ID and OOD (`+0.3228` to `+1.0584` NLL gain).
   * Delivered real `5/5`-seed ID greedy flips (`3.27%` at `1.5M`, `p = 0.0209`; **`4.00%`** at `12M`, `p = 0.0057`), `1.67–1.78×` lower latency than 3-step AdamW, **`75.6×–78.1×` less `12M` keep-set forgetting** (`-0.42` vs `-31.46 pp` ID, `p = 0.0025`; `-0.62` vs `-48.75 pp` OOD, `p = 0.0034`), and exact **`0.0` permanent backbone drift**.
4. **Formal Ontology Research & 5-Seed Neuro-Symbolic Ablations (`exp10`, [docs/ontology_research_brief.md](docs/ontology_research_brief.md)):**
   * **`O1` (Soft Input Sort Bottleneck):** Honest statistical **null** (`-0.30 pp`, `p = 0.8505`) with a GOFAI schema-boundary warning on `unseen_fillers` (`-2.66 pp`, `p = 0.121`; disabling `O1` recovered `unseen_fillers`).
   * **`O2` (Prerequisite Skill-DAG RSI):** Rigorous **`5/5` win** over both `C0` and `A2`.
   * **`O3` (Prompt-Only Ontological Consistency Gate, zero simulator, `0.0` drift):** Massive **`5/5` jump** from random-chance statistical baselines (`U2 0.558` / `U3 0.515` / `O3_neural 0.567`) to `O3_hybrid` **`0.949` AUROC** (`p <= 0.00046`, F1 `80.4%`) and `O3_symbolic_only` **`0.974` AUROC** (**`87.6%` F1**, **`1.0%` hallucination at `cov80`**, **`0.0%` paraphrase FP**).
5. **Complete Verification, Visuals & Education Suite:**
   * **`61/61` pytest tests passing** across `19` test modules (`CPU + MPS`, zero PII/home paths, zero `eval()`/`exec()` in verifiers, strict finite JSONs).
   * **`12` Chrome-headless-verified vector SVGs** ([figures/](figures/), `1,344` text nodes audited: **`0` text overlaps, `0` clipped labels**).
   * **`11` beginner-friendly PyTorch study guides** ([learning/00_start_here.md](learning/00_start_here.md) through [learning/10_training_500m_on_24gb_mac.md](learning/10_training_500m_on_24gb_mac.md)), with **`27/27` runnable CPU code snippets** verified byte-exact.

---

## Complete Experiment Arc (`exp0`–`exp10`)

Full multi-seed tables (`mean ± std [min, max]`), paired `t`/`p` statistics, and raw negative results are documented in [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) (Sections 0–13) and backed by raw JSON artifacts in [results/](results/).

| Exp | Phase & Script | Verified Core Finding | Honest Caveat / Negative Result | Artifact & Figure |
| :---: | :--- | :--- | :--- | :--- |
| **`v1.0` / `exp0`** | Phase 0 Forensic Audit ([exp0_audit.py](exp0_audit.py)) | Pinpointed all `7` root defects in `v1.0` `checkpoints/brain.pt` (`0.000000 pp` reproduction): `0.0` cross-token Jacobian in L1–19, `97.73%` dead `h_deep` gradient, `35.31%` (`220/623`) reward-hacked `<think>`, `0.00 pp` Pass 1–3 `<think>` causal drop, unlocked Swap-Box (`-27.78 pp` forced snap), `28.12%` `L3 induce:` ambiguity, Bug #6 rollback desync, Bug #7 `prose_mode` batch mismatch (`-4.46 pp`). | `v1.0`'s ceiling (`40.0 / 14.4 / 3.3%`) was architectural, not just training bugs (`exp4c` proved fixing the RSI loop externally still failed to beat `v1.0` fixed-data control). | [exp0 JSON](results/exp0_baseline_audit.json) · [Fig 1](figures/fig1_phase0_v1_audit.svg) |
| **`exp1`** | Param Efficiency & Looped Depth ([exp1_param_efficiency.py](exp1_param_efficiency.py), `69` runs) | Dense SwiGLU (`V4`) beat `V0` by `+2.71 pp`. `1.5M_looped_2x4` hit **`15.48 ± 0.31%`** avg (`L2 = 12.22%`, `9.2×` unshared; `+7.63 pp` vs `3.0M_unshared`, `p = 0.000044`, `5/5`); `0.5M_looped_2x6` hit `23.32` cap/1M (`9.0×` `3.0M_unshared`); `0.00 pp` `FP8 E4M3` loss. | `3.0M_unshared` severely under-trained at `1.00M` tokens (`7.85% < 15.48%`). | [exp1 JSON](results/exp1_param_efficiency.json) · [Fig 2](figures/fig2_exp1_param_efficiency.svg) |
| **`exp2`** | Token Efficiency ([exp2_token_efficiency.py](exp2_token_efficiency.py), `70` runs) | `superbpe_op_atomic` **`+7.48 pp`** vs plain BPE (`p = 0.00363`, `5/5`); dense intermediate state probes **`+6.52 pp`** vs `<think>+<ans>` (`p = 0.000477`, `5/5`); **Muon `+6.44 pp`** vs AdamW (`p = 0.00420`, `5/5`; `2.76×` at `500K` tok). | Offline SFT Goldilocks vs uniform was statistically **null** (`+1.04 pp`, `p = 0.4068`, `3/5`); byte-level collapsed to `0.00%`. | [exp2 JSON](results/exp2_token_efficiency.json) · [Fig 3](figures/fig3_exp2_token_efficiency.svg) |
| **`exp3`** | Wreath v1.2 & Decoding ([exp3_wreath_and_decoding.py](exp3_wreath_and_decoding.py), `40` runs) | AR decoding made `<think>` causally load-bearing (`+14.0` to `+28.0 pp` `L2` drop) vs epiphenomenal parallel (`M4: +0.67 pp`) & semi-AR (`M5: -0.22 pp`) diffusion (`p <= 0.0007`, `5/5`). Unsigned Householder Swap-Box locked `35/35`; `M6_ar_wreath_v12_crt` led `L3` (`13.56%`) & `16-op` (`+4.60 pp`, `p = 0.0280`, `5/5`). | Naive Wreath looping (`M2b`) dropped **`-9.34 pp`** (`p = 0.0341`, `5/5`); AR Wreath was `4.5×–6×` slower than plain AR DeltaNet (`52–77` vs `12.74 ms/p`). | [exp3 JSON](results/exp3_wreath_and_decoding.json) · [Fig 4](figures/fig4_exp3_wreath_and_decoding.svg) |
| **`exp4` / `4b` / `4c`** | `1.5M` RSI, WSP v1 & Curated ([exp4](exp4_rsi_showdown.py), [exp4b](exp4b_wsp_meta_rsi.py), [exp4c](exp4c_v1_vs_v2_curated_rsi.py)) | KL + Goldilocks/RLOO/SimPO (`A2–A4`) eliminated rollbacks (`0/40` vs `23–27/40`) & lifted `<think>` faithfulness (`88.9% → 96.3–96.6%`). `v2.0` beat bug-fixed `v1.0` rigorously (`L1 +10.89 pp`, `p = 0.0116`, `5/5`). | `0/5` `1.5M` RSI arms beat step-matched `C0_fixed_data`; WSP v1 **failed** `B_random_diag` (`p = 1.00`) & `B_shuffled_delta` (`p = 0.309`) with `0.00%` flips; `curated_verifiable_strict = 0.00%`. | [exp4](results/exp4_rsi_showdown.json) · [exp4b](results/exp4b_wsp_meta_rsi.json) · [exp4c](results/exp4c_v1_vs_v2_curated_rsi.json) · [Fig 5](figures/fig5_exp4_rsi_and_wsp.svg) · [Fig 6](figures/fig6_exp4c_v1_vs_v2_curated.svg) |
| **`exp5`** | Reliability & Test-Time Compute ([exp5_reliability_and_ttc.py](exp5_reliability_and_ttc.py), `5` seeds) | Discovered `<ans>`-copying lock (`U1_min_ans = 0.481` AUROC); `U3_k_consistency` hit `0.896` Comb+Adv AUROC; frozen `U2` cut ID `ECE_w` `3.0×` (`0.720 → 0.239`, `0.0` drift); legal `self_verify@4` Pareto-beat `3.0M @ K=1` (`5/5` seeds, lower latency). | Contradiction hallucination stayed **`76.7–83.3%`** at `1.5M` scale. | [exp5 JSON](results/exp5_reliability_and_ttc.json) · [Fig 7](figures/fig7_exp5_reliability_and_ttc.svg) |
| **`exp6`** | `10M–50M` Scaling & Saturated `12M` RSI ([exp6_scale_10m_50m.py](exp6_scale_10m_50m.py), `53` runs) | Monotonic **`+32.0 pp`** ID scaling (`1.5M 46.54% → 12M 62.84% → 25M 65.00% → 50M 78.52% [n=1]`) & monotonic `OOD-3/4op` (`2.22→12.22%`, `0.56→5.00%`) in `6.92 GB` MPS drv (`+76.67 pp` causal `<think>`, `0.00 pp` FP8 drop). `12M` `U3` hit `0.937` AUROC & frozen `U2` hit `0.134` `ECE_w`. | Saturated `12M` `B0_sat` RSI (`0/3` vs `C0`, `p >= 0.12`) starved at `~4.5–6.0` Goldilocks hits/sess; `12M` looped collapsed on `story_16op` (`1.33%`); `curated_verifiable_strict = 0.00%`. | [exp6 JSON](results/exp6_scale_10m_50m.json) · [Fig 8](figures/fig8_exp6_scale_10m_50m.svg) |
| **`exp7`** | **v3.0** Stepping-Stone RSI & Abstention ([exp7_genuine_rsi_and_abstention.py](exp7_genuine_rsi_and_abstention.py), `5` seeds) | **Unsolved #1 SOLVED (`5/5`):** `R1` (`90.23` nov/sess = `~18×` `exp6`) beat `C0` `5/5` on `mean(L1..L3)` (**`+1.85 pp`**, `p = 0.04688`) & `mean(L2..L3)` (**`+3.45 pp`**, `p = 0.03539`). Part 7B slashed hallucination **`-30.3` to `-31.3 pp`** (`5/5`) while *gaining* **`+4.22 pp` ID / `+9.33 pp` `L2`** (`5/5`). | `R2` negative-gradient RL lost `-4.07 pp` to `R1` (`p = 0.00019`); held-out `OOD2/3` & `16-op` stayed null (`p >= 0.178`); pure-neural `12M` abstention floored at `50.3%` due to `attn_window = 24`. | [exp7 JSON](results/exp7_genuine_rsi_and_abstention.json) · [Fig 11](figures/fig11_exp7_genuine_rsi_and_abstention.svg) |
| **`exp8`** | **v3.0** Targeted WSP v2.0 ([exp8_targeted_wsp_v2.py](exp8_targeted_wsp_v2.py), `2` scales × `5` seeds) | **All `16/16` Target NLL controls passed (`5/5`, `p <= 0.0107`)** beating `C0`, `B_random_diag`, `B_shuffled_delta`, and `B_grad_kstep` with zero gold at synth; `4.00%` `12M` ID flips (`5/5`, `p = 0.0057`), **`75.6×–78.1×` less forgetting**, `0.0` permanent drift. | ID greedy flips vs noisy `B_random_diag`/`B_shuffled_delta` n.s. (`p >= 0.073`); OOD discrete flips stayed `0.00–0.21%` (`overall_targeted_wsp_success = False` on OOD); 1-Round beat 2-Round. | [exp8 JSON](results/exp8_targeted_wsp_v2.json) · [Fig 9](figures/fig9_exp8_targeted_wsp_v2.svg) |
| **`exp9`** | **v3.0** `500M` Laptop Scaling ([exp9_scale_500m_v3.py](exp9_scale_500m_v3.py), `seed = 42`, `n = 1`) | Trained real `500.80M` MoE+Wreath (`5.24 GB` VRAM, `0/256` dead experts, `73.33%` zero-drop `bs<=8` L1) & `503.18M` Dense Net2Net (`7.14 GB` VRAM, `72.22%` avg, record **`55%/53%` `16-op`**, **`12%/16%` `32-op`**, **`3%/2%` `64-op`**, `-75 pp` causal `<think>`, `0.00 pp` FP8 drop); `Native+O3` hit **`1.67%` hallucination**; diagnosed `61.7%` upstream truncation in `ver_test`. | `n = 1` flagship budget (`0.002–0.012 tok/p`), trailing `50M` (`78.52%`) on short-horizon ID/OOD; `verifiable_clean_v3` stayed `0.00%` strict (needs English pretraining); `120`-step post-train forgot `-17.77 pp` on `L1..L3` without procedural replay. | [exp9 JSON](results/exp9_scale_500m_v3.json) · [Fig 12](figures/fig12_exp9_scale_500m_v3.svg) |
| **`exp10`** | **v3.0** Formal Ontology Ablations ([exp10_ontology_ablation.py](exp10_ontology_ablation.py), `5` seeds) | `O2` Skill-DAG RSI beat **both** `C0` (`+1.78 pp`, `p = 0.00776`) & `A2` (`+1.55 pp`, `p = 0.00197`) `5/5`; `O3` consistency gate jumped from chance (`0.515–0.567`) to **`0.949` (`O3_hybrid`) / `0.974` (`O3_symbolic`) AUROC** (`87.6%` F1, `1.0%` halluc@cov80, `0.0%` para FP, zero simulator, `0.0` drift). | `O1` input sort encoder was **null** (`-0.30 pp`, `p = 0.8505`) with GOFAI `unseen_fillers` caution (`-2.66 pp`); `O3` `valid_assert` FP (`26–29%`) tracks base-model accuracy; `O2` OOD remained null at `1.4M`. | [exp10 JSON](results/exp10_ontology_ablation.json) · [Fig 10](figures/fig10_exp10_ontology_ablation.svg) |

---

## `500M` Flagship Checkpoints (Hugging Face)

To keep this GitHub repository lightweight, only the original `5.84 MB` `v1.0` seed checkpoint ([checkpoints/brain.pt](checkpoints/brain.pt), immutable SHA-256 `89ff83c1b6c836cba3458cb759e004321409c3da0699d3fa3d275c55214ab1a5`) is tracked in Git. All three verified `v3.0` `500M` `BF16` checkpoints (`~2.86 GiB` total) and the lossless `V = 4096` `superbpe_op_atomic_v3` tokenizer are hosted on Hugging Face Hub at **[Manageriii/philosopher-micro-rsi](https://huggingface.co/Manageriii/philosopher-micro-rsi)**:

| Hugging Face Path | Params (Total / Active) | Size (`BF16`) | MPS Driver VRAM | Key Verified Metrics (`seed = 42`, `n = 1`) | Best Use |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `v3/v3_500m_dense_latest.pt` *(+ `.json`)* | `503.18M` / `503.18M` | `978 MB` | `7.14 GB` | **`72.22%`** avg (`78.89 / 74.44 / 63.33%`), **`55%/53%` `16-op`**, **`12%/16%` `32-op`**, **`3%/2%` `64-op`**, `-75.00 pp` causal `<think>`, `0.00 pp` FP8 drop | **Peak pure-reasoning & long-horizon flagship** |
| `v3/v3_500m_moe_wreath_latest.pt` *(+ `.json`)* | `500.80M` / `82.42M` | `966 MB` | **`5.24 GB`** | `0/256` dead experts, Wreath v1.2 `100%` locked, `50.74%` avg (`bs = 32`) / **`73.33%` `L1`** at zero-drop `bs <= 8`, **`58.33%`** `unseen_fillers`, **`90.83%`** JSON valid | **Sparse MoE + Wreath v1.2 research & low-VRAM continuation** |
| `v3/philosopher_v3_500m_flagship.pt` *(+ `.json`)* | `503.18M` / `503.18M` | `978 MB` | `7.14 GB` | `75.56%` `L1`, `30.0%` native abstention (`20.0%` `induce:`), **`1.67%` hallucination** with prompt-only `O3` (`0.00 pp` extra `TrueAssert` FP), `0.0` `U2` drift | **Calibrated contradiction-abstention flagship** |
| `v3/tokenizer_superbpe_op_atomic_v3.json` | `V = 4096` | `351 KB` | — | `100.0%` lossless roundtrip, `23/23` core ops atomic, `1.393×` compression over `V = 1024` | **Shared `v3.0` tokenizer for all 500M checkpoints** |
| `brain.pt` *(also in Git at `checkpoints/brain.pt`)* | `1.52M` / `1.52M` | `5.8 MB` | `< 0.5 GB` | `40.00 / 14.44 / 3.33%` (`S10` baseline, audited in `exp0`) | **Historical `v1.0` seed & interactive denoiser** |

---

## Quick Start

### 1. Install & Run Full Verification Suite (`61/61` Tests)

```bash
pip install torch pytest
# Optional: only needed if downloading/uploading 500M checkpoints via Hugging Face Hub
pip install huggingface_hub

# Run all 19 verification, integrity, and privacy/hygiene test suites (CPU + MPS)
python3 -m pytest tests/ -v

# Regenerate all 12 vector SVG figures directly from results/*.json
python3 scripts/generate_figures.py
```

### 2. Load & Run a `500M` `v3.0` Checkpoint from Hugging Face

```python
import torch
from huggingface_hub import hf_hub_download
from philosopher_v2.scale_500m import greedy_decode_v3_cached, load_v3_checkpoint
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer

repo_id = "Manageriii/philosopher-micro-rsi"
ckpt_path = hf_hub_download(repo_id=repo_id, filename="v3/v3_500m_dense_latest.pt")
tok_path = hf_hub_download(repo_id=repo_id, filename="v3/tokenizer_superbpe_op_atomic_v3.json")

device = "mps" if torch.backends.mps.is_available() else "cpu"
model, cfg, meta = load_v3_checkpoint(ckpt_path, map_location=device)
tok = PhilosopherV2Tokenizer.load(tok_path)

prompts = [
    "py: a=2; b=5; c=1; clk=3; a,b=b,a; clk=(clk+4)%12; out?",
]
# Note: for v3_500m_moe_wreath_latest.pt, decode with batch size <= 8 to use the exact zero-drop MoE path!
results = greedy_decode_v3_cached(model, tok, prompts, device=device)
for think_txt, ans_txt in results:
    print("THINK:", think_txt)
    print("ANS:  ", ans_txt)
```

### 3. Inspect the Historical `v1.0` Seed (`1.52M`) & Interactive Playground

```bash
# Inspect the historical v1.0 10-session scoreboard
python3 run_rsi_session.py --status

# Watch all 40 <MASK> supertokens denoise in parallel (Pass 0 -> Pass 3)
python3 playground.py
```

---

## Study Guides & Documentation Map

* **Full Research Lab Notebook:** [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) — complete `v1.0 → v3.0` methodology, multi-seed tables, paired `t`/`p` tests, and Executive Synthesis across `exp0`–`exp10`.
* **Formal Ontology Research Brief:** [docs/ontology_research_brief.md](docs/ontology_research_brief.md) — `26` primary KR&R / neuro-symbolic / RSI references and pre-registered `O1/O2/O3` falsification design.
* **Beginner-Friendly PyTorch Study Guides ([learning/00_start_here.md](learning/00_start_here.md)):** `11` hands-on guides (`00` through `10`) with `27/27` verified runnable CPU snippets explaining fake-thinking audits, looped depth, Muon, Wreath v1.2, stepping-stone RSI, WSP v2, neuro-symbolic ontology, and `500M` training on a 24 GB Mac.
* **Vector Figures ([figures/](figures/)):** `12` JSON-driven, Chrome-DOM-audited SVGs (`fig1`–`fig12`) with `0` overlapping or clipped text nodes.
* **Machine-Readable Verification Manifest:** [results/verification_summary.json](results/verification_summary.json).
* **Hugging Face Publishing Script:** [upload_to_hf.py](upload_to_hf.py) (uses local `hf auth login` credentials with zero hardcoded secrets or home paths).

---

## Repository Layout

```text
philosopher-micro-rsi/
├── README.md                              # Project overview & v1.0 -> v3.0 scoreboard
├── LAB_NOTEBOOK.md                        # Complete multi-seed lab notebook (Sections 0–13)
├── MODEL_CARD.md                          # Historical v1.0 1.52M starter model card
├── upload_to_hf.py                        # Privacy-checked v3.0 Hugging Face Hub uploader
├── docs/
│   └── ontology_research_brief.md         # Formal ontology & neuro-symbolic RSI brief (26 refs)
├── philosopher/                           # Historical v1.0 1.52M codebase (frozen baseline)
├── philosopher_v2/                        # 22 v2.0/v3.0 modules (models, Wreath v1.2, Muon,
│                                          #   WSP v2, ontology O1–O3, stepping-stone RSI,
│                                          #   abstention, reliability, 500M BF16/MoE/Net2Net)
├── exp0_audit.py ... exp10_ontology_ablation.py  # 13 reproducible experiment scripts
├── results/                               # 15 strict finite JSON artifacts + verification_summary.json
├── figures/                               # 12 Chrome-verified publication SVG figures
├── scripts/generate_figures.py            # Deterministic JSON -> SVG figure generator
├── learning/                              # 11 beginner PyTorch guides (27/27 verified CPU snippets)
├── tests/                                 # 19 pytest suites (61/61 passing, CPU + MPS)
├── checkpoints/                           # Tracked v1.0 seed only (brain.pt 5.84 MB, tokenizer.json)
└── vault/                                 # Procedural fixed_exam.json & v1.0 rsi_state.json
```

---

## Brutally Honest Limitations & Open Frontiers

1. **No General-Domain English Pretraining (`curated_verifiable_strict = 0.00%`):** `exp9` `part_diag` proved that `61.7%` (`74/120`) of upstream `ver_test` was truncated at `531` chars—yet even on untruncated `verifiable_clean_v3` (`80–82%` JSON valid), from-scratch `500M` models trained on `< 1.2M` English tokens (`~0.002 tok/param`) score `0.00%` strict exact. General English zero-shot reasoning requires open-domain pretraining (or an English pretrained backbone), not just parameter scaling or tokenizer fixes.
2. **Severe Under-Training & `n = 1` Flagship Variance (`exp9` & `exp6` `50M`):** All `50M` and `500M` runs are `n = 1` (`seed = 42`) at `0.002–0.090 tok/total_param`. While `v3_500m_dense` smashed `16–64-op` long-horizon records (`55%/53%` `16-op`, `3%/2%` `64-op`), it trailed `50M` (`72.22%` vs `78.52%`) on short-horizon ID/OOD due to low tokens-per-parameter.
3. **OOD Composition & Discrete WSP Flips Remain Hard:** Genuine RSI (`exp7` `R1`, `exp10` `O2`) rigorously beat step-matched `C0` `5/5` on the in-distribution complexity ladder (`L1 → L2/L3`), but unseen-rule `OOD-2/3op` remained null (`p >= 0.178`). Likewise, WSP v2 (`exp8`) passed `16/16` Target NLL controls (`p <= 0.0107`), yet OOD discrete greedy flips stayed `0.00–0.21%` and ID flips vs noisy controls were not statistically significant (`p >= 0.073`).
4. **`500M` Post-Training Replay & `O3` Valid-Assertion Trade-Off:** Omitting explicit non-assert `L1..L3` replay during `exp9`'s `120`-step abstention post-training caused `-17.77 pp` procedural forgetting (`72.22% → 54.45%`), and prompt-only `O3` valid-assertion false-abstention (`26–33%`) scales inversely with the base model's own reasoning accuracy.
5. **External Curated Corpora Excluded:** Third-party curated JSONL corpora are intentionally excluded from this repository and Hugging Face upload; all included exams and scripts run on self-contained procedural benchmarks.
