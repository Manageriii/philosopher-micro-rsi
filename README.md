# Philosopher (`v1.0 → v5.0`): From `1.52M` Forensic Audit to `501.67M` Laptop MoE+Wreath & `950.60M` Colab H100 Frontier Readiness

**An open, end-to-end, rigorously falsified research codebase exploring how far compact-to-`950.60M` from-scratch PyTorch reasoning models—plus continual memory, FP32 Hypernetwork AlphaEdit WSP, zero-shock architecture evolution, and sandboxed tools/Rust RLVR—can go on a 24 GB Apple Silicon laptop and Colab H100, complete with multi-seed statistical tests (`exp0`–`exp17`), `292/292` automated tests, `17` Chrome-verified vector figures, and `15` beginner-friendly PyTorch study guides (`39/39` verified CPU snippets).**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Published Release: v5.0 (exp0-exp17)](https://img.shields.io/badge/Published-v5.0%20%28exp0--exp17%29-blueviolet.svg)](#philosopher-v50-95060m-colab-h100-ready-exp17-verified)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Manageriii/philosopher-micro-rsi/blob/main/notebooks/Philosopher_v5_950M_Colab_H100.ipynb)
[![Tests: 292/292 Passing](https://img.shields.io/badge/Tests-292%2F292%20Passing%20%2830%20suites%29-teal.svg)](#1-install--run-full-verification-suite)
[![Scale: 0.5M–950.60M](https://img.shields.io/badge/Scale-0.5M%20to%20950.60M%20%28M4%20Pro%20%2B%20H100%29-orange.svg)](#500m-flagship-checkpoints-hugging-face)
[![Hugging Face: v3.0–v5.0 (63 files)](https://img.shields.io/badge/Hugging%20Face-Manageriii%2Fphilosopher--micro--rsi%20%28v5.0%2C%2063%20files%29-yellow.svg)](https://huggingface.co/Manageriii/philosopher-micro-rsi)

> **Honest Scope (Zero Hype) & Release Status:** Philosopher is **not** yet a general-purpose chat LLM trained on web trillions. All **`v1.0 → v5.0` (`exp0`–`exp17`)** code, multi-seed JSON results, **`292/292` automated tests (`30` suites)**, `17` Chrome-verified vector figures, `15` PyTorch study guides, the turnkey Colab H100 notebook (`14/14` live-verified ungated HF streaming mirrors + [scripts/v5_benchmark_eval.py](scripts/v5_benchmark_eval.py) `~1B` benchmarks), and verified `v3.0`, `v3.5`, and **`v4.0` `501.67M` checkpoints (`63` files total)** are published on GitHub and [Hugging Face Hub](https://huggingface.co/Manageriii/philosopher-micro-rsi). **Honest `v5.0` scope:** `exp17` proves the real `950.60M` flagship live on M4 Pro MPS (`17A`) and runs the full 5-stage pipeline on a `15.82M` local pre-flight proxy (`17B`); full `2B–32.4B`-token English/Rust/Reasoning `950.60M` pretraining executes directly on **Google Colab H100 80 GB** via **[Open in Colab](https://colab.research.google.com/github/Manageriii/philosopher-micro-rsi/blob/main/notebooks/Philosopher_v5_950M_Colab_H100.ipynb)**. See [Manageriii/wreath-deltanet](https://github.com/Manageriii/wreath-deltanet) for the companion algebraic proofs and `682×` state-tracking extrapolation suite.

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
5. **Complete Verification, Visuals & Education Suite (`v1.0 → v5.0`):**
   * **`292/292` passing automated tests across `30` modules** (`CPU + MPS`, zero PII/home paths, zero `eval()`/`exec()` in verifiers, strict finite JSONs).
   * **`17` Chrome-headless-verified vector SVGs** ([figures/](figures/), `1,980` text nodes audited: **`0` text overlaps, `0` clipped labels**).
   * **`15` beginner-friendly PyTorch study guides** ([learning/00_start_here.md](learning/00_start_here.md) through [learning/14_v5_950m_engram_kda_hyper_wsp_h100.md](learning/14_v5_950m_engram_kda_hyper_wsp_h100.md)), with **`39/39` runnable CPU code snippets** verified byte-exact.

---

## Philosopher v3.5: Path A Continual Memory (`exp11`)

Mounted strictly non-destructively atop the frozen `500.80M` `v3_500m_moe_wreath_latest.pt` backbone (**`0.0` base-weight drift**, **`9/9` live MPS reloads at `0.0000 pp`**), `exp11` ([philosopher_v2/continual_memory.py](philosopher_v2/continual_memory.py), [exp11_path_a_moe_continual_memory.py](exp11_path_a_moe_continual_memory.py)) evaluates `6` continual-learning arms across `4` sequential sessions (`S1 → S4`) over `3` seeds (`[42, 123, 2026]`):

<p align="center">
  <img src="figures/fig13_exp11_path_a_continual_memory.svg" alt="Philosopher v3.5 Path A Continual Memory on 500.80M MoE+Wreath (exp11)" width="100%" />
</p>

* **Zero-Drop MoE Congestion Fix (`#268`):** Static `8`-token micro-chunking eliminates batch-dependent token drops during cached decode, lifting `v3_500m_moe_wreath` `L1` (`n = 90`) from `45.56%` (`bs = 16`) and `66.67%` (`bs = 32`) to exact **`73.33%`** at **both** `bs = 16` and `bs = 32` (`0.0000 pp` batch diff, `+27.77 pp` / `+6.66 pp`).
* **Plastic-Below-Titans Overlay (`8.95M` = `1.787%`, `43.28 MB` `weights_only=True`, `2.26 GB` MPS VRAM):** Mounts `PlasticMoELoRAMemory` (`L7, 9, 11, 13`; `6.58M`: `+4` plastic experts + `4`-slot O-LoRA + cosine prefix-mean prototype routing + `1.5 * tanh` trust region) strictly above locked Wreath (`L1, 2, 5`) and strictly below `TitansMemoryBlock` (`L13, 14, 15`; `2.37M`), bound cryptographically by SHA-256 to the frozen base.
* **3-Seed Plasticity, Retention & Poison Immunity (`M4_path_a_full_wake_sleep`):** Ranked **`#1 S_imm = 38.37 ± 3.66%`** and **`#1 S_final = 32.12 ± 2.87%`**, significantly beating `M0` (`+15.45 pp`, $`p = 0.0113`$), `M2` (`+16.49 pp`, $`p = 0.0239`$), `M3` (`+16.15 pp`, $`p = 0.0014`$, Sleep cutting BWT `+11.34 pp`), and `M5` (`+23.78 pp`, $`p = 0.0244`$). Its `O3`/verifier gate accepted **`100.0%` (`576/576`)** clean items and blocked **`100.0%` (`72/72`)** poison items—whereas disabling the gate in `M5` collapsed `S_final` to `8.34%` and dropped core `L1–L3` **`-17.16 pp`** to `38.76%`.
* **Brutally Honest `exp11` Caveats:** `M4` vs. `M1_naive_online_sgd` overall `S_final` is statistically tied (`+0.87 pp`, $`p = 0.6786`$) because `M1` mutates all `500.80M` weights to `86.11%` on `S3` filler idioms (`paraphrase = False`, `4–6` ops) while wiping `S1_facts` to **`0.00%`** (`M4` beats `M1` **`+52.08 pp`** on `S1_facts`, $`p = 0.00160`$, and **`+2.22 pp`** on `16-op`, $`p = 0.01554`$, with `0.0` drift); `M4` incurs `-3.45 pp` `L1–L3` vs. zero-drop `M0` (`52.47%` vs. `55.92%`, still `+1.73 pp > exp9`), while `M2` Titans-only showed `+1.98 pp` positive forward transfer (`57.90%`) and `S2` (`6.94%`) / `S4` (`30.56%`) remain modest.
* **Read More:** [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) (Section 14) · [docs/v35_architecture_and_memory_research.md](docs/v35_architecture_and_memory_research.md) (`42` refs) · [figures/fig13_exp11_path_a_continual_memory.svg](figures/fig13_exp11_path_a_continual_memory.svg) · [learning/11_path_a_continual_memory_on_500m_moe.md](learning/11_path_a_continual_memory_on_500m_moe.md) · [exp11 JSON](results/exp11_path_a_moe_continual_memory.json).

---

## Philosopher v4.0 (`exp12`–`exp16`)

> **Verified Release:** All `v4.0` experiments (`exp12`–`exp16`), `501.67M` checkpoints (`v4/v4_500m_moe_wreath_best.pt`, `v4/v4_500m_specialist_best.pt`), compact `~40.9 MB` continual-memory & `gen_1` evolution deltas (`weights_only=True`), `V = 8192` `v4/tokenizer_v4.json`, and [philosopher_chat.py](philosopher_chat.py) are independently Post-MPS verified (`198/198` tests passing, `0.0000 pp` reload parity, `0.0` Prelude drift) and published on GitHub and [Hugging Face Hub](https://huggingface.co/Manageriii/philosopher-micro-rsi).

Built from the blueprint in [docs/v40_research_and_corpus_blueprint.md](docs/v40_research_and_corpus_blueprint.md), Philosopher `v4.0` upgrades the `500M` MoE+Wreath backbone (`501.67M` unique / `67.10M` 1-pass / `88.33M` `R = 2` effective active params; `V = 8192` `superbpe_op_atomic_v4`) and falsifies five end-to-end capabilities locally on a 24 GB M4 Pro:

<p align="center">
  <img src="figures/fig14_exp12_v4_500m_architecture_and_mtp.svg" alt="Philosopher v4.0 501.67M Architecture, Huginn Depth and Lossless MTP (exp12)" width="100%" />
</p>
<p align="center">
  <img src="figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg" alt="Philosopher v4.0 RSI, AlphaEdit WSP, 6-Session Memory and Zero-Shock Evolution (exp13-14)" width="100%" />
</p>
<p align="center">
  <img src="figures/fig16_exp15_exp16_tools_research_rust_abstention.svg" alt="Philosopher v4.0 Unified 3-Stage Abstention, Tools/Research, Specialist Post-Train and WSP v3 (exp15-16)" width="100%" />
</p>

* **Next-Gen `501.67M` Architecture & Lossless MTP (`exp12`, [v4_model.py](philosopher_v2/v4_model.py)):** `12A` 15-seed ablations verified `A2 (+DeltaProduct n_h=2)` vs. `A0` (**`+2.72 pp`**, $`p = 0.0083`$, `3/3`) and Prelude Wreath firewall (`A3` beat `A3_bad_loop_wreath` `+1.23 pp`; `2` wins + `1` tie vs. `A0`). The `501.67M` flagship (`8.00M` tok, `6.26 GiB` MPS VRAM, `972.17 MB` BF16) hit **`63.70%` avg `L1–L3`** (`82.22 / 70.00 / 38.89%` = **`+12.96 pp`** raw / **`+7.78 pp`** zero-drop over `v3_500m_moe`), Huginn **`R1 → R2` `+6.67 pp`** on both `L2` & `L3`, **`-68.75/-70.83 pp`** causal `<think>`, locked Wreath Prelude, `0.0000 pp` `bs = 1/16/32` & reload parity, and **`1.3486×` real lossless `B = 1` MPS speedup via MTP + PromptLookup** (`100%` parity, `0.0` rollback leak; **honest:** standalone `500M` MTP `D = 2` ran at `0.6966×` despite `99.62%` acc, `ablations_L2` tracker-disabled scored `72.92%` vs. `70.83%`, `10/288` experts cold on 16-sample probe, and zero-shot unseen QA/tool/research was `0.0%` pre-`exp16`).
* **`501.67M` RSI, AlphaEdit WSP, 6-Session Memory & Zero-Shock Evolution (`exp13`–`exp14`):**
  * `exp13` `13A`: `R2` (Ontology-DAG + Bounded DFT) beat `R1` `+2.10 pp` with **`~4.9×` tighter std (`0.77%`)**, best `L1` (`88.15%`), and highest `ood_avg = 10.00%` (`1.8×` `R0`)—while **honestly** `R0_C0_fixed_data` (`64.94%`) beat `R2` (`63.09%`) on ID (`-1.86 pp`, $`p = 0.081`$) & `beyond_L1` (`-3.15 pp`, $`p = 0.023`$) and zero-shot Rust stayed `0.0%`.
  * `exp13` `13B` & `exp16` `16B`: One-sided AlphaEdit `W4` hit exact **`0.000000` FP32** keep-subspace leak (`2.49%` live BF16 = **`23.7×` < `W3`**), `0.00` / `0.52 pp` keep forgetting (`5×` < `W3`), beat `W3` (`exp13B` NLL $`p = 0.0472`$; `exp16B` `0.00` vs `-6.25 pp` target drop), and **honestly** stayed neutral vs. untouched `W0_base` ($`p = 0.50`$), proving AlphaEdit as a surgical anti-forgetting guardrail.
  * `exp14` `14A` & `14B`: Over `6` continual sessions (`S1..S6`), `M4` (`40.90 MB`, `0.0` drift, `0.0000 pp` reload) hit `29.58%` final, `BWT = -1.00 pp` (`2/3` positive), `+17.78 pp` less stability tax than `M3`, and **`100%` poison block vs. `M5 = 0%`** (**honest:** `-8.89 pp` 6-session tax > v3.5 `-3.45 pp`, `M4` vs. `M5` tied on raw avg `29.58%` vs. `29.86%`, `S5_rust = 0.0%`). In the Evolution Arena (`gen_0 → gen_1`), all `3` structural mutations achieved exact **`step0 = 0.0` & `prelude_drift = 0.0`**, `expand_plastic_slots` won promotion (`+1.1974` NLL, `0.0 pp` val reg, `40.85 MB`, `0.0000 pp` reload; **honest:** discrete target exact `0.0% → 0.0%`), and `adversarial_corrupt_mutant` was genuinely rejected (`step0_shock = 21.22`).
* **AST/Rust Tools, Live Research, 3-Stage Abstention & Frozen-Prelude Specialist (`exp15`–`exp16`):**
  * `exp15`: **`100%` (`10/10`)** hostile AST/`rust_check` block, `62.50%` formal probe, `0.0%` hallucinated citations, **`3/3` citation guard**, verified **live-internet HTTPS arXiv + OpenAlex hybrid trace** (`6` real papers grounded), and **Unified 3-Stage Cascaded Abstention** (`ECE 0.1209 → 0.0921`, **`0.0%` contradiction hallucination**, Stage-3 `K = 4` rescuing `10` `TrueAssert` items to beat `raw` on **both** `TrueAssert` `57.5 → 60.0%` and `fixed_exam` `65.00 → 65.83%`; **honest:** `15A` curated `proc_valid` had `0` tool calls & `json_valid` dropped `75.8 → 23.3%` from `96`-tok cap).
  * `exp16` `16A`: Post-training Core+Coda+MTP for `2.00M` tok with **bit-exact frozen Prelude (`max_diff = 0.0`)**, **`65,297` `<obs>` masked (`0` leaks)**, and dual zero-leakage (`both_clean = True`) lifted AST tool syntax **`63.64 → 90.00%` (`+26.36 pp`, `11 → 30` calls)**, unseen `tool_math_json` exact `0.00 → 1.67%` (`JSON 4.17%`), research query relevance **`0.00 → 30.77%` (`2 → 10` calls)**, `rust_check:` calls **`0 → 19`**, and `L1` **`80.00 → 82.22%`** (**honest:** `L2` dipped `67.78 → 60.00%`, Rust/AI prose exact remained `0.0%` at `10M` total from-scratch tokens = `0.02 tok/param`, ~`1,000×` below Chinchilla).
* **Read More:** [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) (Sections 15–19) · [docs/v40_research_and_corpus_blueprint.md](docs/v40_research_and_corpus_blueprint.md) · [Guide 12](learning/12_v4_huginn_deltaproduct_auxfree_mtp.md) · [Guide 13](learning/13_v4_rsi_alphaedit_evo_tools_rust.md) · [philosopher_chat.py](philosopher_chat.py).

---

## Philosopher v5.0 (`950.60M` Colab H100 Ready, `exp17` Verified)

> **Published Release & Honest Scope:** `Philosopher v5.0` upgrades the architecture to **`950,602,194` (`950.60M`) unique parameters** (`179.55M` active at `R = 2`, `1.9309 GB` saved BF16+FP32), passed **`100%` of pre-H100 verification gates (`exp17`, `all_gates_passed = True`)** on M4 Pro MPS, and is now **published on GitHub & [Hugging Face Hub](https://huggingface.co/Manageriii/philosopher-micro-rsi)** with `14/14` live-verified ungated HF streaming mirrors and [scripts/v5_benchmark_eval.py](scripts/v5_benchmark_eval.py) `~1B` standard benchmarks! **Honest scope:** `exp17` Part `17B` is a `15.82M` local pre-flight proof; full `2B–24B+`-token (up to `32.4B` at `100h`, `90K tok/s`) English/Rust/Reasoning pretraining executes on **Google Colab H100 80 GB** via **[Open in Colab](https://colab.research.google.com/github/Manageriii/philosopher-micro-rsi/blob/main/notebooks/Philosopher_v5_950M_Colab_H100.ipynb)** ([notebooks/Philosopher_v5_950M_Colab_H100.ipynb](notebooks/Philosopher_v5_950M_Colab_H100.ipynb)).

<p align="center">
  <img src="figures/fig17_exp17_v5_950m_and_hyper_wsp.svg" alt="Philosopher v5.0 950.60M Hardware Proof, FP32 Hyper-AlphaEdit WSP and 5-Stage Verification (exp17)" width="100%" />
</p>

* **Live `950.60M` Hardware Proof (`exp17` Part `17A`, [v5_model.py](philosopher_v2/v5_model.py)):** Unlooped Prelude (`DeltaProduct` + 3 `FP32` Wreath v1.2 gears) + Huginn Core (`Kimi Delta Attention` + `Gated Attention`, exact `3:1` cadence for `R = 1..4`: `148.9 / 179.5 / 210.2 / 240.9M` active) + `E = 64, K = 4` Aux-Free MoE (`774.65M`) + DeepSeek `Engram` (`85.47M` `O(1)` prime-hash memory) + `MIRAS-Yaad LaCT` Huber LMM (`3.25M`) + 3-site `Block AttnRes` + Moonlight-calibrated `NorMuon`. Verified live on M4 Pro MPS: **`1.9309 GB`** saved (`< 2.0 GB`), **`1.7982 GiB`** alloc / **`2.0564 GiB`** driver `B = 1` eval VRAM, **`0.00000000`** SHA-256 reload diff, **`1.626e-8`** live FP32 Hyper-WSP leak, **`0.00000000`** Step-0 across all `5/5` Evolution mutations, and `bs = 1/8/16` **`0.0` drop & `100%` argmax match** (`FP32 3.99e-6`).
* **FP32 Hypernetwork AlphaEdit WSP Solves `exp16B` (`exp17` Stage 4, 3 Seeds `[42, 123, 2026]`):** `V5HyperAlphaEditWSP` (`16.81M` Perceiver hypernetwork emitting strictly `FP32` factor-space $`A_m^\perp = A_m^{\text{raw}} - (A_m^{\text{raw}} U_m) U_m^\top`$) jumped held-out unseen-entity exact accuracy to **`62.50%` (`+50.00 pp` mean; seed-123 best `81.25%` = `+68.75 pp`)** vs. `10.42%–12.50%` baselines, cut target NLL **`0.7932 → 0.1210` (`-0.6722`)** (seed $`p = 0.0023`$ NLL / $`p = 0.0346`$ exact vs `W0/W1/W3`; episode $`n = 48`$ $`p < 10^{-6}`$ vs ALL 4 baselines), slashed live keep-subspace leak to **`<= 1.60e-8`** (**`1.56M×` lower than `exp16B`'s `2.49e-2` BF16 leak**), with **`0.00 pp` keep forgetting** and **`0.0` Prelude drift & detach rollback**!
* **5-Stage Local Proof, Live `rustc` RLVR & Turnkey CLI (`exp17` Stages 1–5):** `0/192` dead MoE experts, **`100%` bit-exact 50% `StreamCursorState` disconnect/resume**, **`100%` MTP+PromptLookup parity** (`0.0` rollback leak), **`0.0` Prelude param & buffer drift**, live `rustc 1.99.1` `GSPO-Dr` + `AZR` RLVR (**`-0.6039`** AZR NLL drop, **`100%` `5/5` hostile pre-flight block**), `100%` continual poison block (`0.709 MB` reload `0.0`), `gen_0 → gen_1` Evolution (`adversarial_corrupt_mutant` rejected at `19.3432` shock), and **`15/15` live MPS `philosopher_chat.py --v5-ckpt` turns PASS**.
* **QA-Certified H100 Pre-Flight Upgrades (`14/14` Live HF Streams & `~1B` Benchmarks):**
  * **`14/14` Live-Verified Ungated HF Streaming Mirrors ([v5_data_stream.py](philosopher_v2/v5_data_stream.py)):** Independently live-probed with `token=False` across `S1` English/STEM (`4` FineWeb-Edu/Cosmopedia mirrors), dual-channel `S2` Rust `60%` + Python `40%` (`6` raw-code Parquet mirrors with exact `sub_cursors` resumption), and `S3` Math/STEM (`4` FineMath/OpenWebMath/NuminaMath mirrors), guarded by `--strict-streaming` (`0` silent fallbacks on GPU) and pre-step `preview_live_streams()`.
  * **H100 Throughput & Zero-Dead-Expert Optimality ([v5_train_h100.py](v5_train_h100.py)):** Deterministic background pinned-memory prefetch (`--prefetch-batches 4`, `non_blocking=True`, bit-identical cursor resume), zero-centered `expert_bias` + smooth WSD gamma (`0.006 → 0.002 → 0.0`) + `moe_seq_aux_weight = 0.02`, compile-safe `grouped_mm` (`torch.compiler.is_compiling()`), and CUDA fused `NorMuonAdamW`.
  * **Standard `~1B` Benchmark Evaluator ([scripts/v5_benchmark_eval.py](scripts/v5_benchmark_eval.py)):** Pure-Python, AST-audited evaluator supporting live ungated Parquet `ARC-Easy`, `PIQA`, `HellaSwag`, and `GSM8K` (direct + live `<tool> calc:`), plus `fixed_exam_v1`, `AZR-Rust` live `rustc`, `MTP D=2 + PromptLookup`, Wreath Prelude lock, `V5HyperAlphaEditWSP`, and head-to-head comparison table vs. `SmolLM2-360M`, `Qwen2.5-0.5B`, and `Llama-3.2-1B`.
* **One-Click Colab H100 Launch & Local MacBook Run:**
  1. Launch directly on **Google Colab H100 80 GB**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Manageriii/philosopher-micro-rsi/blob/main/notebooks/Philosopher_v5_950M_Colab_H100.ipynb) (Cells 1–9 run live stream preview → WSD Pretrain → Mid-Train → Live `rustc` RLVR → `V5HyperAlphaEditWSP` → Evolution → `scripts/v5_benchmark_eval.py` with rolling 20-min Google Drive + HF Hub resume).
  2. Test `v5.0` locally on CPU right now (or load your checkpoint on M4 Pro MPS):
```bash
# Instant CPU offline v5.0 self-test (no checkpoint needed)
python3 philosopher_chat.py --v5-smoke --offline --device cpu \
  --script "/wsp-hyper Spec: port 9091 ;; /rustc fn add(a: i32, b: i32) -> i32 { a + b } ;; /azr ;; /quit"

# Launch v5.0 locally on Apple Silicon MPS (exp17 proxy or H100 950.60M checkpoint)
python3 philosopher_chat.py \
  --v5-ckpt checkpoints_v2/exp17/v5_stage3_rlvr.pt \
  --wsp-hypernet checkpoints_v2/exp17/v5_wsp_hypernet_best.pt \
  --device mps
```
* **Read More:** [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) (Section 20) · [docs/v50_frontier_architecture_and_training_spec.md](docs/v50_frontier_architecture_and_training_spec.md) (`48` refs) · [Guide 14](learning/14_v5_950m_engram_kda_hyper_wsp_h100.md) · [Colab H100 Notebook](notebooks/Philosopher_v5_950M_Colab_H100.ipynb) · [exp17 JSON](results/exp17_v5_local_verification.json).

---

## Complete Experiment Arc (`exp0`–`exp17`)

Full multi-seed tables (`mean ± std [min, max]`), paired `t`/`p` statistics, and raw negative results are documented in [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) (Sections 0–20) and backed by raw JSON artifacts in [results/](results/).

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
| **`exp11`** | **v3.5** Path A Continual Memory ([exp11_path_a_moe_continual_memory.py](exp11_path_a_moe_continual_memory.py), `3` seeds × `6` arms) | Zero-drop MoE `#268` fix hit **`73.33%`** `L1` at both `bs=16/32` (`0.00 pp` diff); `M4` (`8.95M` = `1.79%`, `43.28 MB`, `2.26 GB` VRAM, `0.0` drift) ranked **`#1 S_imm 38.37%` / `#1 S_final 32.12%`** beating `M0/M2/M3/M5` (`p <= 0.0244`), beat `M1` `+52.08 pp` on `S1_facts` (`p = 0.00160`) & `+2.22 pp` on `16-op` (`p = 0.01554`), and blocked **`100%` (`72/72`)** poison vs. `M5` collapse (`-17.16 pp` `L1–L3`). | Overall `M4` vs. `M1` `S_final` tied (`+0.87 pp`, `p = 0.6786`; `M1` mutates 500M to `86.11%` on `S3` while wiping `S1` to `0.00%`); `M4` pays `-3.45 pp` `L1–L3` vs. zero-drop `M0` (`+1.73 pp > exp9`); `S2` (`6.94%`) & `S4` (`30.56%`) remain modest. | [exp11 JSON](results/exp11_path_a_moe_continual_memory.json) · [Fig 13](figures/fig13_exp11_path_a_continual_memory.svg) |
| **`exp12`** | **v4.0** `501.67M` Architecture & MTP ([exp12_v4_architecture_and_pretrain.py](exp12_v4_architecture_and_pretrain.py), `15`-seed `12M` + `501.67M`) | `12A` `A2 vs A0` **`+2.72 pp (p = 0.0083)`**; `v4_500m_moe_wreath` (`6.26 GB` VRAM, `972.17 MB`) hit **`63.70%`** avg (`82.2 / 70.0 / 38.9%` = **`+12.96 pp`** raw / **`+7.78 pp`** ZD vs `v3 MoE`), Huginn **`R1→R2 +6.67 pp`** on `L2` & `L3`, **`-68.8/-70.8 pp`** causal `<think>`, `0.0000 pp` `bs=1/16/32` & reload parity, **MTP+PromptLookup `1.3486×`** real lossless `B=1` MPS speedup. | Standalone `500M` MTP `D=2` ran at **`0.6966×`** (`99.62%` acc); `ablations_L2` tracker-off `72.92%` vs `70.83%`; `10/288` cold experts on 16-sample probe (`CV = 1.34`); `0.0%` zero-shot unseen QA/tool/research pre-`exp16`. | [exp12 JSON](results/exp12_v4_architecture_and_pretrain.json) · [Fig 14](figures/fig14_exp12_v4_500m_architecture_and_mtp.svg) |
| **`exp13`** | **v4.0** `501.67M` RSI & AlphaEdit WSP ([exp13_v4_rsi_and_wsp.py](exp13_v4_rsi_and_wsp.py), `3` seeds) | `13A` `R2` beat `R1` `+2.10 pp` (`~4.9×` tighter std `0.77%`), best `L1` (`88.15%`), highest `ood_avg = 10.00%` (`1.8×` `R0`); `13B` `W4` hit **`0.000000`** leak, **`0.00 pp`** keep forgetting, & beat `W3` on target NLL (`p = 0.0472`, `0.0` Prelude drift). | `R0_C0_fixed_data` (`64.94%`) beat `R2` (`63.09%`) on ID (`-1.86 pp`, `p = 0.081`) & `beyond_L1` (`-3.15 pp`, `p = 0.023`); zero-shot Rust `0.0%`; single-shot `W4` neutral vs `W0_base` (`-1.04 pp`, `p = 0.42`). | [exp13 JSON](results/exp13_v4_rsi_and_wsp.json) · [Fig 15](figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg) |
| **`exp14`** | **v4.0** 6-Session Memory & Evolution ([exp14_v4_continual_memory_and_evo.py](exp14_v4_continual_memory_and_evo.py), `3` seeds + `gen_0→1`) | `14A` `M4` `29.58%` final, `BWT = -1.00 pp` (`2/3` pos), `+17.78 pp` less tax than `M3`, **`100%` poison block** vs `M5 = 0%`, `40.90 MB` `0.0000 pp` reload; `14B` all `3` mutations exact **`step0 = 0.0`**, `expand_plastic_slots` promoted (`+1.1974` NLL, `0.0 pp` val reg, `40.85 MB`), `adversarial_corrupt` rejected (`shock = 21.22`). | `M4` 6-session stability tax (`-8.89 pp`) > v3.5 `-3.45 pp`; `M4` vs `M5` tied on raw avg (`29.58%` vs `29.86%`, separated by `100%` vs `0%` poison block); `S5_rust = 0.0%`; `14B` discrete target exact `0.0% → 0.0%`. | [exp14 JSON](results/exp14_v4_continual_memory_and_evo.json) · [Fig 15](figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg) |
| **`exp15`** | **v4.0** Tools, Research & 3-Stage Abstention ([exp15_v4_tools_research_and_abstention.py](exp15_v4_tools_research_and_abstention.py)) | `15A` **`100%` (`10/10`)** hostile AST/Rust block, `62.5%` formal probe, `77.8%` AST syntax; `15B` `0%` hallucinated cites, `3/3` guard, live HTTPS arXiv+OpenAlex hybrid trace; `15C` `ECE 0.1209 → 0.0921`, **`0.0%` contradiction hallucination**, Stage-3 `K = 4` lifted strict exact **above raw** (`TrueAssert 57.5 → 60.0%`, `Fixed-Exam 65.0 → 65.8%`). | `15A` curated `proc_valid 88.3 → 96.7%` had `0` tool calls & `json_valid` dropped `75.8 → 23.3%` (`96`-tok cap); zero-shot unseen `tool_math`, offline research & Rust exact `0.0%`. | [exp15 JSON](results/exp15_v4_tools_research_and_abstention.json) · [Fig 16](figures/fig16_exp15_exp16_tools_research_rust_abstention.svg) |
| **`exp16`** | **v4.0** Frozen-Prelude Specialist & WSP v3 ([exp16_v4_specialist_posttrain_and_wsp_calib.py](exp16_v4_specialist_posttrain_and_wsp_calib.py)) | `16A` bit-exact frozen Prelude (`max_diff = 0.0`), `65,297` `<obs>` masked (`0` leaks), `both_clean = True`, AST syntax **`63.6 → 90.0%` (`+26.4 pp`)**, unseen `tool_math` exact `0 → 1.67%` (`JSON 4.17%`), research query rel. **`0 → 30.8%`**, `rust_check:` **`0 → 19`**, `L1 80.0 → 82.2%`; `16B` **`0.000000` FP32 / `2.49%` BF16 leak (`23.7× < W3`)**, `5×` less forgetting; live MPS [philosopher_chat.py](philosopher_chat.py) verified. | `16A` `L2` dipped `67.8 → 60.0%` (`avg 62.2 → 60.4%`), offline research `5.9 → 0.0%` (`11.8%` halluc. blocked), Rust/AI prose exact `0.0%` (`0.02 tok/p`, ~`1,000×` below Chinchilla); `16B` `W4` honest null vs `W0_base` (`p = 0.50`). | [exp16 JSON](results/exp16_v4_specialist_posttrain_and_wsp_calib.json) · [Fig 16](figures/fig16_exp15_exp16_tools_research_rust_abstention.svg) |
| **`exp17`** | **v5.0** `950.60M` H100 Readiness, Live `rustc` RLVR & FP32 Hyper-WSP ([exp17_v5_local_verification.py](exp17_v5_local_verification.py)) | `17A` REAL **`950.60M`** flagship live on M4 Pro (`1.931 GB`, `1.80 GiB` eval VRAM, `0.0` reload, `1.63e-8` live FP32 WSP leak, `5/5` evo Step-0 `0.0`, `bs=1/8/16` `100%` parity); `17B` all `5` stages PASS (`0/192` dead experts, `100%` 50% cursor resume, `100%` MTP, live `rustc 1.99.1` `-0.604` AZR NLL & `5/5` hostile blk, **3-seed `V5HyperAlphaEditWSP` `62.50%` [`+50.0 pp`, s123 `81.25%`] vs `10.4–12.5%`, `nll = 0.1210`, `p = 0.0023` NLL / `p = 0.0346` ex / `p < 1e-6` ep, `<= 1.60e-8` leak = `1.56M×` < `exp16B`, `0.00 pp` forget**, `gen_0→1` + `19.34` corrupt rej, `15/15` MPS chat). | `17B` is a `15.82M` local pre-flight proof (`pure_on_policy_active_groups = 0`, discrete RLVR compile `0.0%`, tiny-proxy MTP `0.81×`); full `2B–32.4B`-tok English/Rust/Reasoning pretraining executes on Colab H100 via [Colab H100 Notebook](notebooks/Philosopher_v5_950M_Colab_H100.ipynb). | [exp17 JSON](results/exp17_v5_local_verification.json) · [Fig 17](figures/fig17_exp17_v5_950m_and_hyper_wsp.svg) |

---

## `500M` Flagship Checkpoints (Hugging Face)

To keep this GitHub repository lightweight, only the original `5.84 MB` `v1.0` seed checkpoint ([checkpoints/brain.pt](checkpoints/brain.pt), immutable SHA-256 `89ff83c1b6c836cba3458cb759e004321409c3da0699d3fa3d275c55214ab1a5`) is tracked in Git. All verified **`v4.0` `501.67M` checkpoints & delta overlays** (`v4/`), all three `v3.0` `500M` `BF16` checkpoints (`v3/`), the `v3.5` Path A continual-memory overlay (`v35/`), and both lossless `superbpe_op_atomic` tokenizers (`V = 8192` for `v4.0`, `V = 4096` for `v3.0`/`v3.5`) are hosted on Hugging Face Hub at **[Manageriii/philosopher-micro-rsi](https://huggingface.co/Manageriii/philosopher-micro-rsi)**:

| Hugging Face Path | Params (Total / Active) | Size (`BF16` / Delta) | MPS Driver VRAM | Key Verified Metrics | Best Use |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`v4/v4_500m_moe_wreath_best.pt`** *(+ `.json`)* | `501.67M` / `67.10M` (`88.33M` `R=2`) | `972.17 MB` | `6.26 GB` | **`63.70%`** avg (`82.22 / 70.00 / 38.89%` = `+12.96 pp` raw / `+7.78 pp` ZD vs `v3 MoE`), Huginn `R1→R2 +6.67 pp`, **`1.3486×`** lossless MTP+PromptLookup, `0.0000 pp` `bs=1/16/32` & reload parity (`seed = 42`, `n = 1`) | **v4.0 flagship reasoning & continual-memory base** |
| **`v4/v4_500m_specialist_best.pt`** *(+ `.json`)* | `501.67M` / `67.10M` (`88.33M` `R=2`) | `972.17 MB` | `5.17 GB` | Bit-exact frozen Prelude (`0.0` drift), **`90.00%`** AST tool syntax (`+26.36 pp`), `30.77%` research relevance, `19` `rust_check:` calls, **`82.22%` `L1`** (`60.37%` avg; `0.0000 pp` reload parity) | **v4.0 Frozen-Prelude tool/research specialist** |
| **`v4/v4_path_a_m4_best_memory_state.pt`** *(+ `.json`)* | `8.98M` (`1.79%`) add-on atop `501.67M` `v4` | **`40.90 MB`** | `6.16 GB` | Best `exp14` `M4` (`seed = 123`, `6` sessions): **`35.42%` `S_final`** (`S1 = 12.5%`, `S3 = 90.0%`, `S4 = 60.0%`, `S6 = 50.0%`, **`BWT = +2.00 pp`**), `60.00%` `fixed_exam`, **`100%` (`42/42`)** poison blocked, `0` rollbacks, `0.0` base drift (`weights_only=True`) | **v4.0 Path A continual-memory delta overlay (mount atop `v4_500m_moe_wreath_best.pt`)** |
| **`v4/v4_evo_gen1_delta.pt`** *(+ `.json`)* | `gen_1` (`4 → 6` plastic slots on `L9–L11`) | **`40.85 MB`** | `6.16 GB` | Zero-shock Evolution Arena winner (`expand_plastic_slots`): exact **`step0 = 0.0`**, **`0.0` Prelude drift**, **`+1.1974` target NLL drop**, `0.0 pp` val regression (`65.0%`), `0.0000 pp` reload parity (`weights_only=True`) | **v4.0 `gen_1` zero-shock architecture evolution delta** |
| **`v4/tokenizer_v4.json`** | `V = 8192` | `750 KB` | — | `100.0%` lossless roundtrip, `23/23` core ops + `17/17` v4 tool/obs atomics single-token | **Shared `v4.0` tokenizer for all `v4/` checkpoints** |
| `v3/v3_500m_dense_latest.pt` *(+ `.json`)* | `503.18M` / `503.18M` | `978 MB` | `7.14 GB` | **`72.22%`** avg (`78.89 / 74.44 / 63.33%`), **`55%/53%` `16-op`**, **`12%/16%` `32-op`**, **`3%/2%` `64-op`**, `-75.00 pp` causal `<think>`, `0.00 pp` FP8 drop (`seed = 42`, `n = 1`) | **Peak pure-reasoning & long-horizon `v3.0` dense flagship** |
| `v3/v3_500m_moe_wreath_latest.pt` *(+ `.json`)* | `500.80M` / `82.42M` | `966 MB` | **`5.24 GB`** | `0/256` dead experts, Wreath v1.2 `100%` locked, `50.74%` avg (`bs = 32`) / **`73.33%` `L1`** at zero-drop `bs <= 8`, **`58.33%`** `unseen_fillers`, **`90.83%`** JSON valid (`seed = 42`, `n = 1`) | **Sparse `v3.0` MoE + Wreath v1.2 research & low-VRAM continuation** |
| `v35/path_a_m4_best_memory_state.pt` *(+ `.json`)* | `8.95M` (`1.79%`) add-on atop `500.80M` MoE | **`43.28 MB`** | **`2.26 GB`** | Best `exp11` `M4` (`seed = 42`): **`34.90%` `S_final`** (`S1 = 56.25%`, `S3 = 45.83%`, `BWT = -4.17 pp`), `52.96%` `L1–L3`, `21.66%` `16-op`, `100%` (`24/24`) poison blocked, `0.0` base drift (`weights_only=True`) | **v3.5 Path A continual-memory delta overlay (mount atop `v3_500m_moe_wreath_latest.pt`)** |
| `v3/philosopher_v3_500m_flagship.pt` *(+ `.json`)* | `503.18M` / `503.18M` | `978 MB` | `7.14 GB` | `75.56%` `L1`, `30.0%` native abstention (`20.0%` `induce:`), **`1.67%` hallucination** with prompt-only `O3` (`0.00 pp` extra `TrueAssert` FP), `0.0` `U2` drift (`seed = 42`, `n = 1`) | **Calibrated `v3.0` contradiction-abstention flagship** |
| `v3/tokenizer_superbpe_op_atomic_v3.json` | `V = 4096` | `351 KB` | — | `100.0%` lossless roundtrip, `23/23` core ops atomic, `1.393×` compression over `V = 1024` | **Shared `v3.0` / `v3.5` tokenizer for `v3/` checkpoints** |
| `brain.pt` *(also in Git at `checkpoints/brain.pt`)* | `1.52M` / `1.52M` | `5.8 MB` | `< 0.5 GB` | `40.00 / 14.44 / 3.33%` (`S10` baseline, audited in `exp0`) | **Historical `v1.0` seed & interactive denoiser** |

---

## Quick Start

### 1. Install & Run Full Verification Suite

```bash
pip install torch pytest scipy
# Optional: only needed if downloading/uploading 500M checkpoints via Hugging Face Hub
pip install huggingface_hub

# Run all verification, integrity, v4.0/v5.0 architecture, and privacy/hygiene test suites
python3 -m pytest tests/ -v

# Regenerate all 17 vector SVG figures directly from results/*.json
python3 scripts/generate_figures.py
```

### 2. Run Philosopher `v4.0` from Hugging Face (`philosopher_chat.py` & Continual Memory)

```bash
# Fast CPU offline self-test (no checkpoint required)
python3 philosopher_chat.py --smoke --offline --device cpu \
  --script "/help ;; /tool calc: 14*17 ;; /tool rust_check: fn add(a: i32, b: i32) -> i32 { a + b } ;; /quit"

# Download v4.0 flagship (or v4/v4_500m_specialist_best.pt) + tokenizer from Hugging Face and launch live REPL
python3 -c '
from huggingface_hub import hf_hub_download
repo = "Manageriii/philosopher-micro-rsi"
print(hf_hub_download(repo_id=repo, filename="v4/v4_500m_moe_wreath_best.pt"))
print(hf_hub_download(repo_id=repo, filename="v4/tokenizer_v4.json"))
'
python3 philosopher_chat.py \
  --v4-ckpt checkpoints_v2/exp12/v4_500m_moe_wreath_best.pt \
  --tokenizer checkpoints_v2/exp12/tokenizer_v4.json \
  --device mps
```

```python
import torch
from huggingface_hub import hf_hub_download
from philosopher_v2.v4_continual_and_evo import load_v4_continual_session

repo_id = "Manageriii/philosopher-micro-rsi"
base_ckpt = hf_hub_download(repo_id=repo_id, filename="v4/v4_500m_moe_wreath_best.pt")
tok_path = hf_hub_download(repo_id=repo_id, filename="v4/tokenizer_v4.json")
mem_ckpt = hf_hub_download(repo_id=repo_id, filename="v4/v4_path_a_m4_best_memory_state.pt")

device = "mps" if torch.backends.mps.is_available() else "cpu"
engine = load_v4_continual_session(
    v4_checkpoint_path=base_ckpt,
    tokenizer_path=tok_path,
    memory_state_path=mem_ckpt,  # enforces SHA-256 base-weight binding + weights_only=True
    device=device,
)
out = engine.generate_with_memory(["fact: Lookup assigned port for Project Cobalt ->"])
print("THINK:", out[0]["think"])
print("ANS:  ", out[0]["ans"])
```

### 3. Load & Run a `500M` `v3.0` Checkpoint from Hugging Face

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

### 4. Mount the `v3.5` Path A Continual-Memory Overlay (`43.28 MB`)

```python
import torch
from huggingface_hub import hf_hub_download
from philosopher_v2.continual_memory import load_path_a_session

repo_id = "Manageriii/philosopher-micro-rsi"
base_ckpt = hf_hub_download(repo_id=repo_id, filename="v3/v3_500m_moe_wreath_latest.pt")
tok_path = hf_hub_download(repo_id=repo_id, filename="v3/tokenizer_superbpe_op_atomic_v3.json")
mem_ckpt = hf_hub_download(repo_id=repo_id, filename="v35/path_a_m4_best_memory_state.pt")

device = "mps" if torch.backends.mps.is_available() else "cpu"
engine = load_path_a_session(
    base_checkpoint_path=base_ckpt,
    tokenizer_path=tok_path,
    memory_state_path=mem_ckpt,  # enforces strict SHA-256 base-weight binding + weights_only=True
    device=device,
)
out = engine.generate_with_memory(["fact: Lookup assigned port for Project Cobalt ->"])
print("THINK:", out[0]["think"])
print("ANS:  ", out[0]["ans"])
```

### 5. Inspect the Historical `v1.0` Seed (`1.52M`) & Interactive Playground

```bash
# Inspect the historical v1.0 10-session scoreboard
python3 run_rsi_session.py --status

# Watch all 40 <MASK> supertokens denoise in parallel (Pass 0 -> Pass 3)
python3 playground.py
```

---

## Study Guides & Documentation Map

* **Full Research Lab Notebook:** [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) — complete `v1.0 → v5.0` methodology, multi-seed tables, paired `t`/`p` tests, and Executive Synthesis across `exp0`–`exp17` (Sections 0–20).
* **v5.0 Frontier Architecture & H100 Scaling Spec:** [docs/v50_frontier_architecture_and_training_spec.md](docs/v50_frontier_architecture_and_training_spec.md) (`48` refs) — `950.60M` `v5_950m_moe_wreath` (Engram, MIRAS-Yaad LaCT, KDA, Gated Attn, Block AttnRes, NorMuon, `V5HyperAlphaEditWSP`, `GSPO-Dr`/`AZR`), `14/14` live-verified HF streaming mirrors, [scripts/v5_benchmark_eval.py](scripts/v5_benchmark_eval.py) `~1B` standard benchmarks, H100 `10h–100h` budgets, and turnkey **[Open in Colab](https://colab.research.google.com/github/Manageriii/philosopher-micro-rsi/blob/main/notebooks/Philosopher_v5_950M_Colab_H100.ipynb)** ([Colab H100 Notebook](notebooks/Philosopher_v5_950M_Colab_H100.ipynb)).
* **v4.0 Research, Architecture & Corpus Blueprint:** [docs/v40_research_and_corpus_blueprint.md](docs/v40_research_and_corpus_blueprint.md) — Prelude-Firewalled Huginn MoE+Wreath, DeltaProduct, Aux-Free MoE, Dynamic YaRN, ReplaySSM MTP, AlphaEdit, Search-R1 `<obs>` masking, and `<= 6.0 GiB` disk budget.
* **v3.5 Continual Memory & Architecture Research Brief:** [docs/v35_architecture_and_memory_research.md](docs/v35_architecture_and_memory_research.md) — `42` primary references covering Titans/MIRAS/LaCT, O-LoRA/AlphaEdit, Plastic MoE, Wake–Sleep anti-poisoning, and `v4.0` upgrades.
* **Formal Ontology Research Brief:** [docs/ontology_research_brief.md](docs/ontology_research_brief.md) — `26` primary KR&R / neuro-symbolic / RSI references and pre-registered `O1/O2/O3` falsification design.
* **Beginner-Friendly PyTorch Study Guides ([learning/00_start_here.md](learning/00_start_here.md)):** `15` hands-on guides (`00` through `14`) with **`39/39` verified runnable CPU snippets** covering fake-thinking audits, looped depth, Muon, Wreath v1.2, stepping-stone RSI, WSP v2, neuro-symbolic ontology, `500M` laptop training, `v3.5` Path A continual memory, `v4.0` ([Guide 12](learning/12_v4_huginn_deltaproduct_auxfree_mtp.md) & [Guide 13](learning/13_v4_rsi_alphaedit_evo_tools_rust.md)), and **`v5.0` `950.60M` Engram/KDA/MIRAS-Yaad/FP32 Hyper-WSP/Live `rustc` RLVR & Colab H100 ([Guide 14](learning/14_v5_950m_engram_kda_hyper_wsp_h100.md))**.
* **Vector Figures ([figures/](figures/)):** `17` JSON-driven, Chrome-DOM-audited SVGs (`fig1`–`fig17`) with `0` overlapping or clipped text nodes.
* **Turnkey Local CLI:** [philosopher_chat.py](philosopher_chat.py) — supports both `v4` (`--v4-ckpt`) and `v5` (`--v5-ckpt`, `--wsp-hypernet`, `--v5-smoke`) with `/ask`, `/tool`, `/teach`, `/correct`, `/read`, `/research`, `/sleep`, `/wsp`, `/wsp-hyper`, `/rustc`, `/azr`, `/evolve`, `/memory`.
* **Machine-Readable Verification Manifest:** [results/verification_summary.json](results/verification_summary.json).
* **Hugging Face Publishing Script:** [upload_to_hf.py](upload_to_hf.py) (uses local `hf auth login` credentials with zero hardcoded secrets or home paths).

---

## Repository Layout

```text
philosopher-micro-rsi/
├── README.md                              # Project overview (v1.0->v5.0 published)
├── LAB_NOTEBOOK.md                        # Complete multi-seed lab notebook (Sections 0–20)
├── MODEL_CARD.md                          # Historical v1.0 1.52M starter model card
├── philosopher_chat.py                    # Turnkey v4.0 / v5.0 local CLI (/wsp-hyper, /rustc, /azr, ...)
├── upload_to_hf.py                        # Privacy-checked v3.0 / v3.5 / v4.0 / v5.0 Hugging Face Hub uploader
├── v5_train_h100.py                       # H100 WSD pretrain/mid-train + pinned prefetch + rolling cursor resume
├── v5_rlvr_and_wsp_train.py               # GSPO-Dr + AZR-Rust RLVR & V5HyperAlphaEditWSP trainer
├── notebooks/
│   └── Philosopher_v5_950M_Colab_H100.ipynb  # Turnkey 9-cell Colab H100 80 GB training & benchmark notebook
├── docs/
│   ├── ontology_research_brief.md         # Formal ontology & neuro-symbolic RSI brief (26 refs)
│   ├── v35_architecture_and_memory_research.md  # v3.5 Path A memory & v4.0 audit (42 refs)
│   ├── v40_research_and_corpus_blueprint.md     # v4.0 architecture, corpus & disk budget blueprint
│   └── v50_frontier_architecture_and_training_spec.md  # v5.0 950.60M H100 & M4 Pro spec (48 refs)
├── philosopher/                           # Historical v1.0 1.52M codebase (frozen baseline)
├── philosopher_v2/                        # v2.0–v5.0 modules (v5_model, v5_memory_wsp_evo, v5_data_stream,
│                                          #   v5_rust_azr_verifier, v4_model, DeltaProduct, Huginn, MTP,
│                                          #   AlphaEdit WSP/continual/evo, tool_sandbox, research_tools, ...)
├── exp0_audit.py ... exp17_v5_local_verification.py  # 20 reproducible experiment scripts
├── results/                               # Strict finite JSON artifacts (exp0–exp17 + verification_summary.json)
├── figures/                               # 17 Chrome-verified publication SVG figures (fig1–fig17)
├── scripts/                               # generate_figures.py, rustc_compile_runner.py & v5_benchmark_eval.py
├── learning/                              # 15 beginner PyTorch guides (39/39 verified CPU snippets)
├── tests/                                 # 30 automated pytest suites (292/292 passing; CPU + MPS, hygiene, integrity)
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
