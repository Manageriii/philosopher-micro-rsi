# Research Lab Notebook: `Philosopher v1.0 → v5.0` (`philosopher-micro-rsi`)

> **Project Goal:** Investigate seven flagship questions for compact-to-flagship (`0.5M–950.60M` parameter) reasoning models developed locally on a single 24 GB Apple Silicon laptop and scaled for cloud H100 pretraining:
> 1. **Parameter & Token Efficiency (Phase 1, `exp1`–`exp3`):** What architectural, tokenization, supervision, and optimization levers pack maximum verifiable reasoning capability per parameter and per `100K` tokens?
> 2. **Genuine Recursive Self-Improvement & Reliability (Phase 2, `exp4`–`exp5`):** Can a `1.5M` model climb reliably beyond its bootstrap distribution via verified self-play—beating a compute-matched fixed-data control across `>= 5` seeds—with causal `<think>` traces, calibrated abstention, and test-time compute scaling?
> 3. **Scaling to `10M–50M` & Saturated `12M` RSI (Phase 3, `exp6`):** How do reasoning, compositional OOD generalization, curated-trace grounding, saturated-bootstrap RSI, and calibration scale from `1.5M` to `50M` parameters within 24 GB unified memory?
> 4. **Solving the v2.0 Open Frontiers (Phase 4 / v3.0, `exp7`–`exp10`):** Can skill-routed Weight-Space Programming (`exp8`), formal neuro-symbolic ontology (`exp10`), high-yield stepping-stone RSI & native verify-then-abstain (`exp7`), and `500M` Full-Attention MoE+Wreath / Dense scaling (`exp9`) break the remaining v2.0 ceilings under strict 5-seed falsification?
> 5. **Continual Test-Time Memory on Frozen `500M` MoE+Wreath (Phase 5 / v3.5, `exp11`):** Can a lightweight (`1.79%`, `43.28 MB`), zero-drift Path A Wake–Sleep memory overlay learn new facts and idioms live across sequential sessions, persist via `weights_only=True`, and block self-poisoning without mutating a single base weight?
> 6. **Next-Gen `501.67M` Architecture, AlphaEdit WSP/Memory, Zero-Shock Evolution, Sandboxed Tools/Research, 3-Stage Abstention & Frozen-Prelude Specialist Post-Training (Phase 6 / v4.0, `exp12`–`exp16`):** Can a Prelude-Firewalled Huginn Recurrent MoE+Wreath (`501.67M`) with DeltaProduct (`n_h = 2`), Aux-Loss-Free MoE, Dynamic YaRN, and lossless ReplaySSM MTP (`D = 2`) combine with AlphaEdit null-space projection, zero-shock architecture evolution, AST/Rust/live-research tools, unified 3-stage abstention, and a turnkey local CLI (`philosopher_chat.py`) within a `<= 6.0 GiB` disk budget and `<= 6.5 GiB` MPS driver VRAM—under zero-hype multi-seed falsification?
> 7. **Frontier `950.60M` H100 Architecture Readiness, Native 4-Level Memory, Live `rustc` RLVR & FP32 Hypernetwork AlphaEdit WSP (Phase 7 / v5.0 Local Pre-H100 Proof, `exp17`):** Can a `950.60M` flagship (`v5_950m_moe_wreath`: DeepSeek `Engram` + `MIRAS-Yaad LaCT` LMM + `KDA` + Gated Attention + `Block AttnRes` + `E = 64, K = 4` MoE + `NorMuon`) run live on a 24 GB M4 Pro (`< 2.0 GB` checkpoint, `< 5 GiB` eval VRAM, `0.0` reload & 5-mutation Step-0 parity), verify all 5 WSD/Mid-Train/Live-`rustc`-RLVR/WSP/Continual-Evo stages end-to-end on a `15.82M` proxy, and **solve `exp16B`'s one-shot WSP gap** via FP32 factor-space `V5HyperAlphaEditWSP` (`< 1e-6` live keep leak, `0.00 pp` keep forgetting) before spending a single Colab H100 credit?
>
> **Reporting Standard:** Every figure and table is derived programmatically from raw JSON logs in `results/` with multi-seed `mean ± std [min, max]`, two-sided paired `t`-tests, exact seed outliers, and explicit negative/null results. No single-seed cherry-picking; no hidden failures.

---

## 0. Historical Baseline: `Philosopher v1.0` (`S0 → S10`)

`Philosopher v1.0` ([philosopher/brain.py](philosopher/brain.py), `1,521,659` parameters, `6,121,187 B` / `5.84 MB` in immutable [checkpoints/brain.pt](checkpoints/brain.pt)) combines a claimed "40-layer core + 4 specialist layers" encoder–decoder, Dual-Gear `Wreath-KDA`, digit-invariant `Engram` 2-gram memory, and 4-pass parallel block diffusion (`28`-token `<think>` + `12`-token `<ans>` = `40` supertokens) trained with a `Challenger–Solver` loop ([philosopher/rsi_engine.py](philosopher/rsi_engine.py)) over `10` sessions logged in [vault/rsi_state.json](vault/rsi_state.json).

| Session | Vault Size | Self-Play Wins | `L1` Exact (%) | `L1` Slot (%) | `L2` Exact (%) | `L3` Exact (%) | `ai_think` Concept (%) | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Birth (`S0`)** | `5,250` | `0` | `20.00` | `60.67` | `10.00` | `4.44` | `14.66` | Bootstrap `L1` + curated init |
| **`S1`** | `5,666` | `66` | `22.22` | `58.54` | `6.67` | `2.22` | `19.67` | `66/240` solved (`48` frontier) |
| **`S3`** | `6,483` | `183` | `33.33` | `65.55` | `10.00` | `1.11` | `26.20` | `61/240` solved (`30` frontier) |
| **`S7`** | `7,000` | `414` | `38.89` | `70.12` | `15.56` | `2.22` | `28.29` | `55/240` solved |
| **`S8`** | `7,069` | `483` | `33.33` | `66.77` | `16.67` | `4.44` | `25.83` | `L1` dip; `L2/L3` bump |
| **`S9`** | `7,149` | `563` | **`40.00`** | `71.65` | `14.44` | `3.33` | **`28.32`** | Best `L1`; `80/240` solved |
| **`S10`** | `7,209` | `623` | **`40.00`** | `71.65` | `14.44` | `3.33` | `28.32` | Elitist rollback triggered; `current_level` stuck at `1` (`< 70%` unlock); `snap_box_ready = False` |

`v1.0` doubled `L1` exact match (`20.00% → 40.00%`), but stalled permanently below the `70%` frontier unlock threshold while `L3` regressed (`4.44% → 3.33%`). Phase 0 audited why.

---

## 1. Phase 0: Forensic Audit of `Philosopher v1.0` (`exp0_audit.py`)

**Artifact:** [results/exp0_baseline_audit.json](results/exp0_baseline_audit.json) · **Figure:** [figures/fig1_phase0_v1_audit.svg](figures/fig1_phase0_v1_audit.svg) · **Independent Verification:** `tests/test_v1_baseline_integrity.py` & `tests/test_exp0_audit_integrity.py` (`0.000000 pp` exact reproduction via standalone forward hooks).

### 1.1 Pre-Registered Audit Questions
1. Does [checkpoints/brain.pt](checkpoints/brain.pt) reproduce the `S10` scoreboard deterministically on both Apple Silicon `MPS` and `CPU`, and with batched == unbatched parity?
2. Does `vault/fixed_exam.json` leak into `vault/knowledge_vault.jsonl` (exact prompts, rule functional classes, or curated near-duplicates)?
3. Do Encoder Layers 1–19 perform real sequence mixing and feed Layer 20?
4. Are `v1.0`'s `<think>` traces causally used by `<ans>`, and are the `623` self-play wins mathematically valid?

### 1.2 Exact Reproduction & Seven Verified Defects (Bugs #1–#7)

| Bug # | Code Location | Verified Quantitative Finding (`results/exp0_baseline_audit.json`) | Impact on `v1.0` |
| :---: | :--- | :--- | :--- |
| **#1** | `philosopher/brain.py` L190–209, L478–484 | **Pointwise Fake Depth + Disconnected `h_deep`:** Encoder Layers 1–19 have Jacobian max off-diagonal norm = **`0.0`** and finite-difference cross-token delta = **`0.0`** (actual receptive field = **`4`** tokens from `prompt_conv_local` vs `114` claimed in docstring; learned `mHC` scales collapsed to `0.0055–0.0127`). Layer 20 ignores `h_deep` (`grad_wrt_h_deep = None`), leaving **`97.73%`** of `h_deep` prefix positions with exact **`0.0`** gradient in algebraic mode. | `151,827` params (`9.98%`) burn compute with zero sequence mixing; zeroing `h_deep` changes `L1` by only `-2.22 pp` and *raises* `L2` by `+3.33 pp`. |
| **#2** | `philosopher/brain.py` L42–65, L505–568; `rsi_engine.py` L439–440 | **Unlocked Signed Swap-Box, Subgroup Clock Collapse & Unmasked Pad Dilution:** After 10 sessions, `snap_box_ready = False` (`lam_box = 0.217 < 0.220`). Swap matrices carry heavy negative mass (`mean_negative_entry_mass = 0.735`, `27.14%` of matrices with entries `< -0.1`), so forcing `snap_swap=True` crashes `L1` by **`-27.78 pp`** (`40.00% → 12.22%`). Monolithic `30°` clock collapsed into $`\mathbb{Z}_4`$ (`85.90%` of L1 ticks in `{0°, 90°, 180°, 270°}`, `8,086` ticks piled at tick `6 = 180°`). Unmasked padding diluted `box_mag` and `clk_mag` by **`1.638×`** on `L1` (`38.96%` pad) and **`1.367×`** on `L2` (`26.87%` pad); prose batches further diluted running magnets with `0.0`. | Swap-box never locked; clock lost $`\mathbb{Z}_3`$ resolution; magnet gates fired on pad-diluted noise. |
| **#3** | `philosopher/rsi_engine.py` L361, L529, L556–588 | **Self-Play Reward Hacking (`max(wins, key=len)`):** Verifier checked only `<ans>` and picked the longest `<think>` string among winning rollouts. Across all `623` self-play discoveries (`100%` answer-correct), **`220 / 623` (`35.31%`) had invalid `<think>` traces**: **`87.23%`** invalid on `induce:` (`82/94`), `28.36%` on `py:` (`76/268`), `23.75%` on `story:` (`62/261`). Failure modes: `109` directly contradicted `<ans>`, `37` wrong rule, `24` parity/state contradiction, `20` wrong intermediate state, `16` gibberish, `9` unknown rule, `5` initial-state echo. Also `running_ans_acc` reset to hardcoded `0.72` every session (`L361`), and mixed-chunk `ai_verifiable` ran in algebraic mode (`L529`). | Self-play trained the model on `220` verified-answer hallucinated chains of thought; on greedy `fixed_exam` wins, `19.44%` of `L1` (`7/36`) and `38.46%` of `L2` (`5/13`) still hallucinated `<think>`. |
| **#4** | `philosopher/brain.py` L669–713 | **Causally Epiphenomenal `<think>` in Passes 1–3:** Masking, zeroing, batch-shuffling, 3-seed randomizing Zone 0 `y_locked`, OR blocking `Zone 1 → Zone 0` attention on Passes 1–3 shifts `L1` by **`0.00 pp`** (`40.00% → 40.00%`, only `1.1–3.3%` answer flips). Zeroing both `y` and `z` on Zone 0 yields `41.11%` (`+1.11 pp`). Blocking `Zone 1 → Zone 0` attention on **Pass 0 alone** (before any `<think>` token exists) collapses `L1` by **`-32.22 pp`** (`40.00% → 7.78%`). Pass trajectory barely changes from Pass 0 to Pass 3 (`L1: 38.89% → 40.00%`, `L2: 14.44% → 14.44%`, `L3: 4.44% → 4.44%`), with `91.1–94.5%` of tokens already confidence-locked after Pass 0. | `<ans>` reads latent Pass-0 `NCM` concept slots directly from `p_state` and ignores the readable `<think>` text generated on Passes 1–3. |
| **#5** | `vault/fixed_exam.json`, `philosopher/rsi_engine.py` | **Hidden Functional Overlap, Rule Ambiguity & `ai_think` Duplicates:** Exact prompt leakage is **`0/270`** (`seed=9999` cannot collide with session seeds $`1000s + 7`$). However, `induce:` functional-class overlap is `100.0%` on `L1` (`32/32`), `20.59%` bootstrap / `61.76%` unique (`70.59%` any consistent) self-play on `L2` (`21–24/34`), and `12.50%` bootstrap / `25.00%` self-play on `L3` (`8/32`). Worse, **`induce:` exam prompts are mathematically ambiguous** (multiple distinct rules fit both demos): `1/32` (`3.12%`) on `L1`, `3/34` (`8.82%`) on `L2`, and **`9/32` (`28.12%`) on `L3`**. Finally, `ai_think` has **`42/80` within-exam duplicate prompts** and `29/80` near-duplicates (`Jaccard >= 0.70`, max `0.9016`) vs the vault (contradicting `README.md` L56). | `L3 induce:` exact match has a `28.12%` irreducible ambiguity noise floor; `v2.0` needs strict zero-leakage OOD rule splits and unique-solution filtering. |
| **#6** | `philosopher/rsi_engine.py` L632–635 | **Rollback State-Flag Desync:** Session `S10` rolled back model weights to `S9` (`post_tot < pre_tot`) without rolling back `state["snap_clk_ready"]` (`False → True`). Re-evaluating `brain.pt` with `snap_clk=False` reproduces all 7 `S10` numbers to **`0.000000 pp`** (`40.00 / 14.44 / 3.33%`), whereas using saved `rsi_state.json` flags (`snap_clk=True`) gives `40.00 / 14.44 / 4.44%` (`+1.11 pp` on `L3`, `+0.31 pp` on `L1` slot) identically on `MPS` and `CPU`. | State metadata and weights drifted out of sync on rejected sessions. |
| **#7** | `philosopher/brain.py` L488–490 | **Batched != Unbatched `prose_mode` Bug:** `stride = max(1, Lp // 16)` uses batch-padded `Lp`, sampling different positions (including left-pad slots) at `B > 1` vs `B = 1`. Algebraic `L1/L2/L3` have exact `0/90` parity, but `ai_think` diverges on **`48/80` rows** (`max_logit_diff = 7.963`, shifting concept score **`28.32% → 23.85%`**, **`-4.46 pp`**). | `v1.0` `ai_think` scores depend on batch padding length. |

### 1.3 Same-Checkpoint Component & `<think>` Causal Ablations (`brain.pt`, `S10` Saved Flags)

| Ablation Intervention | `L1` Exact (%) | `ΔL1` (pp) | `L1` Ans Flip (%) | `L2` Exact (%) | `L3` Exact (%) | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Intact Baseline (`snap_clk=True`)** | `40.00` (`36/90`) | `0.00` | `0.0` | `14.44` | `4.44` | Reference (`L1`: `induce 9.38%`, `py 56.00%`, `story 57.58%`) |
| `think_masked_y_passes_1_3` | `40.00` | **`0.00`** | `1.1` | `14.44` | `4.44` | `<think>` tokens ignored by `<ans>` |
| `think_zeroed_y_passes_1_3` | `40.00` | **`0.00`** | `1.1` | `14.44` | `4.44` | Same: zero causal drop |
| `think_shuffled_batch_y_passes_1_3` | `40.00` | **`0.00`** | `3.3` | `14.44` | `4.44` | Swapping another prompt's `<think>` changes `0.00 pp` |
| `think_random_y_passes_1_3` (3 seeds) | `40.00 ± 0.00` | **`0.00`** | `1.1` | `14.44` | `4.44` | Random tokens in `<think>` change `0.00 pp` |
| `think_attn_blocked_passes_1_3_only` | `40.00` | **`0.00`** | `1.1` | `15.56` | `4.44` | Blocking `Zone 1 → Zone 0` on Passes 1–3 changes `0.00 pp` |
| `think_attn_blocked_pass0_only` | **`7.78`** | **`-32.22`** | `64.4` | `4.44` | `1.11` | Pass-0 latent NCM slots (pre-`<think>`) carry the whole effect |
| `specialist_bank_bypassed` (`99,460` p) | `40.00` | **`0.00`** | `17.8` | `15.56` (`+1.11`) | `4.44` | Dead weight on `L1–L3` (`6.54%` of params) |
| `clk_final_zeroed` | `41.11` | **`+1.11`** | `7.8` | `14.44` | `3.33` | Collapsed `v1.0` clock readout adds slight noise on `L1` |
| `h_deep_zeroed` (`151,827` p) | `37.78` | `-2.22` | `17.8` | `17.78` (`+3.33`) | `3.33` | Pointwise L1–19 barely contributes |
| `engram_zeroed` | `36.67` | `-3.33` | `13.3` | `13.33` | `2.22` | Small positive contribution |
| `dec_micro_bypassed` / `moe_experts_zeroed` | `27.78` | `-12.22` | `57.8` / `48.9` | `8.89` / `12.22` | `2.22` / `0.00` | Active decoder compute |
| `snapped_both` / `snapped_swap_only` | **`12.22`** | **`-27.78`** | `84.4` | `4.44` | `1.11` | Confirms signed swap-box never converged |
| `swap_gear_identity` | **`7.78`** | **`-32.22`** | `86.7` | `6.67` | `1.11` | Continuous Layer-20 swap channel *is* load-bearing |
| `box_heads_zeroed` / `both_gears_zeroed` | **`0.00`** | **`-40.00`** | `100.0` | `0.00` | `1.11` | Layer-20 memory slots carry almost all state |

Additionally, `base_emb` and `base_head` are untied (`max_abs_diff = 4.586`), wasting `108,288` parameters (`7.12%` of total), and `v1.0` runs `350` batched exam prompts in `271.7 ms` on `MPS` (`0.78 ms/prompt`) vs `949.8 ms` on `CPU` (`2.71 ms/prompt`), while unbatched `B = 1` is faster on `CPU` (`10.61 ms` vs `46.25 ms` on `MPS` due to Python/MPS kernel launch overhead).

---

## 2. Phase 1 — Experiment 1: Parameter-Efficiency Ablation Ladder & Looped Recursive Depth (`exp1_param_efficiency.py`)

**Artifact:** [results/exp1_param_efficiency.json](results/exp1_param_efficiency.json) (`69` runs, `69` checkpoints in `checkpoints_v2/exp1/`, `zero_leakage_verified = True`) · **Figure:** [figures/fig2_exp1_param_efficiency.svg](figures/fig2_exp1_param_efficiency.svg) · **Verification:** `tests/test_exp1_results_integrity.py` (`0.0000 pp` exact CPU reload parity on MPS-trained checkpoints).

> **Metadata Provenance Note:** Top-level `part1a_token_budget` in `results/exp1_param_efficiency.json` reads `500000` (default flag overwritten when Part 1B resumed via `--part 1b`). Verified per-run `train.consumed_tokens` is **`1,501,173–1,501,570` (`1.50M` tokens)** for all `24` Part 1A runs and **`1,000,079–1,001,294` (`1.00M` tokens)** for all `45` Part 1B runs. All numbers below cite actual consumed tokens.

### 2.1 Pre-Registered Hypotheses
* **H1A (Component Pruning):** Replacing `v1.0`'s sparse `LatentMoE`, `SpecialistBank`, untied embeddings, and pointwise layers with tied embeddings and dense `SwiGLU` at matched `~1.52M` params will improve average `L1–L3` exact accuracy.
* **H1B (Looped Weight-Sharing):** At fixed parameter budgets (`0.5M`, `1.5M`, `3.0M`) and fixed `1.00M` training tokens, looping `2` wider unique DeltaNet+Attention blocks `4×` or `6×` (`8L` or `12L` effective depth) will outperform `4`-layer unshared stacks—and a smaller looped model will match or beat a larger unshared model.

### 2.2 Part 1A: Component Ablation Ladder (`n = 3` Seeds `[42, 123, 2026]`, `~1.52M` Params, `1.50M` Actual Tokens, Block Diffusion)

| Variant | Params | `L1` Exact (%) | `L2` Exact (%) | `L3` Exact (%) | `Avg(L1–L3)` (%) `[min, max]` | `OOD-2op` (%) | Change vs `V0` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V0_v1_repro` | `1,543,394` | `17.41 ± 4.49` | `4.81 ± 1.70` | `5.56 ± 1.93` | `9.26 ± 1.70` `[7.78, 11.11]` | `0.37 ± 0.64` | `0.00 pp` |
| `V1_fix_enc_mixing` | `1,526,258` | `17.78 ± 5.09` | `3.70 ± 1.70` | `2.59 ± 0.64` | `8.03 ± 1.50` `[6.67, 9.63]` | `0.00 ± 0.00` | `-1.23 pp` |
| `V2_tied_lean_proj` | `1,534,774` | `17.78 ± 4.01` | `6.67 ± 1.93` | `5.19 ± 1.70` | `9.88 ± 2.10` `[8.15, 12.22]` | `0.37 ± 0.64` | `+0.62 pp` |
| `V3_no_engram` | `1,530,677` | `16.30 ± 1.28` | `8.89 ± 3.85` | `4.44 ± 2.23` | `9.88 ± 2.14` `[7.41, 11.11]` | `0.37 ± 0.64` | `+0.62 pp` |
| **`V4_dense_swiglu`** | `1,536,694` | **`19.26 ± 7.81`** | **`10.00 ± 2.22`** | `6.67 ± 2.94` | **`11.97 ± 2.17`** `[10.37, 14.44]` | **`0.74 ± 0.64`** | **`+2.71 pp`** |
| `V5_no_specialist` | `1,517,362` | `14.44 ± 3.85` | `5.55 ± 1.93` | `6.30 ± 2.31` | `8.77 ± 1.75` `[7.41, 10.74]` | `0.00 ± 0.00` | `-0.49 pp` |
| `V6_prenorm_res` | `1,534,754` | `13.70 ± 0.64` | `6.30 ± 2.31` | `5.18 ± 1.29` | `8.39 ± 1.07` `[7.77, 9.63]` | `0.37 ± 0.64` | `-0.87 pp` |
| **`V7_clean_minimal`** | `1,519,645` | `13.33 ± 2.23` | `7.78 ± 2.94` | **`9.63 ± 1.70`** | `10.25 ± 1.30` `[8.89, 11.48]` | **`0.74 ± 0.64`** | `+0.99 pp` |

* **Takeaway (Part 1A):** Replacing `LatentMoE` with **Dense SwiGLU** (`V4`) delivered the largest single-step jump (`+2.71 pp` over `V0`, doubling `L2` from `4.81% → 10.00%`). Removing Engram, SpecialistBank, LatentMoE, and AttnRes altogether (`V7_clean_minimal`) still beat `V0` (`10.25%` vs `9.26%`) and led `L3` (`9.63 ± 1.70%`). Honest negative: fixing encoder mixing alone (`V1: 8.03%`) without untied-embedding reinvestment (`V2: 9.88%`) slightly underperformed `V0` under `n = 3` variance, and all 4-pass block-diffusion variants stayed around `8–12%` avg with `AdamW` at `1.50M` tokens.

### 2.3 Part 1B: Scale × Recursive Depth Showdown (`n = 5` Seeds `[42, 123, 777, 999, 2026]`, `1.00M` Tokens, Pure DeltaNet+Attn AR, `use_wreath=False`)

| Scale & Topology | Params (`d_model`) | `L1` Exact (%) | `L2` Exact (%) | `L3` Exact (%) | `Avg(L1–L3)` (%) `[min, max]` | `OOD-2op` (%) | Cap / 1M Params |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5M_unshared_4L` | `499,320` (`96`) | `21.11 ± 2.60` | `1.11 ± 0.78` | `2.00 ± 0.93` | `8.08 ± 1.15` `[7.04, 9.63]` | `0.44 ± 0.61` | `16.17 ± 2.31` |
| `0.5M_looped_2x4` | `501,384` (`128`) | `23.78 ± 4.05` | `6.67 ± 3.24` | `3.11 ± 1.65` | `11.18 ± 2.30` `[8.15, 13.70]` | `0.67 ± 0.99` | `22.31 ± 4.59` |
| **`0.5M_looped_2x6`** | `501,896` (`128`) | `25.78 ± 5.63` | `6.67 ± 2.08` | `2.66 ± 1.68` | **`11.70 ± 2.10`** `[9.26, 14.81]` | `1.78 ± 2.02` | **`23.32 ± 4.19`** |
| `1.5M_unshared_4L` | `1,522,128` (`160`) | `23.33 ± 3.43` | `1.33 ± 1.45` | `0.67 ± 0.61` | `8.45 ± 1.09` `[7.41, 9.63]` | `2.00 ± 1.65` | `5.55 ± 0.72` |
| **`1.5M_looped_2x4`** | `1,496,112` (`224`) | **`29.33 ± 5.37`** | **`12.22 ± 2.83`** | `4.89 ± 3.11` | **`15.48 ± 0.31`** `[15.18, 15.93]` | `1.55 ± 1.27` | `10.35 ± 0.21` |
| `1.5M_looped_2x6` | `1,497,008` (`224`) | `26.89 ± 3.18` | `10.44 ± 2.02` | **`6.00 ± 2.43`** | `14.45 ± 1.91` `[12.22, 16.30]` | `1.55 ± 1.68` | `9.65 ± 1.28` |
| `3.0M_unshared_4L` | `3,016,608` (`240`) | `21.11 ± 2.08` | `1.55 ± 1.27` | `0.89 ± 0.93` | `7.85 ± 0.96` `[6.30, 8.89]` | `0.44 ± 0.61` | `2.60 ± 0.32` |
| `3.0M_looped_2x4` | `3,001,296` (`320`) | `23.78 ± 6.21` | `8.89 ± 1.57` | `2.66 ± 0.61` | `11.78 ± 2.49` `[8.52, 15.18]` | `2.00 ± 0.93` | `3.93 ± 0.83` |
| `3.0M_looped_2x6` | `3,002,576` (`320`) | `25.33 ± 4.33` | `9.33 ± 1.68` | `3.33 ± 1.36` | `12.66 ± 1.51` `[10.74, 14.44]` | **`2.22 ± 1.11`** | `4.22 ± 0.50` |

* **Paired 5-Seed Statistical Proof (`Avg(L1–L3)`):**
  * `1.5M_looped_2x4` vs `1.5M_unshared_4L`: **`+7.03 pp`**, $`t = 12.50,\ p = 0.000236`$ (`5/5` wins; `L2` jumps `9.2×` from `1.33% → 12.22%`, tiny cross-seed std `±0.31 pp`!).
  * `1.5M_looped_2x4` vs `3.0M_unshared_4L`: **`+7.63 pp`**, $`t = 19.14,\ p = 0.000044`$ (`5/5` wins).
  * `0.5M_looped_2x6` vs `1.5M_unshared_4L`: **`+3.26 pp`**, $`t = 3.42,\ p = 0.0269`$ (`5/5` wins); vs `3.0M_unshared_4L`: **`+3.85 pp`**, $`t = 3.73,\ p = 0.0202`$ (`5/5` wins) — a **`6×` smaller (`0.50M`)** looped model beats a `3.02M` unshared model and achieves **`23.32`** capability per 1M params (`9.0×` higher than `3.0M_unshared_4L`'s `2.60`)!
  * `3.0M_looped_2x6` vs `3.0M_unshared_4L`: **`+4.81 pp`**, $`t = 7.27,\ p = 0.00190`$ (`5/5` wins).
  * `1.5M_looped_2x4` vs `1.5M_looped_2x6`: `+1.03 pp` ($`t = 1.24,\ p = 0.282`$, `3/5` wins — statistically indistinguishable; `2x4` is faster and tighter in variance).
* **Honest Negative Result (`3.0M` Under-Training at `1.0M` Tokens):** Scaling from `1.5M` to `3.0M` at a fixed `1.00M`-token budget **hurt** accuracy: `1.5M_looped_2x4` beat `3.0M_looped_2x4` by **`+3.70 pp`** ($`t = 3.56,\ p = 0.0236`$, `5/5` wins), and `3.0M_unshared_4L` (`7.85%`) even trailed `0.5M_unshared_4L` (`8.08%`). At `~0.33` tokens/parameter (`3.0M` params / `1.0M` tokens), unshared `3.0M` matrices are severely under-trained; weight-sharing amplifies gradient reuse per parameter across `4–6` passes.
* **Precision Compatibility (`seed=42` `L1` Exact):** Zero degradation under `BF16` and software IEEE `FP8 E4M3` (`fp8_sim`):
  * `1.5M_looped_2x4`: `27.78%` (`FP32`) → `28.89%` (`BF16`) → `28.89%` (`FP8_sim`).
  * `1.5M_looped_2x6`: `31.11%` (`FP32`) → `31.11%` (`BF16`) → `31.11%` (`FP8_sim`).
  * `1.5M_unshared_4L`: `18.89%` (`FP32`) → `18.89%` (`BF16`) → `18.89%` (`FP8_sim`).

---

## 3. Phase 1 — Experiment 2: Extreme Token-Efficiency Curves (`exp2_token_efficiency.py`)

**Artifact:** [results/exp2_token_efficiency.json](results/exp2_token_efficiency.json) (`70` runs = `14` variants × `5` seeds `[42, 123, 777, 999, 2026]` × `4` milestones `[50K, 150K, 500K, 1.5M]` tokens on `looped_2x4`, `zero_leakage_verified = True`) · **Figure:** [figures/fig3_exp2_token_efficiency.svg](figures/fig3_exp2_token_efficiency.svg) · **Verification:** `tests/test_exp2_results_integrity.py` (`0.0000 pp` exact CPU reload parity; `0` curated leaks).

### 3.1 Pre-Registered Hypotheses
* **H2A (Tokenization):** Operator-atomic compression (`superbpe_op_atomic`, `philosopher_v1`) will dramatically outperform plain `bpe` and `byte` at matched token budgets (`1.50M` tokens).
* **H2B (Supervision Density):** Dense intermediate state probes (`sup_intermediate_state`) will beat `<think>+<ans>`, which will beat `<ans>`-only.
* **H2C (Optimizer & Curated Bridge):** Orthogonalized momentum (`Muon` on 2D hidden matrices + `AdamW` on 1D/embeddings) will accelerate token efficiency over `AdamW`; mixing zero-leakage local curated traces (`2,771` train / `251` test, `max_jaccard_train_vs_exam = 0.6984 < 0.70`, `0` exact or near-dup leaks) will preserve or lift procedural capability.
* **H2D (Active Frontier Sampling):** Goldilocks (`20%–75%` solve-rate targeting) will outperform Uniform sampling in tokens-to-target even under offline SFT. *(Result: **Falsified / Null under offline SFT** — see below!)*

### 3.2 Complete 5-Seed Learning Curves (`Avg(L1–L3)` % Across `50K → 1.5M` Tokens)

| Axis & Variant | Vocab / Params | `B/tok` | `@50K` | `@150K` | `@500K` | `@1.5M` `Avg(L1–L3)` `[min, max]` | `@1.5M` `L1 / L2 / L3` (%) | `OOD-2op` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2A** `tok_byte` | `264` / `1.33M` | `1.124` | `0.00` | `0.00 ± 0.00` | `0.00 ± 0.00` | **`0.00 ± 0.00`** `[0.00, 0.00]` | `0.00 / 0.00 / 0.00` | `0.22 ± 0.50` |
| **2A** `tok_bpe` | `1024` / `1.50M` | `2.302` | `0.00` | `0.07 ± 0.17` | `0.22 ± 0.20` | `8.59 ± 1.32` `[6.67, 10.00]` | `17.56 / 5.11 / 3.11` | `0.67 ± 0.61` |
| **2A** `tok_superbpe_op_atomic` | `1024` / `1.50M` | `2.967` | `0.00` | `1.41 ± 0.48` | `4.14 ± 1.39` | **`16.08 ± 3.08`** `[11.85, 20.37]` | `28.67 / 14.67 / 4.89` | **`3.33 ± 1.57`** |
| **2A** `tok_philosopher_v1` | `846+14` / `1.56M` | `3.212` | `0.00` | `1.63 ± 0.33` | `6.89 ± 2.37` | **`19.63 ± 1.08`** `[18.52, 21.11]` | `36.00 / 16.45 / 6.45` | `2.89 ± 2.02` |
| **2B** `sup_ans_only` | `1024` / `1.50M` | `3.826` | `0.00` | `0.30 ± 0.31` | `2.00 ± 0.33` | `7.19 ± 3.21` `[4.07, 12.59]` | `13.33 / 5.56 / 2.67` | `1.55 ± 0.99` |
| **2B** `sup_think_plus_ans` | `1024` / `1.50M` | `2.967` | `0.00` | `1.48 ± 0.74` | `4.96 ± 1.86` | `17.19 ± 1.97` `[14.08, 19.26]` | `31.56 / 14.22 / 5.78` | `2.67 ± 2.56` |
| **2B** `sup_self_distill` | `1024` / `1.50M` | `2.967` | `0.00` | `1.41 ± 0.88` | `7.70 ± 2.23` | `18.52 ± 2.54` `[14.45, 21.11]` | `33.78 / 14.67 / 7.11` | `1.78 ± 0.99` |
| **2B** **`sup_intermediate_state`** | `1024` / `1.51M` | `2.967` | `0.00` | `0.96 ± 0.62` | `7.41 ± 1.76` | **`23.71 ± 1.34`** `[22.22, 25.56]` | **`45.78 / 18.67 / 6.67`** | `2.22 ± 0.78` |
| **2C** `opt_adamw` | `1024` / `1.50M` | `2.967` | `0.00` | `1.41 ± 0.48` | `4.00 ± 1.58` | `18.37 ± 1.16` `[17.41, 20.37]` | `32.44 / 16.22 / 6.45` | `2.89 ± 1.86` |
| **2C** **`opt_muon`** | `1024` / `1.50M` | `2.967` | `0.00` | `1.70 ± 0.81` | `11.04 ± 1.49` | **`24.81 ± 1.46`** `[23.33, 27.04]` | `44.89 / 17.56 / 12.00` | `2.89 ± 1.68` |
| **2C** `opt_muon_curated_mix` | `1024` / `1.50M` | `2.910` | `0.00` | `1.11 ± 0.59` | `11.33 ± 0.93` | **`24.81 ± 2.89`** `[20.74, 27.78]` | **`46.67 / 18.22 / 9.56`** | `1.33 ± 1.45` |
| **2C** `opt_muon_reg_mix` | `1024` / `1.50M` | `2.856` | `0.00` | `2.15 ± 1.03` | `11.26 ± 1.82` | `23.63 ± 1.56` `[21.11, 25.19]` | `41.55 / 17.33 / 12.00` | `2.00 ± 1.65` |
| **2D** `samp_uniform` *(Muon, `think+ans`)* | `1024` / `1.50M` | `2.967` | `0.00` | `1.70 ± 0.81` | `13.18 ± 1.49` | `26.59 ± 1.51` `[24.81, 28.89]` | `46.22 / 21.33 / 12.22` | `2.44 ± 0.50` |
| **2D** `samp_goldilocks` *(Muon, `think+ans`)* | `1024` / `1.50M` | `3.078` | `0.00` | `2.66 ± 1.15` | `11.48 ± 1.63` | `27.63 ± 2.97` `[23.33, 31.48]` | `50.44 / 20.22 / 12.22` | `2.22 ± 2.36` |

### 3.3 Paired 5-Seed Statistics & Honest Findings
1. **Tokenizer Atomicity (Axis 2A):** `tok_superbpe_op_atomic` beat plain `tok_bpe` by **`+7.48 pp`** ($`t = 6.11,\ p = 0.00363`$, `5/5` wins), while raw `tok_byte` scored **`0.00%`** on all 5 seeds because `1.124 B/tok` shattered each puzzle into ~`2.6×` longer sequences. `tok_philosopher_v1` scored `+3.55 pp` above `superbpe_op_atomic` ($`t = 2.15,\ p = 0.0982`$, `4/5`, not significant at $`p < 0.05`$), aided by higher procedural compression (`3.212` vs `2.967 B/tok`); `superbpe_op_atomic` retains lossless 100% general Python round-trip and scored higher on `OOD-2op` (`3.33%` vs `2.89%`).
2. **Dense Supervision (Axis 2B):** Supervising `<think>+<ans>` crushed `<ans>`-only by **`+10.00 pp`** ($`t = 6.82,\ p = 0.00242`$, `5/5` wins), even though `<ans>`-only consumed more prompts (`3.826 B/tok`). Adding step-by-step intermediate state probes (`sup_intermediate_state`) stacked another **`+6.52 pp`** ($`t = 10.43,\ p = 0.000477`$, `5/5` wins; **`+16.52 pp`** total over `<ans>`-only, $`p = 0.000254`$). Self-distillation (`sup_self_distill`) gave a modest non-significant `+1.33 pp` ($`t = 1.55,\ p = 0.195`$, `4/5`).
3. **Muon Orthogonalized Momentum (Axis 2C):** `opt_muon` beat `opt_adamw` by **`+6.44 pp`** at `1.5M` tokens ($`t = 5.87,\ p = 0.00420`$, `5/5` wins; `L3` nearly doubled from `6.45% → 12.00%`) and hit **`11.04%` at `500K` tokens**—`2.76×` AdamW's `4.00%` at the same midpoint! Mixing strictly zero-leakage curated traces (`opt_muon_curated_mix`) matched `opt_muon`'s `24.81%` mean (`+6.44 pp` vs AdamW, $`p = 0.00894`$, `5/5`) and reached the highest Axis-2C `L1` (`46.67%`), with an honest trade-off of higher cross-seed variance (`±2.89` vs `±1.46`) and lower `OOD-2op` (`1.33%` vs `2.89%`).
4. **Honest Null Result — Goldilocks SFT Sampling (Axis 2D):** Using `Muon` + `think_plus_ans` (`enable_probes=False`), `samp_uniform` reached `26.59 ± 1.51%` and `samp_goldilocks` reached `27.63 ± 2.97%` (surpassing `v1.0`'s 10-session `L1 = 40.0%` at `50.44%` in a single `1.5M`-token pass!). However, Goldilocks vs Uniform was **statistically null**: **`+1.04 pp`** avg ($`t = 0.93,\ p = 0.4068`$, `3/5` wins; `1.045×` interpolated token speedup at `1,435,851` vs `1,500,000` tokens; `L1 +4.22 pp`, $`t = 2.02,\ p = 0.1137`$, `4/5`). Under offline SFT, every example already has a gold label regardless of difficulty, so Goldilocks weighting shifts capacity from `L2` (`21.33% → 20.22%`) toward `L1` while doubling seed variance. We reserve Goldilocks for **online self-play** (`exp4`), where too-hard prompts yield zero verified wins.

---

## 4. Phase 1 — Experiment 3: Wreath `v1.2` Port & Decoding Paradigm Showdown (`exp3_wreath_and_decoding.py`)

**Artifact:** [results/exp3_wreath_and_decoding.json](results/exp3_wreath_and_decoding.json) (`40` runs = `8` param-matched `~1.50M` variants × `5` seeds `[42, 123, 777, 999, 2026]` at `1.50M` tokens, `superbpe_op_atomic` `V=1024`, Muon, `zero_leakage_verified = True`) · **Figure:** [figures/fig4_exp3_wreath_and_decoding.svg](figures/fig4_exp3_wreath_and_decoding.svg) · **Verification:** `tests/test_exp3_results_integrity.py` (`20/20` exact `0.0000 pp` live CPU causal-ablation matches).

### 4.1 Pre-Registered Hypotheses
* **H3A (Wreath `v1.2` Multi-Hop & Extrapolation):** Porting `wreath-deltanet v1.2`'s unsigned Householder Swap-Box ($`O(d) \cap \mathbb{R}_{\ge 0}^{d\times d} = S_d`$), Maximal-Torus $`SO(2)^4`$ / Prime-Power CRT ($`\mathbb{Z}_4 \times \mathbb{Z}_3`$) Clock Gears, and 2-pass / 2-stage multi-hop wiring will outperform pure DeltaNet AR (`M1`) on `L3` and zero-shot `16/32/64-op` extrapolation.
* **H3B (Causal `<think>` Faithfulness):** Autoregressive decoding (`M1, M2, M3, M3b, M6`) will make `<think>` genuinely causal (`~100%` drop when `<think>` is masked), whereas parallel 4-pass block diffusion (`M4`) will keep `<think>` epiphenomenal; Semi-AR diffusion (`M5`) tests whether committing `<think>` before `<ans>` restores causality.
* **H3C (Looped Wreath Interaction):** `M2b_ar_wreath_looped_3x2` tests whether `Exp1`'s looped depth composes cleanly with Wreath group layers. *(Result: **Falsified — significant negative interaction**, `-9.34 pp`, $`p = 0.0341`$!)*

### 4.2 Complete 5-Seed Accuracy, Extrapolation & Latency Matrix

| Variant (`Params`) | `L1` (%) | `L2` (%) | `L3` (%) | `Avg(L1–L3)` (%) `[min, max]` | `OOD-2op` (%) | `16-op` Avg (`py`/`story`) | `32 / 64-op` Avg | `MPS` `B=32` (`B=1`) ms/p | `CPU` `B=32` (`B=1`) ms/p | Stdlib `BPB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_ar_deltanet`** (`1.494M`) | **`61.11 ± 3.51`** | **`28.22 ± 3.90`** | `6.44 ± 2.98` | **`31.92 ± 0.96`** `[30.74, 32.96]` | `2.22 ± 0.78` | `3.20 ± 1.10` (`1.6`/`4.8`) | `0.60 / 0.40` | `12.74` (`149.7`) | `470.5` (`717.6`) | `10.51` |
| `M2_ar_wreath_v12` (`1.496M`) | `53.11 ± 7.13` | `17.56 ± 5.17` | `9.56 ± 2.43` | `26.74 ± 4.69` `[18.89, 31.11]` | `2.66 ± 1.27` | `6.00 ± 3.08` (`2.4`/`9.6`) | `2.20 / 1.00` | `52.26` (`921.9`) | `119.2` (`188.5`) | `7.31` |
| `M2b_ar_wreath_looped_3x2` (`1.498M`) | `33.11 ± 4.33` | `14.00 ± 2.56` | `5.11 ± 2.56` | **`17.41 ± 2.85`** `[13.33, 20.74]` | `1.78 ± 1.49` | `2.40 ± 1.67` (`1.2`/`3.6`) | `1.40 / 0.60` | `92.59` (`1573.9`) | `47.1` (`120.9`) | `12.37` |
| `M3_ar_wreath_v12_2pass` (`1.496M`) | `53.33 ± 6.67` | `21.56 ± 6.60` | `13.33 ± 4.30` | `29.41 ± 5.23` `[21.48, 35.56]` | `2.22 ± 0.00` | **`9.20 ± 4.44`** (`3.6`/`14.8`) | **`4.40`** / `1.60` | `76.85` (`1321.9`) | `133.6` (`215.6`) | `9.18` |
| **`M3b_ar_wreath_v12_2stage`** (`1.497M`) | `55.11 ± 5.30` | `23.55 ± 1.45` | `12.67 ± 4.20` | `30.44 ± 2.15` `[28.15, 33.33]` | `1.55 ± 1.27` | **`8.00 ± 1.22`** (`3.2`/`12.8`) | `3.60` / **`1.80`** | `74.72` (`1327.9`) | `126.6` (`205.0`) | `8.75` |
| `M4_diff_4pass_wreath_v12` (`1.504M`) | `49.34 ± 3.82` | `19.34 ± 3.90` | `10.67 ± 3.65` | `26.45 ± 3.48` `[24.08, 32.60]` | `0.00 ± 0.00` | `3.80 ± 3.56` (`4.8`/`2.8`) | `1.60 / 0.00` | **`1.89`** (`35.9`) | **`3.19`** (`7.7`) | *N/A* |
| `M5_semi_ar_wreath_v12` (`1.504M`) | `49.56 ± 1.68` | `18.89 ± 0.78` | `9.78 ± 2.76` | `26.08 ± 1.10` `[24.82, 27.78]` | `0.22 ± 0.50` | `5.80 ± 4.82` (`5.6`/`6.0`) | `1.40 / 0.60` | **`1.86`** (`36.3`) | `3.21` (`8.6`) | *N/A* |
| **`M6_ar_wreath_v12_crt`** (`1.495M`) | `56.67 ± 3.24` | `23.11 ± 5.18` | **`13.56 ± 4.47`** | **`31.11 ± 1.68`** `[28.15, 32.22]` | **`3.33 ± 2.22`** | **`7.80 ± 3.56`** (`6.0`/`9.6`) | `2.60` / **`1.80`** | `56.72` (`873.2`) | `118.1` (`191.9`) | `11.25` |

### 4.3 Same-Checkpoint Causal Ablations & Quantization Stability (`L2`, `n = 5` Seeds)

| Variant | `L2` Snapped (%) | `L2` Unsnapped (%) | `L2` Tracker Off (%) | Tracker Gap (pp) | `L2` `<think>` Masked (%) | `<think>` Causal Drop (pp) | `L2` `BF16` / `FP8_sim` (%) | Lock (`box` / `clk`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_ar_deltanet` | `28.22 ± 3.90` | `28.22` | `28.22` | `0.00` | **`0.22 ± 0.50`** | **`+28.00 ± 3.63`** | `28.22 / 28.22` | *N/A* |
| `M2_ar_wreath_v12` | `17.56 ± 5.17` | `17.56` | `14.67` | `+2.89 ± 2.56` | **`0.67 ± 0.99`** | **`+16.89 ± 4.74`** | `17.78 / 18.00` | `5/5` / `5/5` |
| `M2b_ar_wreath_looped_3x2` | `14.00 ± 2.56` | `14.00` | `0.00` | **`+14.00 ± 2.56`** | **`0.00 ± 0.00`** | **`+14.00 ± 2.56`** | `14.00 / 13.33` | `5/5` / `5/5` |
| `M3_ar_wreath_v12_2pass` | `21.56 ± 6.60` | `21.33` | `18.22` | `+3.33 ± 5.03` | **`1.33 ± 1.45`** | **`+20.22 ± 6.78`** | `22.22 / 22.44` | `5/5` / `5/5` |
| `M3b_ar_wreath_v12_2stage` | `23.55 ± 1.45` | `23.55` | `18.89` | **`+4.66 ± 1.99`** | **`0.44 ± 0.99`** | **`+23.11 ± 1.45`** | `23.33 / 22.44` | `5/5` / `5/5` |
| `M4_diff_4pass_wreath_v12` | `19.34 ± 3.90` | `18.89` | `16.00` | `+3.34 ± 7.90` | **`18.67 ± 3.72`** | **`+0.67 ± 1.68`** *(epiphen.)* | `19.11 / 18.89` | `5/5` / `3/5` |
| `M5_semi_ar_wreath_v12` | `18.89 ± 0.78` | `18.89` | `16.00` | `+2.89 ± 3.39` | **`19.11 ± 0.50`** | **`-0.22 ± 0.50`** *(epiphen.)* | `18.89 / 18.00` | `5/5` / `4/5` |
| `M6_ar_wreath_v12_crt` | `23.11 ± 5.18` | `22.67` | `19.33` | `+3.78 ± 3.82` | **`0.67 ± 0.61`** | **`+22.44 ± 4.87`** | `23.11 / 22.89` | `5/5` / *CRT*† |

> †On `M6_ar_wreath_v12_crt`, `snap_clk_ready` logs `False` (`0/5`) strictly because the CRT layer reports `crt_valley` (`0.0248` 5-seed mean, `[0.0132, 0.0371]`) rather than the torus metric `clk_o12_mean` (`None`)—not because the CRT clock failed to converge (`L2` snapped `23.11% >= unsnapped 22.67%`, and Swap-Box is `5/5` locked).

### 4.4 Key Scientific Findings, Paired Statistics & Limitations
1. **Wreath `v1.2` Doubles `L3` and Triples `16-op` Zero-Shot Extrapolation:**
   * Paired `16-op` avg (`py` + `story`) vs `M1_ar_deltanet` (`3.20%`): `M3b_2stage` **`+4.80 pp`** ($`t = 8.23,\ p = 0.00119`$, `5/5`), `M6_crt` **`+4.60 pp`** ($`t = 3.37,\ p = 0.0280`$, `5/5`), `M3_2pass` **`+6.00 pp`** ($`t = 3.04,\ p = 0.0385`$, `4/5`).
   * Paired `L3` exact vs `M1` (`6.44%`): `M6_crt` **`+7.11 pp`** (`13.56%`, peak `20.00%` on `seed=123`; $`t = 2.56,\ p = 0.0628`$, `4/5`), `M3_2pass` **`+6.89 pp`** (`13.33%`; $`t = 2.76,\ p = 0.0508`$, `4/5`), `M3b_2stage` **`+6.22 pp`** (`12.67%`; $`t = 2.60,\ p = 0.0603`$, `4/5`).
   * **Unsigned Swap-Box Lock Fixed:** `snap_box_ready = True` on **`35/35`** Wreath runs across `M2..M6` (vs `False` in `v1.0`), with `snapped` matching `unsnapped` within `±0.44 pp` (eliminating `v1.0`'s `-27.78 pp` snap crash!).
2. **Structural `<think>` Faithfulness Divide (`AR` vs `Diffusion` & `Semi-AR`):**
   * Masking `<think>` collapses every AR model (`M1: -28.00 pp`, `M3b: -23.11 pp`, `M6: -22.44 pp`), whereas **both** `M4` (`+0.67 pp`) and `M5` (`-0.22 pp`) barely budge (`M1` vs `M4`: **`+27.33 pp`**, $`t = 26.51,\ p = 0.000012`$, `5/5`; `M6` vs `M4`: **`+21.77 pp`**, $`t = 9.98,\ p = 0.000566`$, `5/5`; `M6` vs `M5`: **`+22.67 pp`**, $`t = 9.45,\ p = 0.000699`$, `5/5`).
   * **Why Semi-AR (`M5`) Still Bypassed `<think>`:** Because `M5`'s diffusion decoder cross-attends directly to the full prompt encoder states `h_enc` on every pass, `<ans>` computes the answer directly from `h_enc` and treats the committed `<think>` zone as decorative text. Both `M4` and `M5` also collapsed on `induce:` (`L1 induce = 1.25%` and `0.62%`; `OOD-2op = 0.00%` and `0.22%`), while winning decisively on speed (`1.86–1.89 ms/prompt` at `B = 32` on MPS = `28×–40×` faster than AR Wreath).
3. **Honest Negative Result — Naive Wreath Looping (`M2b_ar_wreath_looped_3x2`):**
   * Looping `(ClockTorus, SwapUnsigned, Attn) × 2` dropped `Avg(L1–L3)` by **`-9.34 pp`** vs unlooped `M2` (`17.41%` vs `26.74%`, $`t = 3.16,\ p = 0.0341`$, `5/5` losses), despite achieving `100%` tracker reliance (`+14.00 pp` gap). Reusing the exact same algebraic group weights twice applies `G` twice per token (`G^2` interference) and drops the dedicated `L0` DeltaNet layer. Multi-hop reasoning requires **distinct stages** (`M3b`) or **residual 2-pass refinement** (`M3`), not raw weight-looping of group layers.
4. **Honest Caveats & Remaining Limits:**
   * `M1_ar_deltanet` still edged out `M6_crt` on overall `Avg(L1–L3)` (`31.92%` vs `31.11%`, `+0.81 pp`, $`p = 0.240`$, non-significant) due to stronger short-horizon `L1/L2` (`61.11% / 28.22%`), while `M6_crt` won `L3`, `OOD-2op`, and `16–64-op`.
   * Absolute `16/32/64-op` scores (`7.8–9.2%` / `2.6–4.4%` / `1.6–1.8%`) remain far below `wreath-deltanet v1.2` (`80–99%`) because `exp3` trained across 3 heterogeneous domains for only `1.50M` tokens (`~784` steps) with `attn_window=24` (leaving partial attention shortcutting on `L2`, tracker gap `+2.89` to `+4.66 pp`).
   * Pure-procedural models (`curated_bridge = None`, zero stdlib mix) do not generalize to unseen Python stdlib (`7.31–12.37 BPB` 5-seed means), and `BF16` / `FP8_sim (C=4)` stayed within `±0.9 pp` of `FP32` across all 8 models.
   * **Phase 2 Backbone Decision:** Autoregressive decoding is mandatory for Phase 2 because only AR makes `<think>` causally faithful (`>95%` causal drop) and exposes exact token-level RLOO/GRPO & SimPO log-probabilities. For high-throughput multi-seed Phase 2 self-play rollouts (`exp4`/`exp4b`/`exp4c`/`exp5`), **`M1_ar_deltanet`** serves as the primary backbone (`4.5×–6×` faster MPS rollouts at `12.74 ms/prompt` `B = 32`, `+28.00 pp` causal `<think>`, `31.92%` avg), paired with a targeted **`M6_ar_wreath_v12_crt`** comparison on multi-hop `L3` / long-horizon transfer.

---

## 5. Phase 2: Genuine RSI, Weight-Space Programming & Curated Comparison (`exp4`, `exp4b`, `exp4c`)

### 5.1 Experiment 4 (`exp4_rsi_showdown.py`): 4-Way RSI Algorithmic Showdown vs. Compute-Matched Fixed-Data Control

**Artifact:** [results/exp4_rsi_showdown.json](results/exp4_rsi_showdown.json) (`30` arm runs + `5` shared `B0_s` birth checkpoints + `11` 3-seed anti-collapse ablations; `M1_ar_deltanet` `1,494,497` params, `superbpe_op_atomic`, exact `800` matched gradient steps = `8` sessions × `100` steps, `144 × 8` rollouts/session, `leakage_clean = True`) · **Figure:** [figures/fig5_exp4_rsi_and_wsp.svg](figures/fig5_exp4_rsi_and_wsp.svg) · **Verification:** `tests/test_exp4_results_integrity.py` (`24/24` exact `0.0000 pp` live CPU checkpoint reloads).

#### Pre-Registered Falsification Criterion
Starting from the exact same `L1`-only birth checkpoint `B0_s` (`750` Muon steps on `3,000` bootstrap `L1` puzzles), an RSI algorithm earns the claim **"genuine RSI"** only if it beats the step-matched non-RSI control `C0_fixed_data` (training `800` more steps on the initial `L1` pool only, zero self-play) across `5` seeds `[42, 123, 2026, 777, 999]` on disjoint held-out levels (`L2/L3/OOD`) with process-verified `<think>`.

#### 5-Seed Showdown Results (`mean ± std [min, max]`, Strict Exact = Both `<think>` and `<ans>` Verified)

| Arm (`800` Matched Steps) | `L1` Strict (%) | `L2` Strict (%) | `L3` Strict (%) | `OOD-2op` (%) | `Unseen Fillers` (%) | Rollbacks (`40` sess.) | Rollout `<think>` Valid (%) | Rigorous Win vs `C0`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Birth `B0_s` (`750` st)* | `57.78 ± 2.22` `[54.4, 60.0]` | `3.78 ± 1.69` `[1.1, 5.6]` | `0.89 ± 0.93` `[0.0, 2.2]` | `0.89 ± 0.50` | `0.67 ± 0.91` | *N/A* | *N/A* | *Baseline* |
| **`C0_fixed_data` (Control)** | **`72.45 ± 6.82`** `[64.4, 77.8]` | **`9.33 ± 2.16`** `[7.8, 12.2]` | `3.55 ± 2.88` `[0.0, 7.8]` | **`1.78 ± 1.27`** | `1.00 ± 1.49` | `0/40` | *N/A* (`99.4%` L1) | *Control* |
| `A1_sft_v1` *(len hack + rb)* | `60.00 ± 4.45` `[54.4, 65.6]` | `7.55 ± 3.28` `[4.4, 12.2]` | `2.44 ± 3.72` `[0.0, 8.9]` | `1.33 ± 1.22` | `1.34 ± 0.75` | **`27/40`** | `88.9%` (`S8: 83.3%`) | **No** (`L1 -12.45 pp`, $`p=0.0009`$) |
| `A1_sft_proc` *(proc + rb)* | `62.67 ± 6.32` `[54.4, 68.9]` | `6.22 ± 3.00` `[3.3, 10.0]` | `2.89 ± 2.31` `[1.1, 6.7]` | `0.89 ± 0.93` | **`2.67 ± 2.53`** | **`23/40`** | `88.6%` (`S8: 83.4%`) | **No** (`L1 -9.78 pp`, $`p=0.0007`$) |
| **`A2_goldilocks_sft`** | `66.89 ± 6.16` `[57.8, 72.2]` | `8.22 ± 4.62` `[3.3, 15.6]` | `2.44 ± 1.45` `[1.1, 4.4]` | `1.55 ± 0.61` | `0.67 ± 0.91` | **`0/40`** | **`96.5%`** (`S8: 96.7%`) | **No** (`L1 -5.56 pp`, $`p=0.0029`$) |
| `A3_grpo_rloo` | `64.67 ± 4.54` `[58.9, 71.1]` | `6.89 ± 2.88` `[3.3, 10.0]` | `2.67 ± 3.10` `[0.0, 7.8]` | `1.33 ± 0.50` | `1.00 ± 1.49` | **`0/40`** | **`96.6%`** (`S8: 96.9%`) | **No** (`L1 -7.78 pp`, $`p=0.0450`$) |
| **`A4_simpo_dpo`** | `65.33 ± 5.63` `[60.0, 73.3]` | `7.33 ± 4.82` `[1.1, 14.4]` | **`4.22 ± 2.65`** `[1.1, 7.8]` | `0.67 ± 0.99` | `1.00 ± 0.91` | **`0/40`** | **`96.3%`** (`S8: 97.0%`) | **No** (`L3 +0.67 pp`, $`p=0.467`$) |

#### 3-Seed Anti-Collapse & Anti-Forgetting Ablation Matrix (`A4_simpo_dpo`, Seeds `[42, 123, 2026]`)

| Ablation Axis & Setting | `L1` Strict (%) | `L2` Strict (%) | `L3` Strict (%) | `OOD-2op` (%) | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Replay `0%`** (`replay_0pct`) | **`58.52 ± 3.20`** | `4.82 ± 1.29` | `1.85 ± 1.70` | `1.11 ± 1.92` | **Catastrophic stall** near birth (`57.78%`); `-7.78 pp` vs `40%` replay |
| Replay `25%` (`replay_25pct`) | `62.96 ± 3.57` | `6.67 ± 3.34` | `2.96 ± 2.32` | `1.48 ± 1.70` | Monotonic climb with replay floor |
| Replay `50%` (`replay_50pct`) | `65.92 ± 7.88` | `6.67 ± 1.11` | `3.33 ± 2.94` | `0.74 ± 1.28` | Strong retention (`+7.40 pp` over `0%` replay) |
| **Base (`40%` Replay + `KL` + Adaptive Temp + Process-Strict)** | **`66.30 ± 6.70`** | `7.78 ± 6.67` | **`5.19 ± 2.80`** | `1.11 ± 1.11` | Best overall `A4` configuration (`stab_kl == temp_adaptive == filter_process_strict`) |
| Stabilizer: `stab_none` | `65.56 ± 6.19` | `7.78 ± 3.85` | `2.59 ± 2.80` | `1.48 ± 1.70` | Removing KL halves `L3` (`5.19% → 2.59%`) |
| Stabilizer: `stab_ewc` | `64.07 ± 4.21` | **`8.89 ± 2.94`** | `2.96 ± 2.80` | `0.74 ± 0.64` | Slightly stronger `L2`, lower `L1`/`L3` |
| Stabilizer: `stab_val_rollback` | `62.96 ± 9.58` | `7.04 ± 2.80` | `3.70 ± 2.31` | `1.85 ± 0.64` | Highest variance (`±9.58 pp`) from rollback freeze |
| Filter: `filter_outcome_only` | `65.19 ± 5.48` | `7.04 ± 1.28` | `3.33 ± 2.94` | `1.85 ± 0.64` | Process-strict adds `+1.11 pp` `L1` and `+1.86 pp` `L3` |
| Temp: `temp_fixed` | `67.04 ± 2.80` | `6.67 ± 1.11` | `4.44 ± 2.94` | `1.11 ± 1.11` | Tighter `L1` variance, lower `L2`/`L3` than adaptive |

#### Brutally Honest Takeaways (`exp4`)
1. **Honest Negative Result on Genuine RSI at `1.5M` (`0/5` Arms Beat `C0_fixed_data`):** Without `C0_fixed_data`, `A2/A3/A4` climbing from `B0_s` (`57.78 / 3.78 / 0.89%`) to `64.7–66.9 / 6.9–8.2 / 2.4–4.2%` would look like impressive RSI. The compute-matched control exposes the truth: because `B0_s` was still under-converged on its `3,000`-item clean `L1` pool, `C0_fixed_data` climbed to `72.45 / 9.33 / 3.55%` (`OOD2 = 1.78%`), outperforming every self-play arm on `L1` ($`p \le 0.045`$) and matching or beating them on `L2/L3/OOD2` (`A4_simpo_dpo` edged `L3` at `4.22%` vs `3.55%`, `+0.67 pp`, $`t = +0.80,\ p = 0.467`$, `3/5` wins — statistically null).
2. **Real Algorithmic Mechanisms Proven Inside Self-Play:**
   * **Elitist rollback (`A1`) is a trap:** `A1_sft_v1` rolled back `27/40` sessions (freezing `seed=123` `8/8` sessions at `54.4%`!) and `A1_sft_proc` rolled back `23/40` sessions, while rollout `<think>` validity decayed from `94.9% → 83.3%`.
   * **KL anchor + Goldilocks/RLOO/SimPO (`A2/A3/A4`) eliminated rollbacks (`0/40`)** and raised session rollout `<think>` faithfulness to **`96.3%–96.6%`** (`96.7%–97.0%` by Session 8), recovering `+4.7` to `+6.9 pp` over `A1_sft_v1`.
   * **Bootstrap replay (`>= 40%`) + KL anchor + process-strict filtering** prevented the `replay_0pct` stall (`58.52% → 66.30%` `L1`, `1.85% → 5.19%` `L3`).
   * **Adversarial ceiling at `1.5M`:** All arms scored `0.00%` on `ood_4op`, `out_of_range`, and `paraphrases`, and `<= 0.33%` on `16-op` traces.

---

### 5.2 Experiment 4b (`exp4b_wsp_meta_rsi.py`): Weight-Space Programming & Meta-Self-Improvement (`WSP-MetaRSI`)

**Artifact:** [results/exp4b_wsp_meta_rsi.json](results/exp4b_wsp_meta_rsi.json) (`5` seeds `[42, 123, 2026, 777, 999]`, `312,336` WSP parameters = `20.90%` overhead on frozen `1,494,497` `B0_s`, `lora_rank = 4`, `max_edit_norm = 0.25`, `meta_steps = 120`) · **Figure:** [figures/fig5_exp4_rsi_and_wsp.svg](figures/fig5_exp4_rsi_and_wsp.svg) · **Verification:** `tests/test_exp4b_results_integrity.py` (`5/5` CPU reload checks: `8` synthesized LoRA deltas/edit with measured `max ||ΔW||_F = 0.0281–0.0283 <= max_edit_norm (0.25)` and exact `0.0` permanent backbone drift after revert).

#### 5-Seed Results Across ID Skill Recovery & Strictly Unseen OOD Meta-Generalization

| Split & Arm | Target NLL | Target NLL Gain vs `C0` (`mean ± std`) | Target Strict Exact (%) | Keep-Set Exact (%) | Keep Forgetting vs `C0` | Edit Latency (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID** `C0_untouched` | `1.6830` | `0.0000 ± 0.0000` | `0.00 ± 0.00` | `71.04 ± 7.20` | `0.00 pp` | `0.0` |
| **ID** `B_grad_kstep` (`3`-step AdamW) | **`1.0951`** | **`+0.5879 ± 0.1715`** | **`4.60 ± 2.38`** | **`63.13 ± 4.64`** | **`-7.91 pp`** *(severe!)* | `131.21 ± 23.53` |
| **ID** `B_random_diag` *(ablates diag)* | `1.6294` | `+0.0537 ± 0.0142` | `0.00 ± 0.00` | `71.04 ± 7.20` | `0.00 pp` | — |
| **ID** `B_shuffled_delta` *(mismatched)* | `1.6336` | `+0.0494 ± 0.0133` | `0.00 ± 0.00` | `71.04 ± 7.20` | `0.00 pp` | — |
| **ID** **`WSP_MetaRSI`** *(1-pass edit)* | `1.6294` | **`+0.0537 ± 0.0142`** | `0.00 ± 0.00` | **`71.04 ± 7.20`** | **`0.00 pp`** | **`39.80 ± 6.81`** (`3.30×`) |
| **OOD** `C0_untouched` | `2.5315` | `0.0000 ± 0.0000` | `0.00 ± 0.00` | `71.46 ± 5.92` | `0.00 pp` | `0.0` |
| **OOD** `B_grad_kstep` (`3`-step AdamW) | **`1.7407`** | **`+0.7909 ± 0.1236`** | `0.42 ± 0.57` | **`57.50 ± 3.86`** | **`-13.96 pp`** *(severe!)* | `138.05 ± 24.14` |
| **OOD** `B_random_diag` *(ablates diag)* | `2.4706` | `+0.0609 ± 0.0123` | `0.00 ± 0.00` | `71.25 ± 6.28` | `-0.21 pp` | — |
| **OOD** `B_shuffled_delta` *(mismatched)* | `2.4780` | `+0.0535 ± 0.0121` | `0.00 ± 0.00` | `71.25 ± 6.28` | `-0.21 pp` | — |
| **OOD** **`WSP_MetaRSI`** *(1-pass edit)* | `2.4706` | **`+0.0609 ± 0.0124`** | `0.00 ± 0.00` | **`71.25 ± 6.28`** | **`-0.21 pp`** | **`37.00 ± 12.10`** (`3.73×`) |

#### Paired 5-Seed Falsification Audit (What Worked vs. What Our Controls Caught!)
1. **Verified Wins:**
   * **Interpretable Self-Diagnosis:** `SkillDiagnosisHead` classified 8 canonical `SKILL_AXES` at **`46.29 ± 10.18%` ID** and **`46.15 ± 7.32%` OOD** (`3.7×` 8-class chance `12.5%`, **zero OOD drop**!).
   * **Fast, Safe, Reversible Editing:** Single-forward-pass `HyperLoRAEditor` ran **`3.30×` faster** (ID) and **`3.73×` faster** (OOD) than 3-step AdamW, cut target NLL rigorously vs `C0_untouched` on **`5/5` seeds** (`ID +0.0537`, $`t = +8.48,\ p = 0.00106`$; `OOD +0.0609`, $`t = +11.02,\ p = 0.000386`$), and eliminated backprop's catastrophic keep-set forgetting (**`0.00 pp` / `-0.21 pp`** vs `B_grad_kstep`'s **`-7.91 pp` / `-13.96 pp`**!).
2. **Brutally Honest Falsification Catches (Why Controls Are Non-Negotiable!):**
   * **Diagnosis-Bypass Catch (`WSP` vs `B_random_diag`):** Replacing `SkillDiagnosisHead`'s predicted weakness vector with random noise yielded the **identical NLL gain** (`diff = +0.0000`, $`p = 1.00`$ ID / $`p = 0.374`$ OOD)! `SkillDiagnosisHead` accurately diagnosed errors, *but* `HyperLoRAEditor` ignored the diagnosis vector and read raw error-context embeddings directly.
   * **Generic-Patch Catch (`WSP` vs `B_shuffled_delta`):** Applying a mismatched skill's delta preserved `~88–92%` of the gain (`diff = +0.0042`, $`p = 0.309`$ ID, `4/5`; `diff = +0.0074`, $`p = 0.316`$ OOD, `5/5`), proving `HyperLoRAEditor` mainly learned a **safe low-norm calibration patch** (measured $`\|\Delta W\|_F \approx 0.028`$) rather than skill-specific circuit surgery.
   * **Amplitude Ceiling (`0.00%` Exact Flip Rate):** Bounded $`\|\Delta W\|_F \approx 0.028`$ patches improved token NLL with zero forgetting, but did not flip full greedy sequences (`0.00%` vs `B_grad_kstep`'s `4.60%` ID, $`p = 0.0125`$; `0.42%` OOD, $`p = 0.178`$). Future WSP designs must bottleneck `HyperLoRAEditor` strictly through the diagnosis vector (preventing raw-embedding bypass) and scale patch norms conditionally when keep-set KL stays low.

---

### 5.3 Experiment 4c (`exp4c_v1_vs_v2_curated_rsi.py`): `Philosopher v1.0` (External Bug-Fixed RSI) vs. `Philosopher v2.0` on Zero-Leakage Local Curated Traces

**Artifact:** [results/exp4c_v1_vs_v2_curated_rsi.json](results/exp4c_v1_vs_v2_curated_rsi.json) (`5` seeds `[42, 123, 2026, 777, 999]`, exact `600` matched gradient steps = `240` curated + `360` procedural/RSI across all `20/20` trained arms; zero-leakage curated split `2,771` train / `251` test with `0` exact & `0` near-dup leaks; immutable `checkpoints/brain.pt` SHA-256 unchanged) · **Figure:** [figures/fig6_exp4c_v1_vs_v2_curated.svg](figures/fig6_exp4c_v1_vs_v2_curated.svg) · **Verification:** `tests/test_exp4c_results_integrity.py` (`16/16` exact `0.0000 pp` live CPU reloads).

#### 5-Seed Comparison Across Procedural, OOD & Curated Reasoning Benchmarks

| Arm (`600` Matched Steps) | `L1` Strict (%) | `L2` Strict (%) | `L3` Strict (%) | `OOD-2op` (%) | `ai_think_38` F1 (%) | `curated_ai` F1 (%) | `curated_ver` Exact (%) | `py_16op` / `story_16op` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`v1.0` Untouched (`snap_clk=False`)* | `32.22` (`40.0` ans) | `10.00` (`14.4` ans) | `3.33` | `0.00` | `2.86` (`30.3` tok) | `18.20` | `0.00` | `1.67 / 5.00` |
| `v1_0_fixed_data_control` | `36.45 ± 2.14` | **`11.11 ± 2.61`** | `1.11 ± 1.11` | `0.00 ± 0.00` | `1.01 ± 0.33` | `13.19 ± 2.07` | `0.00 ± 0.00` | `1.67 / 7.33` |
| `v1_0_better_rsi_curated` *(6 fixes)* | `33.33 ± 2.36` | `10.67 ± 1.68` | `0.89 ± 0.93` | `0.00 ± 0.00` | `1.39 ± 0.36` | **`15.85 ± 2.62`** | `0.00 ± 0.00` | **`2.33`** / `4.00` |
| **`v2_0_curated_fixed_control`** | **`46.44 ± 7.75`** | `5.56 ± 1.58` | **`2.44 ± 1.45`** | **`1.33 ± 0.50`** | **`2.44 ± 0.66`** | `5.89 ± 1.20` | `0.00 ± 0.00` | `0.00 / 0.00` |
| **`v2_0_curated_rsi`** (`A2` Goldilocks) | **`44.22 ± 5.12`** | `5.78 ± 3.96` | **`2.44 ± 0.93`** | `0.67 ± 0.99` | **`2.34 ± 0.25`** | `6.20 ± 1.41` | `0.00 ± 0.00` | `0.00 / 0.00` |

#### Paired 5-Seed Statistics & Honest Conclusions (`exp4c`)
1. **`v1.0`'s Ceiling Was Architectural, Not Just an RSI-Loop Bug:** Even after fixing all 6 `v1.0` RSI bugs externally (`v1_0_better_rsi_curated`: process-strict verifier, online RLOO/contrastive updates, disjoint `val_exam_v2`, atomic weight+flag snapshots, unbatched Bug-#7-clean `prose_mode`), `v1.0` failed to beat `v1_0_fixed_data_control` on `L1/L2/L3` (`-3.11 / -0.45 / -0.22 pp`, $`p = 0.128–0.749`$, `OOD2 = 0.00%`).
2. **`v2.0` Beats Bug-Fixed `v1.0` Rigorously on `L1`, `L3`, `OOD2`, and `ai_think_38`:**
   * `v2_0_curated_rsi` vs `v1_0_better_rsi_curated`: **`L1_strict +10.89 pp`** ($`t = +4.41,\ p = 0.01162`$, `5/5`), **`L3_strict +1.55 pp`** ($`t = +5.72,\ p = 0.00464`$, `5/5`), **`ai_think_38_word_f1 +0.95 pp`** ($`t = +4.34,\ p = 0.01224`$, `5/5`).
   * `v2_0_curated_fixed_control` vs `v1_0_fixed_data_control`: **`OOD2 +1.33 pp`** ($`t = +6.00,\ p = 0.00388`$, `5/5`), **`ai_think_38_word_f1 +1.43 pp`** ($`t = +4.30,\ p = 0.01263`$, `5/5`), `L1_strict +10.00 pp` ($`p = 0.0406`$, `4/5`), `L3_strict +1.33 pp` ($`p = 0.0327`$, `4/5`).
3. **Honest Trade-Offs & The `1.5M` Capacity Wall:**
   * Pre-converged `v1.0` checkpoints retained an advantage over 600-step from-scratch `v2.0` on `L2_strict` (`10.67–11.11%` vs `5.56–5.78%`), `py_16op` (`1.67–2.33%` vs `0.00%`), and `curated_ai_test_word_f1` (`13.19–15.85%` vs `5.89–6.20%`, $`p = 0.00072–0.00141`$) because `brain.pt` had already spent 10 full sessions on `ai_think` prose + `L1–L2` procedural buffers.
   * `v2_0_curated_rsi` tied `v2_0_curated_fixed_control` ($`p > 0.30`$ across every metric), echoing `exp4`'s fixed-data control finding.
   * **Hard `1.5M` Capacity Wall:** Every single `1.5M` arm (`v1.0` and `v2.0`) scored **`0.00%`** on the `120` held-out `verifiable_frontier` problems (`curated_ver_test`), directly motivating `10M–50M` parameter scaling (`exp6`).

---

### 5.4 Targeted Wreath `M6_crt` RSI Cross-Check (`exp4_wreath_crt_check.json`)

**Artifact:** [results/exp4_wreath_crt_check.json](results/exp4_wreath_crt_check.json) (`2` seeds `[42, 123]`, `M6_ar_wreath_v12_crt` `1,495,225` params, `use_wreath = True`, `wreath_clk_mode = "crt_dials"`, exact `400` matched grad steps = `4` sessions × `100` steps from `L1`-only `B0_s`, `leakage_clean = True`) · **Verification:** `tests/test_exp4_results_integrity.py::test_exp4_wreath_crt_check_integrity` (`16/16` exact `0.0000 pp` live CPU checkpoint reloads).

| Arm (`400` Steps, `n = 2` Seeds `[42, 123]`) | `L1` Strict (%) `[s42, s123]` | `L2` Strict (%) `[s42, s123]` | `L3` Strict (%) `[s42, s123]` | `OOD-2op` (%) | `story_16op` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Birth `B0_s` (`M6_crt`)* | `57.78 ± 0.00` `[57.78, 57.78]` | `5.56 ± 0.00` `[5.56, 5.56]` | `2.22 ± 0.00` `[2.22, 2.22]` | `1.67` (`py16: 0.83`) | `0.00` |
| `C0_fixed_data` | `58.33 ± 5.50` `[62.22, 54.44]` | **`9.45 ± 5.49`** `[13.33, 5.56]` | `1.67 ± 2.35` `[3.33, 0.00]` | `0.56` | `0.00` |
| `A2_goldilocks_sft` | **`61.11 ± 3.14`** `[58.89, 63.33]` | `7.78 ± 1.57` `[8.89, 6.67]` | `2.22 ± 1.57` `[3.33, 1.11]` | `0.00` | `1.67` |
| `A4_simpo_dpo` | `58.34 ± 2.35` `[60.00, 56.67]` | `7.22 ± 0.78` `[7.78, 6.67]` | **`3.89 ± 0.78`** `[3.33, 4.44]` | `0.00` | **`2.50`** |

* **Honest 2-Seed Cross-Check (`n = 2`, underpowered for $`p < 0.05`$):** Mirrors `M1_ar_deltanet` (`exp4`) closely—unregularized `C0_fixed_data` peaked on `seed=42` `L2` (`13.33%`) but drifted downward on `seed=123` (`54.44 / 5.56 / 0.00%`), whereas KL-anchored `A2` (`L1 61.11%`) and `A4` (`L3 3.89%`, `story_16op 2.50%`) stabilized training across both seeds (`A4_simpo_dpo` led `L3` on both `M1_deltanet` and `M6_crt`).

---

### 5.5 Experiment 5 (`exp5_reliability_and_ttc.py`): Calibrated Abstention & Test-Time Compute Scaling (`K = 1..32`)

**Artifact:** [results/exp5_reliability_and_ttc.json](results/exp5_reliability_and_ttc.json) (`5` seeds `[42, 123, 2026, 777, 999]` starting from `exp4` `A2_goldilocks_sft` checkpoints, deterministic stratified 75/25 `val_exam["1".."3"] + val_adv_cal` calibration split, per-estimator `val_threshold_80` dicts, **exact `0.0` backbone drift** across all `5/5` saved `calibrated_seed{s}.pt` checkpoints) · **Figure:** [figures/fig7_exp5_reliability_and_ttc.svg](figures/fig7_exp5_reliability_and_ttc.svg) · **Verification:** `tests/test_exp5_results_integrity.py` (`0.0000 pp` live CPU parity on both calibrated `1.5M` and `3.0M_looped_2x6`).

#### Part 5A: Uncertainty Quantification, Calibration & Contradiction Abstention (`n = 5` Seeds)

| Estimator | `ID` AUROC | `OOD` AUROC | `Comb+Adv` AUROC | `ID` / `Comb` `ECE_w` | `Comb` Brier | `ID` Sel@80 / @60 (Full `25.9%`) | `Comb` `thr_80` | `Abstain F1` (%) | `Contradiction Halluc.` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `U1_mean_tok_prob` | `0.869 ± 0.039` | `0.646 ± 0.116` | `0.878 ± 0.036` | `0.720 / 0.865` | `0.842` | **`32.04%` / `40.00%`** | `0.964` | `9.00 ± 3.22` | `81.67 ± 8.42` |
| `U1_min_ans_prob` | **`0.481 ± 0.048`** | `0.515 ± 0.353` | **`0.494 ± 0.048`** | `0.740 / 0.888` | `0.886` | `26.11% / 25.55%` | `1.000` | `10.71 ± 4.87` | `83.33 ± 6.45` |
| **`U2_conf_head`** *(frozen + T)* | `0.680 ± 0.058` | `0.423 ± 0.162` | `0.665 ± 0.057` | **`0.239 / 0.365`** | **`0.244`** | `29.35% / 32.97%` | `0.402` | **`15.70 ± 6.95`** | **`76.67 ± 9.36`** |
| **`U3_k_consistency`** | **`0.873 ± 0.030`** | **`0.888 ± 0.144`** | **`0.896 ± 0.020`** | `0.459 / 0.533` | `0.382` | `31.57% / 39.75%` (`AURC 0.468`) | `0.493` | `9.07 ± 3.26` | `82.33 ± 6.41` |

#### Part 5B: Test-Time Compute Scaling (`K = 1..32`, Hard `L2 + L3 + OOD-2op`, `N = 270`, `n = 5` Seeds) & `3.0M @ K = 1` Pareto Crossover

| Model & Compute Budget | MPS Latency (`ms/prompt`) | `maj@K` Strict (%) | `conf_maj@K` Strict (%) | **`self_verify@K` Strict (%)** *(legal)* | `pass@K` / `sandbox@K` Strict (%) *(oracle)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1.5M @ K = 1` | `22.39 ± 0.60` | `4.07 ± 2.11` | `4.07 ± 2.11` | `4.07 ± 2.11` `[2.22, 7.41]` | `4.07 ± 2.11` |
| `1.5M @ K = 2` | `29.17 ± 0.22` | `4.07 ± 1.57` | `3.78 ± 1.73` | `4.59 ± 1.90` `[2.96, 7.78]` | `4.89 ± 1.84` |
| **`1.5M @ K = 4`** | **`41.93 ± 0.30`** | `4.15 ± 2.05` | `3.93 ± 1.96` | **`5.11 ± 1.63`** `[4.07, 7.78]` | `5.63 ± 1.82` |
| **`1.5M @ K = 8`** | `72.18 ± 16.62` | `4.29 ± 2.29` | `4.15 ± 2.15` | **`5.78 ± 1.58`** `[4.44, 8.52]` | `7.04 ± 1.70` |
| `1.5M @ K = 16` | `131.88 ± 4.33` | `4.15 ± 2.04` | `4.15 ± 2.04` | `5.93 ± 1.68` `[4.81, 8.89]` | `8.08 ± 1.98` |
| **`1.5M @ K = 32`** | `247.14 ± 39.73` | `4.07 ± 2.08` | `4.00 ± 1.93` | **`6.30 ± 1.48`** `[5.19, 8.89]` | **`9.41 ± 1.79`** (`2.31× K=1`) |
| *`3.0M_looped_2x6 @ K = 1` (`exp1`)* | `61.67 ± 0.41` | `3.18 ± 0.42` (`4.96%` ans) | `3.18 ± 0.42` | `3.18 ± 0.42` `[2.59, 3.70]` | `3.18 ± 0.42` |

#### Key Scientific Findings & Paired 5-Seed Statistics (`exp5`)
1. **Mechanistic Discovery — Why `U1_min_ans_prob` Collapsed to Random (`AUROC = 0.481`):** While `U1_mean_tok_prob` across `<think> + <ans>` achieved `0.869` ID AUROC (`0.878` Comb), taking the minimum token probability inside `<ans>` alone scored random (`0.481`). Per-token log-prob traces showed **all model uncertainty occurs inside `<think>` (`p ≈ 0.42–0.47`), whereas `<ans>` deterministically copies `<think>` at `p ≈ 1.0000` (`thr_80 = 0.9999`) even on completely wrong traces!**
2. **Calibration vs. Ranking Trade-Off & Open Safety Gap:**
   * **`U3_k_consistency`** dominates uncertainty ranking across every split (`0.873` ID / `0.888` OOD / `0.896` Comb+Adv; lowest `AURC = 0.468` ID / `0.696` Comb), lifting ID selective accuracy from `25.85% → 39.75%` at `60%` coverage.
   * **Frozen `U2_conf_head`** slashes calibration error **`2.4×–3.0×`** (`ID ECE_w: 0.720 → 0.239`, `Comb ECE_w: 0.865 → 0.365`, `Comb Brier: 0.842 → 0.244`) with **exact `0.0` backbone drift** and leads fair per-estimator contradiction abstention (`15.70%` F1 / `76.67%` hallucination vs `9.00% / 81.67%` for `U1_mean` and `9.07% / 82.33%` for `U3`). **Honest safety limit:** `76.7%` hallucination on adversarial contradictions remains far too high at `1.5M` scale, and `U2`'s OOD AUROC drops to `0.423`.
3. **Test-Time Compute Beats `2×` Parameter Scaling Rigorously (`5/5` Seeds!):**
   * Unweighted `maj@K` (`4.07% → 4.07%`) and `conf_maj@K` (`4.07% → 4.00%`) stayed flat from `K = 1` to `K = 32` because the model repeats identical systematic mistakes.
   * Prompt-only legal **`self_verify@K`** (checking `induce:` demo consistency + `<think>`/`<ans>` consistency with zero external simulator) broke the flat ceiling cleanly across all 5 seeds:
     * `1.5M self_verify@32` vs `1.5M K = 1`: **`+2.23 pp`**, $`t = +4.61,\ p = 0.00995`$ (`5/5` wins).
     * `1.5M self_verify@32` vs `1.5M maj@32`: **`+2.23 pp`**, $`t = +5.27,\ p = 0.00621`$ (`5/5` wins).
     * **`1.5M self_verify@32` vs `3.0M_looped_2x6 @ K = 1`**: **`+3.12 pp`**, $`t = +4.40,\ p = 0.01165`$ (`5/5` wins).
     * `1.5M self_verify@8` (`5.78%`) vs `3.0M @ K = 1`: **`+2.60 pp`**, $`t = +3.31,\ p = 0.02976`$ (`5/5` wins); even **`1.5M self_verify@4` (`5.11%`, `41.9 ms/p`) beats `3.0M @ K = 1` (`3.18%`, `61.7 ms/p`) on `5/5` seeds (`+1.93 pp, p = 0.0630`) at lower latency and half the parameters!**

---

## 6. Phase 3: `10M–50M` Parameter Scaling, Curated Bridge Ablation & Saturated `12M` RSI (`exp6_scale_10m_50m.py`)

**Artifact:** [results/exp6_scale_10m_50m.json](results/exp6_scale_10m_50m.json) (`1,032,813 B`; `53` `weights_only=True` checkpoints saved in gitignored `checkpoints_v2/exp6/`; `0` NaN/Inf; zero-leakage curated split `2,771` train / `251` test verified with `leakage_audit.clean = True`) · **Figure:** [figures/fig8_exp6_scale_10m_50m.svg](figures/fig8_exp6_scale_10m_50m.svg) · **Verification:** `tests/test_v2_scale_presets.py` & `tests/test_exp6_results_integrity.py` (`20/20` live checkpoint reloads at exact `0.0000 pp` diff including `50M` BF16; `10/10` calibrated checkpoints verified tensor-by-tensor at `0.0` backbone drift).

### 6.1 Part 6A: `1.5M → 50M` Scaling Law & `12M` 3-Way Architectural Pareto (`4.5M` Tokens, `1.5M` Milestone)

All `15` Part 6A runs trained on matched `4.50M` tokens (`superbpe_op_atomic`, `V = 1,024`, `Muon` + `AdamW`, dense intermediate probes) on a single 24 GB Apple M4 Pro, with `1.5M` milestone snapshots (`ms1.5M`), causal `<think>` corruptions, `FP32 / BF16 / FP8_sim` parity, and full `OOD-2/3/4op` & `16/32/64-op` extrapolation audits. Note actual curated token shares from raw training logs: `39.5%` (`1.78M`) on `1.5M`, `30.3–30.4%` (`1.37M`) on `12M` & `25M`, and `18.1%` (`0.81M`) on `50M`.

| Preset (`n` seeds) | Params (`tok/p`) | Prec. (`mb×ga`) | `ms1.5M` (%) | `L1 / L2 / L3` (%) | `avg(L1..L3)` `[min, max]` | `OOD 2 / 3 / 4op` (%) | `py16 / 32` · `st16 / 32` (%) | `curAI` F1 (%) | `think` Drop (pp) | Train `s` (`mps_drv` / `RSS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ar_1_5m_deltanet` (`3`) | `1.49M` (`3.01`) | `FP32` (`32×1`) | `19.88` | `65.93 / 43.70 / 30.00` | `46.54 ± 4.69` `[41.5, 50.7]` | `1.48 / 2.22 / 0.56` | `8.0 / 4.0` · `17.3 / 4.7` | `7.81 ± 3.53` | `+43.70` | `259 s` (`7.9 / 0.9 GB`) |
| `ar_12m_deltanet` (`3`) | `12.01M` (`0.37`) | `FP32` (`32×1`) | `29.01` | `81.85 / 61.85 / 44.82` | `62.84 ± 4.06` `[59.6, 67.4]` | `5.56 / 6.67 / 1.11` | `8.7 / 3.3` · `23.3 / 4.0` | `9.90 ± 1.03` | `+61.48` | `797 s` (`10.1 / 1.1 GB`) |
| **`ar_12m_looped`** (`3`, `2×4`) | `11.98M` (`0.38`) | `FP32` (`32×1`) | `30.62` | **`89.63 / 63.70 / 44.82`** | **`66.05 ± 0.56`** `[65.6, 66.7]` | `5.93 / 6.67 / 0.56` | `2.0 / 1.3` · `1.3 / 0.0` | `12.41 ± 3.65` | `+62.96` | `1,291 s` (`16.2 / 1.2 GB`) |
| `ar_12m_wreath_crt` (`3`) | `12.00M` (`0.38`) | `FP32` (`32×1`) | `27.29` | `78.52 / 50.37 / 35.19` | `54.69 ± 3.73` `[50.7, 58.2]` | `5.92 / 8.89 / 1.11` | `10.7 /` **`7.3`** · `16.7 /` **`6.0`** | `10.43 ± 0.58` | `+49.26` | `1,475 s` (`12.8 / 1.2 GB`) |
| `ar_25m_deltanet` (`2`) | `24.99M` (`0.18`) | `BF16` (`24×1`) | `28.52` | `81.66 / 68.34 / 45.00` | `65.00 ± 1.32` `[64.1, 65.9]` | `3.33 / 10.00 / 2.50` | `4.0 / 2.0` · `21.0 / 3.0` | `12.03 ± 2.68` | `+66.67` | `1,207 s` (`7.3 / 1.2 GB`) |
| **`ar_50m_deltanet`** (`1`) | **`49.76M`** (`0.09`) | `BF16` (`16×2`) | **`35.19`** | **`91.11 / 76.67 / 67.78`** | **`78.52`** *(single seed)* | **`10.00 / 12.22 / 5.00`** | **`18.0`** `/ 4.0` · **`26.0`** `/ 0.0` | **`14.62`** | **`+76.67`** | `2,261 s` (`6.9 / 1.2 GB`) |

#### Verified Part 6A Findings & Honest Trade-Offs
1. **Monotonic `+32.0 pp` Scaling Law & Strictly Monotonic Compositional OOD Extrapolation (`1.5M → 50M`):**
   * Even in the severely token-starved regime ($`0.09\text{–}0.38\text{ tok/param}`$), scaling `ar_deltanet` at fixed `4.5M` tokens climbs monotonically on ID `avg(L1..L3)` (`46.54% → 62.84% → 65.00% → 78.52%`) AND climbs **strictly monotonically on `OOD-3op` (`2.22% → 6.67% → 8.89% [Wreath CRT] → 10.00% → 12.22%`) and `OOD-4op` (`0.56% → 1.11% → 2.50% → 5.00%`)!**
   * Paired 3-seed `12M_deltanet` vs `1.5M_deltanet`: **`L1 +15.92 ± 1.28 pp`** ($`t = +21.47,\ p = 0.00216`$, `3/3`), `L2 +18.15 pp` (`3/3`, $`p = 0.1076`$), `L3 +14.82 pp` (`3/3`, $`p = 0.2186`$), `avg +16.30 pp` (`3/3`, $`p = 0.0839`$), `OOD-2op +4.08 pp` (`3/3`, $`p = 0.0534`$).
   * **`50M` BF16 Flagship Fits Comfortably on a 24 GB Laptop:** With BF16 autocast + `16×2` grad accumulation, `49.76M` parameters trained in `37.7 min` (`1,990 tok/s`) using only **`6.92 GB` MPS driver memory (`0.59 GB` active tensor memory, `1.23 GB` host RSS)**—lower peak driver memory than `FP32` `12M` (`10.1–16.2 GB`)! It hit `L3 = 67.78%` (`proc 66.67%`), `OOD-2/3/4op = 10.00 / 12.22 / 5.00%`, `py_16op = 18.0%`, `story_16op = 26.0%`, exact `0.00 pp` `BF16` & `FP8_sim` (`77.78%` vs `76.67%` `FP32`) quantization loss, and `100%` causal `<think>` (`76.67% → 0.00%` under mask/zero). *(Honest caveat: `50M` is `n = 1` seed `[42]` due to compute budget.)*
2. **Three-Way `12M` Architectural Pareto Trade-Off (No Single Winner Across Every Axis):**
   * **`ar_12m_looped` (`2×4 = 8L`, `d = 640`)** leads ID accuracy (`66.05 ± 0.56%`, remarkably tight `0.56%` std; `L1 89.63%`, `3/3` vs `12M_deltanet`) and `curated_ai F1` (`12.41%`), **but collapses on long-horizon extrapolation (`story_16op = 1.33%` vs `23.33%`, `-22.00 pp`, $`t = -7.20,\ p = 0.01874`$, `0/3`; `py_16op = 2.00%`, `0/3`)** and uses `16.2 GB` MPS driver memory (`1.62×` slower).
   * **`ar_12m_deltanet` (`8L`, `d = 352`)** is the best speed/balance default (`797 s`, `5,648 tok/s`, `46.4 ms/p` batched MPS).
   * **`ar_12m_wreath_crt` (`8L`, `d = 352`)** achieves **`3/3` full algebraic lock** (`snap_clk_ready = snap_box_ready = True`, `swap_neg_mean = 0.0`, `crt_valley = 0.0272–0.0297`, `swap_valley = 0.0028–0.0036`) and leads `12M` long-horizon & `OOD-3op` extrapolation (**`py_32op = 7.33%`, `story_32op = 6.00%`, `py_64op / st_64op = 2.00% / 2.00%`, `OOD-3op = 8.89%`**), at an honest ID cost (`avg = 54.69%`, `-8.15 pp` vs `12M_deltanet`, `0/3`, $`p = 0.1969`$), slowest wall clock (`1,475 s`), and seed-dependent `abl_py16op` causal gap (`+5.0 / +2.5 / -7.5 pp`, mean `0.0 pp`).
3. **Honest Negative Result — `curated_verifiable_strict = 0.00%` Across `1.5M–50M`:** Across all `15/15` Part 6A runs (including `50M`), held-out open-domain `verifiable_frontier` strict accuracy remained **`0.00%`**, even though format/process validity climbed cleanly (`89.7%` at `1.5M` → `93.3–97.8%` at `12M–50M`). Open-domain verifiable execution requires far more than `0.81–1.78M` curated tokens even at `50M` scale.

---

### 6.2 Part 6C: Paired 3-Seed `12M` Curated Bridge Ablation (Matched `4.5M` Tokens)

| `ar_12m_deltanet` Variant (`n = 3` Seeds, `4.50M` Tok) | Curated Share | `curated_ai` F1 (%) | `ai_think_38` F1 (%) | `L1` (%) | `L2` (%) | `L3` (%) | `avg(L1..L3)` (%) | `OOD-2 / 3 / 4op` (%) | `py16 / st16` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `proc_only` (`0` curated tok) | `0.0%` | `1.33 ± 0.20` | `0.21 ± 0.25` | `83.34 ± 3.85` | `68.52 ± 1.70` | `59.63 ± 5.70` | **`70.49 ± 2.52`** | `5.93 / 5.93 / 0.00` | **`22.7 / 34.7`** |
| `proc_plus_curated` (`1.37M` cur tok) | `30.3%` | **`9.90 ± 1.03`** | **`2.31 ± 1.04`** | `81.85 ± 1.70` | `61.85 ± 6.70` | `44.82 ± 8.91` | `62.84 ± 4.06` | `5.56 / 6.67 / 1.11` | `8.7 / 23.3` |
| **Paired Δ (`+curated − proc_only`)** | `+30.3%` | **`+8.57 pp` (`7.4×`)**<br>$`t=+12.02,\ p=0.00685`$ (`3/3`) | `+2.11 pp`<br>$`t=+2.82,\ p=0.1063`$ (`3/3`) | `-1.49 pp`<br>$`p=0.382`$ (`1/3`) | `-6.67 pp`<br>$`p=0.188`$ (`0/3`) | `-14.81 pp`<br>$`p=0.170`$ (`0/3`) | `-7.65 pp`<br>$`p=0.148`$ (`0/3`) | `-0.37 / +0.74 / +1.11` | `-14.0 / -11.3` |

* **Clean Quantitative Trade-Off:** Grounding `30.3%` of the matched `4.5M`-token budget on zero-leakage curated traces delivers a statistically significant **`7.4×` lift on open-domain `curated_ai_think_word_f1`** ($`+8.57\text{ pp},\ p = 0.00685`$, `3/3` wins) and enables non-zero `OOD-4op` (`1.11%` vs `0.00%`), at an honest matched-budget opportunity cost of `-7.65 pp` on procedural `avg(L1..L3)` (`-14.81 pp` on `L3`) because `1.37M` fewer tokens were spent on procedural chains.

---

### 6.3 Part 6B: Saturated-Bootstrap `12M` RSI & Pillar-A Reliability (`5` Seeds `[42, 123, 2026, 777, 999]`)

To eliminate `exp4`'s under-trained `B0` confound (`C0` jumping `+14.7 pp` on `L1`), Part 6B bootstrapped `ar_12m_deltanet` (`12.01M` params) for `1,200` `L1`+curated steps (`3.10M` tokens, `1.01M` curated, `591 s/seed`), pushing `val_L1` from `88.00 ± 0.93%` (`75%` mark) to **`94.22 ± 0.50%`** (`+6.22 ± 0.99 pp`, `5/5` seeds saturated) and fixed `L1` to **`93.56 ± 1.83%`**, before running `6` matched sessions (`384` RSI/control + `96` curated = exact **`480` gradient steps**) across `4` arms (`K = 6` rollouts, `120` challenges/session).

#### 5-Seed Saturated-Bootstrap `12M` RSI Scoreboard (`480` Matched Steps)

| Arm (`n = 5` Seeds) | `L1` Strict (%) | `L2` Strict (%) | `L3` Strict (%) | `mean(L1..L3)` `[min, max]` | `OOD-2op` (%) | `16op` (%) | `curAI` F1 (%) | Rollbacks (`Buf`) | Paired vs `C0` (`L2` / `mean` / `curAI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Saturated `B0_sat`* | `93.56 ± 1.83` | `17.33 ± 3.39` | `6.00 ± 1.27` | `38.96 ± 1.60` `[37.0, 41.1]` | `2.66` | `0.00` | `13.18 ± 4.37` | — | *`C0` vs `B0`: `L1 -0.00 pp (p=0.9951)`!* |
| **`C0_fixed_data`** | **`93.55 ± 1.22`** | `20.89 ± 2.53` | `6.89 ± 0.93` | `40.44 ± 1.32` `[38.5, 42.2]` | **`2.89`** | `0.20` | `10.05 ± 2.18` | `0/30` (`0`) | *Plateaued `L1`; `L2 +3.56 pp (p=0.0507)` vs `B0`* |
| `A2_goldilocks_sft` | `92.00 ± 2.53` | `21.11 ± 3.04` | `6.45 ± 1.22` | `39.85 ± 1.24` `[37.8, 40.7]` | `2.66` | `0.00` | `10.07 ± 1.72` | `0/30` (`290`) | `L2 +0.22 pp (p=0.861)`, `mean -0.59 pp (p=0.160)` |
| **`A3_grpo_rloo`** | `93.33 ± 1.11` | **`22.22 ± 1.76`** | `6.23 ± 0.99` | **`40.59 ± 0.77`** `[40.0, 41.9]` | `2.66` | `0.20` | **`12.01 ± 4.21`** | `0/30` (`289`) | `L2 +1.33 pp (p=0.178, 3/5)`, `curAI +1.96 pp (p=0.181, 4/5)` |
| `A4_simpo_dpo` | `91.78 ± 2.79` | `19.78 ± 2.27` | **`7.11 ± 1.68`** | `39.56 ± 1.53` `[37.4, 41.5]` | **`2.89`** | **`0.60`** | `11.72 ± 3.83` | `0/30` (`276`) | `L3 +0.22 pp (p=0.847)`, `16op +0.40 pp (3/5)`, `mean -0.89 pp` |

* **Brutally Honest Saturated-`12M` RSI Verdict:**
  1. **Bootstrap saturation succeeded cleanly (`5/5` seeds):** `C0_fixed_data` had **exact `0.00 pp` drift on `L1`** vs `B0_sat` ($`-0.00 \pm 1.36\text{ pp},\ t = -0.007,\ p = 0.99508`$), permanently removing `exp4`'s `+14.7 pp` `L1` confound—though continued `L1`+curated replay still yielded a small positive transfer to `L2/L3` (`mean_L2_L3 +2.22 pp`, $`p = 0.00868`$, `5/5`).
  2. **Zero rollbacks & high `<think>` faithfulness (`0/30` rollbacks per arm):** Unlike `exp4`'s `23–27/40` `GRPO/SimPO` rollbacks at `1.5M`, every `12M` RSI arm ran `0/30` rollbacks while lifting `<think>` faithfulness among answer-correct rollouts from **`91.2% → 95.2%` (`A2`) / `95.6%` (`A3`) / `92.8%` (`A4`)**.
  3. **Yet NO RSI arm achieved a statistically significant win ($`p < 0.05`$) over step-matched `C0_fixed_data`!** Across all `3` arms and every metric, paired $`p \ge 0.12`$: `A3_grpo_rloo` nudged ahead directionally on `L2` (`+1.33 pp, 3/5`), `mean` (`+0.15 pp`), and `curAI` (`+1.96 pp, 4/5`), while `A4_simpo_dpo` led `L3` (`7.11%`) and `16op` (`0.60%, 3/5`). **Root diagnosis:** with `120` challenges/session × `K = 6` rollouts, each session harvested only **`4.5–6.0` Goldilocks frontier problems** (`276–290` cumulative verified traces over `6` sessions), which is simply too sparse a discovery stream over `480` steps to outrun `C0`'s residual transfer. **Frontier discovery volume—not parameter scale alone—is the remaining bottleneck for genuine RSI.**

#### `12M` Pillar-A Calibration, Selective Prediction & TTC (`5` Seeds, `10/10` Checkpoints at `0.0` Backbone Drift)

For every seed, we calibrated both `control_C0` and the validation-selected `best_val_rsi` arm (`A2_goldilocks_sft` on `4/5` seeds `[42, 123, 999, 2026]`, `A4_simpo_dpo` on `seed=777`) with frozen backbones (`backbone_max_drift = 0.0` across `10/10` checkpoints) and fair per-estimator 80%-coverage thresholds (`abstention_thresholds_80_by_estimator`).

| Arm (`n = 5`) · Estimator | `ID` AUROC | `Comb+Adv` AUROC | `ID` / `Comb` `ECE_w` | `Comb` Brier | `ID` Sel@80 / @60 (Base `40.5%`) | `Comb` `AURC` | `Abstain F1` (%) | `Contrad. Halluc.` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0` · `U1_mean_tok_prob` | `0.864 ± 0.035` | `0.839 ± 0.037` | `0.579 / 0.787` | `0.757` | `49.81% / 61.24%` | `0.654` | `7.44 ± 3.99` | `85.00 ± 8.16` |
| `C0` · `U1_min_ans_prob` | **`0.573 ± 0.035`** | `0.626 ± 0.024` | `0.590 / 0.769` | `0.761` | `42.50% / 45.31%` | `0.788` | **`14.26 ± 4.30`** | **`66.00 ± 11.99`** |
| `C0` · **`U2_conf_head`** *(frozen+T)* | `0.723 ± 0.048` | `0.722 ± 0.043` | **`0.138 / 0.239`** | **`0.205`** | `45.93% / 52.84%` | `0.706` | `12.16 ± 2.59` | `78.33 ± 5.14` |
| `C0` · **`U3_k_consistency`** | **`0.908 ± 0.023`** | **`0.937 ± 0.008`** | `0.429 / 0.536` | `0.411` | `49.54% /` **`63.83%`** | **`0.560`** | `7.56 ± 4.82` | `85.00 ± 9.35` |
| `RSI` · `U1_mean_tok_prob` | `0.862 ± 0.030` | `0.847 ± 0.035` | `0.582 / 0.794` | `0.767` | `49.91% / 61.23%` | `0.655` | `7.68 ± 1.99` | `82.33 ± 6.08` |
| `RSI` · `U1_min_ans_prob` | **`0.526 ± 0.051`** | `0.582 ± 0.047` | `0.594 / 0.784` | `0.777` | `41.48% / 41.61%` | `0.807` | **`13.45 ± 4.47`** | **`69.00 ± 11.52`** |
| `RSI` · **`U2_conf_head`** *(frozen+T)* | `0.701 ± 0.063` | `0.692 ± 0.057` | **`0.134 / 0.269`** | **`0.216`** | `45.65% / 51.11%` | `0.722` | `10.49 ± 4.91` | `84.00 ± 6.08` |
| `RSI` · **`U3_k_consistency`** | **`0.898 ± 0.018`** | **`0.937 ± 0.010`** | `0.451 / 0.559` | `0.434` | `49.72% /` **`65.31%`** | **`0.557`** | `7.17 ± 1.76` | `83.33 ± 5.27` |

* **Scaling Reliability from `1.5M` (`exp5`) → `12M` (`exp6`):**
  1. **Ranking & Calibration Both Jump Sharply with Scale:** `U3_k_consistency` lifts `Comb+Adv` AUROC from `0.896 →` **`0.937`** (`ID` AUROC `0.873 → 0.908/0.898`), raising `ID Sel@60` to **`63.83%` (`C0`) / `65.31%` (`RSI`)** (`+23.4–24.7 pp` over `40.4–40.6%` base accuracy). Frozen `U2_conf_head` nearly **halves `ID ECE_w` from `0.239 → 0.138 / 0.134`** (`4.2×–4.3×` lower than `U1_mean`'s `0.579–0.582`) and cuts `Comb ECE_w` from `0.365 → 0.239 / 0.269`.
  2. **`exp5`'s `<ans>`-Copying Lock Reproduces at `8×` Scale:** `U1_min_ans_prob` stays weak (`0.526–0.573` ID AUROC, `thr_80 = 1.000`), confirming `<think>` remains the sole locus of token-level uncertainty.
  3. **Honest Safety & `12M` TTC Findings:** Contradiction hallucination remains high (`66.0%–85.0%` across all estimators; `U1_min_ans`'s `66–69%` stems from `thr_80 = 1.000` triggering high-rate abstention rather than real contradiction detection). On `12M` `K = 1..8` TTC (`N = 240` hard `L2+L3+OOD2` prompts), oracle `pass@8` rises cleanly (`11.08% → 13.92%` on `C0`; `11.75% → 14.58%` on `RSI`, `+2.84 pp`), whereas prompt-only `self_verify@8` stays flat (`11.08% → 11.00%` / `11.75% → 11.75%`) because `95%`-faithful `12M` rollouts almost never violate `<think>`/`<ans>` self-consistency anymore—showing that higher-scale TTC needs stronger external or learned verifiers!

---

## 7. Final Executive Synthesis & Brutally Honest Limitations (`exp0`–`exp6`)

| Research Pillar | What Decisively Won (Verified Multi-Seed Evidence) | What Failed, Plateaued, or Remains Open (Zero Hype) |
| :--- | :--- | :--- |
| **Phase 0: `v1.0` Forensic Audit (`exp0`)** | Pinpointed all `7` root defects (`0.000000 pp` reproduction): `0.0` cross-token Jacobian in L1–19, `97.73%` dead `h_deep` gradient, `35.31%` (`220/623`) self-play hallucination, **`0.00 pp`** Pass 1–3 `<think>` causal drop, `28.12%` `L3 induce:` ambiguity, Bug #6 rollback flag desync, Bug #7 `prose_mode` batch mismatch (`-4.46 pp`). | `v1.0`'s ceiling was architectural (`exp4c` proved fixing all `6` RSI-loop bugs externally still failed to beat `v1.0`'s fixed-data control). |
| **Phase 1A: Param & Token Efficiency (`exp1`, `exp2`)** | `1.5M_looped_2x4` (`1.50M`, `1.0M` tok) hit **`15.48 ± 0.31%` avg** (`L2 = 12.22%`, `9.2×` `1.5M_unshared` `1.33%`; `+7.63 pp` / `1.97×` over `3.0M_unshared` `7.85%`, $`p = 0.000044`$, `5/5`; `0.5M_looped_2x6` `23.32` cap/1M = `9.0×` `3.0M_unshared`) with `0.00 pp` `FP8 E4M3` loss. **Dense intermediate probes (`+6.52 pp` vs `<think>+<ans>`, $`p = 0.000477`$; `+16.52 pp` vs `<ans>`-only)**, **Muon (`+6.44 pp` vs AdamW at `1.5M` tok, $`p = 0.00420`$; `2.76×` at `500K`: `11.04%` vs `4.00%`)**, and **`superbpe_op_atomic` (`+7.48 pp` vs `tok_bpe` at `1.5M` tok, $`p = 0.00363`$; `2.967` vs `2.302 B/tok` = `-22.4%` tokens/byte; `4.14%` vs `0.22%` at `500K`)** drove the largest efficiency gains. | Offline SFT Goldilocks sampling (`2d`) was statistically null (**`+1.04 pp`**, `27.63%` vs `26.59%`, $`p = 0.4068`$, `3/5`). `3.0M` unshared severely under-trained at `1.0M` tokens (**`7.85%`** vs **`12.66%`** `3.0M_looped_2x6` and **`15.48%`** `1.5M_looped_2x4`). |
| **Phase 1B: Wreath v1.2 & Decoding (`exp3`)** | Autoregressive decoding flipped `<think>` from **epiphenomenal (`+0.67 / -0.22 pp` in `M4`/`M5` diffusion/semi-AR)** to **causally load-bearing (`+14.0 to +28.0 pp` in `exp3`, rising to `+43.7 to +76.7 pp` in `exp6`)**; `M1_ar_deltanet` ran `12.74 ms/p` (`B = 32` MPS = `4.5×–6×` faster than AR Wreath `52–77 ms/p`), while `M4`/`M5` diffusion ran `1.86–1.89 ms/p` (`6.8×` faster than `M1`). `M6_ar_wreath_v12_crt` achieved clean algebraic lock (`swap_neg = 0.0`, `crt_valley = 0.0248–0.0297`) and led `L3` (`13.56%` at `1.5M`) & `32–64 op` extrapolation (`py32 = 7.33%` at `12M`). | Naive Wreath looping (`M2b`) dropped **`-9.34 pp` avg** (`17.41%` vs `26.74%`, $`p = 0.0341`$, `5/5`; `L2 = 14.00%`, collapsing to `0.00%` under `Tracker Off`). `M6_crt` traded `-8.15 pp` ID `avg` vs plain DeltaNet at `12M` ($`p = 0.197`$) and showed seed-dependent `abl_py16op` variance (`mean 0.0 pp`). |
| **Phase 2A: `1.5M` RSI, WSP & Curated (`exp4`, `4b`, `4c`)** | **KL anchor + Goldilocks/RLOO/SimPO (`A2–A4`)** eliminated rollbacks (`0/40` vs `23–27/40` on `A1`) and lifted rollout `<think>` faithfulness (`88.9% → 96.3–96.6%`). **WSP (`exp4b`)** achieved `0.0` permanent backbone drift, `3.30–3.73×` faster adaptation than AdamW, `0.00 / -0.21 pp` vs `-7.91 / -13.96 pp` keep-set forgetting, beat `C0_untouched` target NLL `5/5` ($`p \le 0.0011`$), and `46.2%` OOD self-diagnosis (`3.7×` chance). `v2.0` beat bug-fixed `v1.0` rigorously (`+10.89 pp` `L1`, `+1.55 pp` `L3`, $`p \le 0.012`$, `5/5`). | **NO RSI arm beat step-matched `C0_fixed_data` rigorously (`p < 0.05`) at either `1.5M` (`exp4`) or `12M` (`exp6`)!** **WSP failed both falsification controls** (`B_random_diag` tied at `diff = +0.0000`, $`p = 1.00 / 0.374`$ = diagnosis bypass; `B_shuffled_delta` kept `88–92%` of gain, $`p = 0.309 / 0.316`$ = generic low-norm patch) with **`0.00%` greedy exact flips**. `curated_verifiable_strict` stayed **`0.00%`** from `1.5M` to `50M`. |
| **Phase 2B–3: Reliability, TTC & `10M–50M` Scaling (`exp5`, `exp6`)** | Discovered `<ans>`-copying blindness (`U1_min_ans` AUROC `0.481` at `1.5M`, `0.526–0.573` at `12M`). Scaling `1.5M → 50M` yielded a **`+32.0 pp` monotonic ID scaling law** (`46.5% → 78.5%`) and **strictly monotonic `OOD-3op` (`2.22% → 12.22%`) / `OOD-4op` (`0.56% → 5.00%`)** on a 24 GB Mac (`50M` BF16 = `6.92 GB` MPS drv). At `1.5M`, legal `self_verify@4` Pareto-beat `3.0M @ K = 1` (`5.11%` vs `3.18%`, `41.9` vs `61.7 ms`). At `12M`, `U3` hit **`0.937` Comb+Adv AUROC** and frozen `U2` halved `ID ECE_w` to **`0.134`**. | Even with `12M` saturated `B0` (`C0 L1 diff = 0.00 pp`), `~5` Goldilocks discoveries/session (`480` steps) could not beat `C0` (`p >= 0.12`). Contradiction hallucination stayed `66–85%`. `12M` `self_verify@8` flattened once `<think>` hit `95%` consistency. `50M` run is `n = 1` seed (`4.5M` tok = `0.09 tok/p`, severely under-trained). |

**Bottom Line:** On a single 24 GB laptop, architectural discipline (`AR DeltaNet + looped width + dense intermediate probes + Muon + op-atomic tokenization`), calibrated frozen confidence heads, and BF16 scaling up to `50M` parameters deliver **massive, verified, multi-seed reasoning and reliability gains**—while **true recursive self-improvement and diagnosis-conditioned weight editing remain genuinely hard**, demanding both a saturated bootstrap AND orders-of-magnitude higher frontier discovery volume than short micro-sessions supply.

---

## 8. Local Verification & Reproduction Commands (`v2.0` Core Suite)

```bash
# 1. Run the ENTIRE verification & privacy/hygiene pytest suite (CPU + MPS; final count recorded in results/verification_summary.json)
python3 -m pytest tests/ -v

# 2. Regenerate all publication-grade vector SVG figures directly from results/*.json
python3 scripts/generate_figures.py
```

For beginner-friendly PyTorch explanations and runnable CPU code snippets covering every discovery from Phase 0 through Phase 4 (`exp0`–`exp10`), start at [learning/00_start_here.md](learning/00_start_here.md).

---

## 9. Phase 4A (`v3.0`) — Experiment 8: Targeted Weight-Space Programming v2.0 (`exp8_targeted_wsp_v2.py`)

**Artifact:** [results/exp8_targeted_wsp_v2.json](results/exp8_targeted_wsp_v2.json) (`381,103 B`; `10` runs = `2` scales [`1.5M`, `12M`] × `5` seeds `[42, 123, 2026, 777, 999]`; `10/10` `weights_only=True` checkpoints in gitignored `checkpoints_v2/exp8/`; `leakage_audit.clean = True` and `base_weight_max_drift = 0.0` on `10/10` runs; `100.0%` cross-skill donor rate on `B_shuffled_delta`) · **Implementation:** [philosopher_v2/wsp_v2.py](philosopher_v2/wsp_v2.py) · **Figure:** [figures/fig9_exp8_targeted_wsp_v2.svg](figures/fig9_exp8_targeted_wsp_v2.svg) · **Verification:** `tests/test_exp8_results_integrity.py` (`10/10` CPU checkpoint reloads: `0.0` `gold_poison_diff`, `||B@A||_F <= 1.25`, functional-vs-inplace `< 1e-5`, exact `0.0` post-revert backbone drift).

### 9.1 Architectural Redesign: Closing `exp4b`'s Three Falsification Catches

In `exp4b` (Section 5.2), `HyperLoRAEditor` beat `C0_untouched` with zero forgetting (`+0.0537` ID / `+0.0609` OOD), but failed both causal specificity controls (`B_random_diag` tied at `p = 1.00`, `B_shuffled_delta` kept `88–92%` of gain) and produced `0.00%` greedy exact flips due to tiny norms ($`\|\Delta W\|_F \approx 0.028`$). `wsp_v2.py` redesigns the editor around four structural constraints:

1. **Diagnosis-Routed `M = 8` Skill-Basis Bank (`ContrastiveSkillHyperLoRA`):** Every editable layer holds `8` dedicated rank-`8` skill LoRA bases plus a small rank-`4` residual FiLM-gated by the diagnosis routing distribution $`w = \operatorname{softmax}(\text{diag\_logits} / \tau)`$ ($`\tau = 0.35`$):
   ```math
   \Delta W = \sum_{m=0}^{7} w_m \alpha_m \left(B_m \operatorname{diag}(\gamma_m) A_m\right) + B_{\text{res}}(w, c)\, A_{\text{res}}(w, c)
   ```
   Exact rank concatenation prevents cross-terms ($`B_m A_n`$ for $`m \neq n`$), the skill bank carries `>= 80%` of the Frobenius budget (`residual_norm_ratio = 0.20`), and total per-layer norm is strictly bounded by `max_edit_norm = 1.25` (up `5×` from `0.25` in `exp4b`).
2. **Gold-Free Synthesis + Ontology Sort Features (`SkillDiagnosisHeadV2`):** Diagnoses failed traces strictly from frozen hidden states, log-prob statistics, verifier error signals, and `8` prompt-only ontological sort features—zero gold traces touch the synthesizer (`0.0` `gold_poison_diff` verified live on CPU!).
3. **Contrastive Skill-Specificity Meta-Loss:** Meta-training (`180` steps at `1.5M`, `710,809` WSP params = `47.56%` of frozen `1,494,497` `B0`, `300.9 s/seed`; `120` steps at `12M`, `2,052,193` WSP params = `17.09%` of frozen `12,011,441` `B0_sat`, `479.7 s/seed`) optimizes target recovery NLL jointly with keep-set NLL+KL preservation (`lambda_keep = 0.80, lambda_keep_kl = 0.50`), orthogonality (`lambda_ortho = 0.05`), and an ontology-weighted contrastive margin penalty (`lambda_contrast = 1.50, contrast_margin = 0.25`, `cross_branch_weight = 1.40` vs `same_branch_weight = 0.85`) that explicitly penalizes mismatched-skill patches.
4. **1-Round (`WSP_v2_Targeted`) vs. 2-Round (`WSP_v2_2Round`):** Evaluates whether composing a second rank-concatenated patch (`(B1@A1) + alpha2*(B2@A2)`) on remaining failures adds value over single-pass synthesis.

### 9.2 Complete 5-Seed Results Across `1.5M` & `12M` Scales (ID Recovery & Unseen OOD Meta-Generalization)

| Scale & Split (`Diag Acc`) | Arm (`n = 5` Seeds) | Target NLL | Target NLL Gain vs `C0` `[min, max]` | Target Greedy Flip (%) `[min, max]` | Keep-Set Strict (%) | Keep Forgetting vs `C0` | Mean $`\|\Delta W\|_F`$ | Latency (`ms`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.5M` ID** (`64.8%` tok / `66.3%` ep) | `C0_untouched` | `0.7682` | `+0.0000` | `0.00 ± 0.00` | `71.04 ± 4.96` | `0.00 pp` | `0.000` | `0.0` |
| | `B_grad_kstep` *(3-st gold)* | `0.6560` | `+0.1123 ± 0.0522` `[+0.053, +0.170]` | `3.25 ± 1.86` `[1.04, 5.83]` | `64.37 ± 4.19` | **`-6.67 pp`** | `0.450` | `126.9` |
| | `B_random_diag` *(perm)* | `0.8036` | `-0.0354 ± 0.1263` `[-0.219, +0.134]` | `5.08 ± 2.37` `[2.50, 8.33]` | `66.25 ± 3.94` | `-4.79 pp` | `0.780` | — |
| | `B_shuffled_delta` *(`100%` x-skill)* | `0.7764` | `-0.0082 ± 0.0152` `[-0.026, +0.007]` | `1.91 ± 0.82` `[1.04, 3.12]` | `70.00 ± 7.77` | `-1.04 pp` | `0.825` | — |
| | **`WSP_v2_Targeted`** *(1-pass)* | **`0.4455`** | **`+0.3228 ± 0.0889`** `[+0.216, +0.396]` | **`3.27 ± 1.98`** `[1.25, 6.25]` | **`69.58 ± 6.65`** | **`-1.46 pp`** (`4.6×` less) | `0.847` | **`76.2`** (`1.67×`) |
| | `WSP_v2_2Round` | `0.4334` | `+0.3348 ± 0.1023` `[+0.206, +0.435]` | `3.27 ± 1.32` `[1.25, 4.17]` | `66.88 ± 6.80` | `-4.16 pp` | `1.105` | `349.2` |
| **`1.5M` OOD** (`69.6%` tok / `71.3%` ep) | `C0_untouched` | `1.4741` | `+0.0000` | `0.00 ± 0.00` | `71.46 ± 7.67` | `0.00 pp` | `0.000` | `0.0` |
| | `B_grad_kstep` *(3-st gold)* | `1.2577` | `+0.2164 ± 0.0496` `[+0.160, +0.294]` | `0.00 ± 0.00` | `62.92 ± 8.86` | **`-8.54 pp`** | `0.451` | `141.4` |
| | `B_random_diag` *(perm)* | `1.4765` | `-0.0024 ± 0.1401` `[-0.197, +0.176]` | `0.00 ± 0.00` | `69.17 ± 6.78` | `-2.29 pp` | `0.809` | — |
| | `B_shuffled_delta` *(`100%` x-skill)* | `1.5025` | `-0.0284 ± 0.0324` `[-0.063, +0.003]` | `0.00 ± 0.00` | `70.83 ± 8.20` | `-0.63 pp` | `0.844` | — |
| | **`WSP_v2_Targeted`** *(1-pass)* | **`0.8444`** | **`+0.6297 ± 0.0915`** `[+0.511, +0.763]` | `0.21 ± 0.47` `[0.00, 1.04]` | **`71.25 ± 7.39`** | **`-0.21 pp`** (`40.7×` less) | `0.848` | **`72.5`** (`1.95×`) |
| | `WSP_v2_2Round` | `0.7739` | `+0.7002 ± 0.1102` `[+0.570, +0.872]` | `0.00 ± 0.00` | `69.17 ± 8.98` | `-2.29 pp` | `1.119` | `348.4` |
| **`12M` ID** (`51.3%` tok / `47.5%` ep) | `C0_untouched` | `1.0718` | `+0.0000` | `0.00 ± 0.00` | `96.46 ± 2.16` | `0.00 pp` | `0.000` | `0.0` |
| | `B_grad_kstep` *(3-st gold)* | `0.8404` | `+0.2313 ± 0.1354` `[+0.067, +0.417]` | `2.92 ± 2.89` `[0.00, 7.29]` | **`65.00 ± 8.98`** | **`-31.46 pp`** *(severe!)* | `0.905` | `220.6` |
| | `B_random_diag` *(perm)* | `1.0683` | `+0.0035 ± 0.2336` `[-0.246, +0.341]` | `2.96 ± 2.01` `[0.00, 5.21]` | `94.58 ± 3.93` | `-1.87 pp` | `0.707` | — |
| | `B_shuffled_delta` *(`100%` x-skill)* | `1.1359` | `-0.0642 ± 0.0595` `[-0.146, +0.019]` | `4.48 ± 3.49` `[1.04, 9.38]` | `93.96 ± 2.25` | `-2.50 pp` | `0.772` | — |
| | **`WSP_v2_Targeted`** *(1-pass)* | **`0.4673`** | **`+0.6044 ± 0.1077`** `[+0.479, +0.725]` | **`4.00 ± 1.66`** `[2.29, 6.25]` | **`96.04 ± 2.26`** | **`-0.42 pp`** (**`75.6×` less!**) | `0.775` | **`124.0`** (`1.78×`) |
| | `WSP_v2_2Round` | `0.4716` | `+0.6001 ± 0.1126` `[+0.471, +0.715]` | `3.16 ± 1.78` `[2.08, 6.25]` | `91.46 ± 3.07` | `-5.00 pp` | `1.020` | `633.9` |
| **`12M` OOD** (`76.8%` tok / `75.0%` ep) | `C0_untouched` | `1.7759` | `+0.0000` | `0.00 ± 0.00` | `97.08 ± 1.55` | `0.00 pp` | `0.000` | `0.0` |
| | `B_grad_kstep` *(3-st gold)* | `1.2718` | `+0.5041 ± 0.2725` `[+0.216, +0.937]` | `0.00 ± 0.00` | **`48.33 ± 18.61`** | **`-48.75 pp`** *(catastrophic!)* | `0.901` | `248.8` |
| | `B_random_diag` *(perm)* | `1.8365` | `-0.0607 ± 0.2158` `[-0.348, +0.158]` | `0.00 ± 0.00` | `95.00 ± 4.06` | `-2.08 pp` | `0.757` | — |
| | `B_shuffled_delta` *(`100%` x-skill)* | `1.9365` | `-0.1606 ± 0.1095` `[-0.312, -0.040]` | `0.00 ± 0.00` | `90.21 ± 3.73` | `-6.88 pp` | `0.825` | — |
| | **`WSP_v2_Targeted`** *(1-pass)* | **`0.7175`** | **`+1.0584 ± 0.3020`** `[+0.776, +1.477]` | `0.00 ± 0.00` | **`96.46 ± 2.16`** | **`-0.62 pp`** (**`78.1×` less!**) | `0.814` | **`139.5`** (`1.78×`) |
| | `WSP_v2_2Round` | `0.6883` | `+1.0875 ± 0.3342` `[+0.752, +1.537]` | `0.00 ± 0.00` | `90.21 ± 3.80` | `-6.87 pp` | `1.061` | `702.0` |

### 9.3 Paired 5-Seed Falsification Matrix (`16/16` Target NLL Wins) & Brutally Honest Caveats

1. **All `16/16` Target NLL Falsification Controls Passed Rigorously (`5/5` Seeds, $`p \le 0.0107`$):**
   * **`1.5M` ID:** `WSP_v2_Targeted` beat `C0` (`+0.3228`, $`t = +8.11,\ p = 0.00125`$), `B_random_diag` (`+0.3581`, $`t = +5.03,\ p = 0.00732`$), `B_shuffled_delta` (`+0.3310`, $`t = +8.19,\ p = 0.00121`$), AND gold-oracle `B_grad_kstep` (`+0.2105`, $`t = +6.00,\ p = 0.00388`$) — all `5/5`!
   * **`1.5M` OOD:** beat `C0` (`+0.6297`, $`p = 0.000104`$), `B_random_diag` (`+0.6321`, $`p = 0.000567`$), `B_shuffled_delta` (`+0.6581`, $`p = 0.000046`$), AND `B_grad_kstep` (`+0.4133`, $`p = 0.000042`$) — all `5/5`!
   * **`12M` ID:** beat `C0` (`+0.6044`, $`t = +12.55,\ p = 0.000232`$), `B_random_diag` (`+0.6009`, $`t = +4.51,\ p = 0.01074`$), `B_shuffled_delta` (`+0.6686`, $`t = +9.28,\ p = 0.000752`$), AND `B_grad_kstep` (`+0.3731`, $`t = +8.26,\ p = 0.00117`$) — all `5/5`!
   * **`12M` OOD:** beat `C0` (`+1.0584`, $`t = +7.84,\ p = 0.00143`$), `B_random_diag` (`+1.1191`, $`t = +4.85,\ p = 0.00836`$), `B_shuffled_delta` (`+1.2190`, $`t = +6.63,\ p = 0.00268`$), AND `B_grad_kstep` (`+0.5543`, $`t = +13.18,\ p = 0.000191`$) — all `5/5`! Notice both `B_random_diag` and `B_shuffled_delta` dropped to zero or *negative* NLL gain (`-0.002` to `-0.161`), definitively proving `exp4b`'s diagnosis bypass and generic-patch collapse are solved!
2. **Massive Retention & Speed Win at `12M` Scale:** On the saturated `12M` model, `3`-step AdamW (`B_grad_kstep`) blew up keep-set accuracy by **`-31.46 pp` (ID)** and **`-48.75 pp` (OOD)**, whereas 1-pass `WSP_v2_Targeted` held keep forgetting to **`-0.42 pp` (ID; `75.6×` less, $`p = 0.00248`$, `5/5`)** and **`-0.62 pp` (OOD; `78.1×` less, $`p = 0.00337`$, `5/5`)** at `1.78×` lower latency (`124–140 ms` vs `221–249 ms`) with exact **`0.0` permanent backbone drift**. Even vs `B_shuffled_delta` on `12M` OOD, `WSP_v2_Targeted` preserved `+6.25 pp` more keep-set accuracy ($`p = 0.02428`$, `5/5`).
3. **Brutally Honest Caveats (`exp8`):**
   * **ID Greedy Flip Specificity vs. Noisy Controls Is Not Yet Significant:** `WSP_v2_Targeted` achieved real `5/5`-seed positive greedy flips vs `C0` on ID (`3.27 ± 1.98%`, $`p = 0.0209`$ at `1.5M`; **`4.00 ± 1.66%`**, $`p = 0.00573`$ at `12M`; `overall_targeted_wsp_success = True` on ID at both scales). However, paired flip-rate differences vs `B_random_diag` (`5.08%` at `1.5M`, $`p = 0.309`$; `2.96%` at `12M`, $`p = 0.414`$) and `B_shuffled_delta` (`1.91%` at `1.5M`, $`p = 0.0734`$; `4.48%` at `12M`, $`p = 0.593`$) were **not significant ($`p \ge 0.073`$)**. Large-norm ($`\|\Delta W\|_F \approx 0.71\text{–}0.83`$) random/mismatched edits hurt average token NLL while still perturbing borderline argmax rollouts enough to produce noisy flips.
   * **OOD Discrete Greedy Flip Ceiling (`overall_targeted_wsp_success = False` on OOD):** Despite huge `+0.6297` (`1.5M`) and `+1.0584` (`12M`) OOD target NLL gains, discrete OOD exact flips stayed at **`0.21%` (`1.5M`)** and **`0.00%` (`12M`)** across all 6 arms (including gold-oracle `B_grad_kstep`!). Reducing multi-token OOD NLL from `1.78 → 0.72` is still short of flipping every single token in a 30+ token `<think>`+`<ans>` chain to exact match.
   * **1-Round Pareto-Dominates 2-Round:** `WSP_v2_2Round` triggered on `100.0%` of episodes, cost `4.6×–5.1×` more latency (`349 ms` vs `76 ms` at `1.5M`; `634–702 ms` vs `124–140 ms` at `12M`), delivered zero ID flip gain (`3.27%` vs `3.27%`; `3.16%` vs `4.00%`), and significantly worsened keep-set forgetting (`-4.16` vs `-1.46 pp` at `1.5M` ID, $`p = 0.0255`$; `-6.87` vs `-0.62 pp` at `12M` OOD, $`p = 0.0257`$).

---

## 10. Phase 4B (`v3.0`) — Experiment 10: Formal Ontology Research & 5-Seed Neuro-Symbolic Ablations (`exp10_ontology_ablation.py`)

**Research Brief:** [docs/ontology_research_brief.md](docs/ontology_research_brief.md) (`26` primary KR&R / neuro-symbolic / RSI references) · **Implementation:** [philosopher_v2/ontology_module.py](philosopher_v2/ontology_module.py) · **Artifact:** [results/exp10_ontology_ablation.json](results/exp10_ontology_ablation.json) (`30/30` prod `weights_only=True` checkpoints in gitignored `checkpoints_v2/exp10/prod/`, `650.4 s` final `--resume` pass duration logged in `total_wall_seconds`, `zero_leakage_verified = True`, `all_backbones_zero_drift = True`, zero simulator/oracle in `O3`) · **Figure:** [figures/fig10_exp10_ontology_ablation.svg](figures/fig10_exp10_ontology_ablation.svg) · **Verification:** `tests/test_exp10_results_integrity.py` (`0.0000 pp` exact CPU reload parity on `10A M1_s42`, `10A O1_s42`, `10B O2_s42` + active `ontology_enabled=False` toggle verified).

### 10.1 Part 10A: Soft Input Sort Bottleneck (`O1_TypedOntologyEncoder` vs. Param-Matched `M1_ar_deltanet`, `n = 5` Seeds)

Matched strictly on parameters (`1,396,620` vs `1,394,817`, **`+0.129%`**, `within_2pct = True`, `0` dead parameters at step 1) and exact consumed tokens (`1,501,032` tokens, `800.6` steps, `Muon`, `superbpe_op_atomic`, `79.3 s` vs `69.1 s`), `O1` adds a differentiable `5`-coarse / `10`-fine sort hierarchy encoder (`d_onto = 32`, learned residual gate `0.17 ± 0.01`) trained with sort supervision, filler-nullspace invariance, and `induce:` equivalence alignment.

| Variant (`n = 5` Seeds, `1.50M` Tok) | Params | `L1` (%) | `L2` (%) | `L3` (%) | `avg(L1..L3)` `[min, max]` | `OOD-2 / 3op` (%) | `16-op` Avg (%) | `Unseen Fillers` (%) | `Paraphrases` / `OOR` (%) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_ar_deltanet` (Baseline) | `1,394,817` | `53.33 ± 3.24` | `24.67 ± 3.28` | `10.89 ± 2.65` | `29.63 ± 2.85` `[26.3, 33.7]` | `0.67 / 1.55` | `1.40 ± 0.89` | **`7.67 ± 2.79`** | `0.33 / 0.00` |
| `O1_TypedOntologyEncoder` | `1,396,620` | `54.89 ± 2.31` | `24.45 ± 3.93` | `8.67 ± 4.61` | `29.33 ± 2.36` `[25.6, 31.9]` | `1.33 / 1.33` | `2.20 ± 1.48` | `5.00 ± 3.12` | `0.33 / 0.00` |
| **Paired Δ (`O1 − M1`)** | `+0.129%` | `+1.56 pp`<br>$`p=0.160`$ (`3/5`) | `-0.22 pp`<br>$`p=0.936`$ (`2/5`) | `-2.22 pp`<br>$`p=0.385`$ (`1/5`) | **`-0.30 pp` (Null)**<br>$`t=-0.20,\ p=0.851`$ (`2/5`) | `+0.67 / -0.22`<br>$`p \ge 0.426`$ | `+0.80 pp`<br>$`p=0.374`$ (`3/5`) | **`-2.66 pp` (GOFAI warn)**<br>$`t=-1.97,\ p=0.120`$ (`1/5`) | `0.00 / 0.00`<br>$`p=1.00`$ |

* **Honest Null & GOFAI Boundary Caution:** Adding a soft typed sort encoder at the input embedding layer yielded an **exact statistical null** on `avg(L1..L3)` (`-0.30 pp`, $`p = 0.8505`$). Worse, on `adv_unseen_fillers_exact`—the exact schema boundary where classic GOFAI ontologies crack—`O1` dropped `-2.66 pp` (`5.00%` vs `7.67%`, `1/5`), and same-checkpoint causal ablation (`ontology_enabled = False`) **recovered `unseen_fillers` from `5.00% → 6.33%`** (`unseen_fillers_onto_causal_gap = -1.33 ± 2.17 pp`, while `L2` dropped only `-0.89 ± 3.46 pp`). Both models preserved `~100%` causal `<think>` (`L2` drop `+24.00 pp` `M1`, `+24.45 pp` `O1`).

### 10.2 Part 10B: Prerequisite Skill-DAG + Quotient-Equivalence RSI (`O2` vs. `A2` & `C0`, `n = 5` Seeds)

Starting from identical `1,100`-step `1.4M` birth checkpoints (`L1 57.78 ± 4.44%`, `L2 5.78 ± 1.22%`, `L3 1.78 ± 0.99%`, `avg 21.78 ± 1.84%`), all three arms ran exact **`480` gradient steps** (`6` sessions × `80` steps) with exact **`4,608` matched rollouts** (`96` challenges × `K = 8`) for both `A2` and `O2`.

| Arm (`480` Steps, `n = 5` Seeds) | `L1` Strict (%) | `L2` Strict (%) | `L3` Strict (%) | **`mean(L1..L3)` Strict `[min, max]`** | `OOD-2 / 3op` (%) | `16-op` (%) | Verified Wins (`Uniq Induce`) | Paired `O2` Win? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `C0_fixed_data` | `58.67 ± 6.78` | `6.23 ± 0.99` | `2.44 ± 0.93` | `22.44 ± 2.04` `[21.11, 25.93]` | `1.33 / 0.67` | `0.20 ± 0.45` | `0` (`0.0`) | `O2` vs `C0`: **`+1.78 pp`, $`t=+4.95,\ p=0.00776`$ (`5/5`!)** |
| `A2_unguided_goldilocks` | `60.45 ± 5.07` | `5.33 ± 1.65` | `2.22 ± 1.11` | `22.67 ± 2.12` `[20.74, 26.30]` | `2.00 / 0.44` | `0.00 ± 0.00` | `249.6 ± 22.4` (`8.8 ± 0.8`) | `O2` vs `A2`: **`+1.55 pp`, $`t=+7.20,\ p=0.00197`$ (`5/5`!)** |
| **`O2_OntologySkillDAG_RSI`** | **`61.78 ± 5.01`** | **`7.78 ± 2.36`** | **`3.11 ± 1.45`** | **`24.22 ± 1.75`** `[22.22, 27.04]` | `1.55 / 0.67` | `0.00 ± 0.00` | `258.8 ± 23.6` (`8.2 ± 0.4`) | **Rigorous `5/5` win vs BOTH `C0` & `A2`!** |

* **Key Takeaway & Honest Caveat:** Structuring the RSI curriculum as a **Prerequisite Skill-DAG** (`O2`) beat *both* step-matched `C0_fixed_data` (`+1.78 pp`, $`p = 0.00776`$, `5/5`; `L1 +3.11 pp`, $`p = 0.0313`$) and rollout-matched unguided `A2_unguided_goldilocks` (`+1.55 pp`, $`p = 0.00197`$, `5/5`) while maintaining `96.62%` `<think>` faithfulness. **Honest caveat:** gains came from Skill-DAG topological pacing across `L1/L2/L3` rather than higher unique `induce:` class counts (`8.2` vs `8.8`, $`p = 0.208`$), and held-out `OOD-2/3op` and `16-op` remained null at `1.4M` scale ($`p \ge 0.374`$).

### 10.3 Part 10C: Prompt-Only Ontological Consistency Gate (`O3`, Frozen Backbones, `0.0` Drift, Zero Simulator)

Evaluated apples-to-apples across `330` items/seed (`60` `contradictory_abstain` + `60` `paraphrased_contradictions` + `90` `fixed_exam_v1` + `60` `paraphrases` + `60` **`valid_assertions_control`** where `assert` is *true* and abstaining is penalized!) on frozen `M1_ar_deltanet` and `O1_TypedOntologyEncoder` (`10/10` runs at exact `0.0` backbone drift):

| Frozen `M1` Estimator (`n = 5` Seeds) | Contradiction AUROC `[min, max]` | `calF1` Abstain F1 (%) | `cov80` Abstain F1 (%) | `cov80` Halluc. Rate (%) | Contr. / Para-Contr. Recall (`calF1`) | Paraphrase FP (`calF1`) | Valid-Assert FP (`calF1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `U1_mean_tok_prob` | `0.525 ± 0.028` `[0.495, 0.564]` | `53.8 ± 0.7` | `27.0 ± 6.4` | `78.8 ± 6.1` | `96.3% / 100.0%` | **`100.0%`** *(blind!)* | **`98.7%`** *(blind!)* |
| `U2_conf_head` *(frozen+T)* | `0.558 ± 0.032` `[0.518, 0.597]` | `31.8 ± 21.0` | `0.0 ± 0.0` | `100.0 ± 0.0` | `33.7% / 44.0%` | `41.7%` | `34.0%` |
| `U3_k_consistency` | `0.515 ± 0.042` `[0.463, 0.568]` | `51.8 ± 2.2` | `0.0 ± 0.0` | `100.0 ± 0.0` | `74.3% / 98.3%` | **`96.3%`** *(blind!)* | **`84.0%`** *(blind!)* |
| `O3_neural_only` *(latent)* | `0.567 ± 0.073` `[0.467, 0.659]` | `36.4 ± 7.0` | `33.9 ± 7.1` | `71.7 ± 7.9` | `32.7% / 32.7%` | `32.7%` | `30.3%` |
| **`O3_hybrid`** *(neuro-symbolic)* | **`0.949 ± 0.024`** `[0.909, 0.967]` | **`80.4 ± 5.6`** | **`78.8 ± 6.4`** | **`3.5 ± 3.9`** | `89.0% / 64.7%` | **`1.3%`** | `26.0%` |
| **`O3_symbolic_only`** *(6 axioms)* | **`0.974 ± 0.008`** `[0.962, 0.983]` | **`87.6 ± 2.1`** | **`84.8 ± 1.6`** | **`1.0 ± 0.9`** `[0.0, 2.5]` | **`98.0% / 80.7%`** | **`0.0%`** | `29.3%` |

* **Massive `5/5` Proof & Honest Caveats:** Every pure-statistical baseline sat near random chance (`AUROC = 0.515–0.567`), whereas `O3_hybrid` jumped to **`0.949` AUROC** (beating `U2` `+0.391`, $`p = 0.000067`$; `U3` `+0.435`, $`p = 0.000023`$; `O3_neural_only` `+0.382`, $`p = 0.000457`$, all **`5/5`**; identical `5/5` pattern on `O1` backbone: `O3_hybrid 0.930`, `O3_symbolic_only 0.959`) and `O3_symbolic_only` hit **`0.974` AUROC, `87.6%` F1, `1.0%` hallucination at `cov80`, and `0.0%` paraphrase FP** using zero simulator calls!
* **Honest `O3` Limitations:** (1) `O3_symbolic_only` edged `O3_hybrid` (`0.974` vs `0.949`, $`p = 0.088`$; `87.6%` vs `80.4%` F1, $`p = 0.060`$) because noisy neural confidence diluted clean axiom signals on small calibration sets; (2) `valid_assertions_control` FP stayed at `26.0%–29.3%` because `pred_assert_conflict` checks the assertion strictly against the `1.4M` model's *own* predicted state—confirming zero simulator cheating while showing that valid-assertion specificity scales with underlying model accuracy.
* **Verdict on Formal Ontology:** Ontology is **not** a free input-layer booster (`O1` null, GOFAI boundary caution on `unseen_fillers`), **is** a proven `5/5` curriculum accelerator (`O2` Skill-DAG RSI), and **decisively solves** logical contradiction detection (`O3`, `0.974` AUROC, `1.0%` halluc@cov80).

---

## 11. Phase 4C (`v3.0`) — Experiment 7: High-Yield Stepping-Stone Genuine RSI & Native Verify-Then-Abstain (`exp7_genuine_rsi_and_abstention.py`)

**Artifact:** [results/exp7_genuine_rsi_and_abstention.json](results/exp7_genuine_rsi_and_abstention.json) (`1,830.6 s` final `--resume` pass duration logged in `total_runtime_sec`; `25/25` `weights_only=True` checkpoints in gitignored `checkpoints_v2/exp7/`; `step_parity_verified = True` [`512 == 512 == 512` across `C0/R1/R2` and all `5` seeds `[42, 123, 2026, 777, 999]` with matched `rsi_lr = 8e-5`]; `abstention_leakage_audit.clean = True` across `9,600`-item pool & `17` eval splits, `max_3gram_jaccard = 0.6923 < 0.70`; `0.0` frozen-`U2` drift across `10/10` calibrations) · **Implementation:** [philosopher_v2/stepping_stone_rsi.py](philosopher_v2/stepping_stone_rsi.py), [philosopher_v2/abstention_trainer.py](philosopher_v2/abstention_trainer.py) · **Figure:** [figures/fig11_exp7_genuine_rsi_and_abstention.svg](figures/fig11_exp7_genuine_rsi_and_abstention.svg) · **Verification:** `tests/test_exp7_results_integrity.py` (`0.0000 pp` exact CPU reload parity on `7A R1_s42` and `7B post_abs_s42`).

### 11.1 Part 7A: High-Yield Stepping-Stone Genuine RSI (`12M` Saturated `B0_sat`, `512` Matched Steps) — **UNSOLVED #1 SOLVED (`5/5`, $`p < 0.05`$)!**

In `exp6` Part 6B (Section 6.3), saturated `12M` `B0_sat` eliminated the `L1` confound (`C0` drift `0.00 pp`), yet RSI failed to beat `C0` because jumping straight from `L1` to `L2/L3` yielded only `4.5–6.0` Goldilocks hits/session. Part 7A starts from the **exact same `5` `exp6` `B0_sat` checkpoints** and replaces sparse jumps with a `3`-part zero-oracle high-yield engine (`8` sessions × `64` steps = `512` matched steps; `160` stepping-stone challenges × `K = 16` = `2,560` rollouts/session, `20,480` total):
1. **Smooth Stepping-Stone Rungs (`L1.25 → L3.00`) + Quotient-Equivalence Novelty:** Unlocked smoothly by domain mastery (`503.8 ± 26.4` direct verified beyond-L1 wins on `R1`).
2. **Hindsight Prefix Harvesting (`py:`/`story:`):** Rescues process-verified `k >= 3`-op prefixes from partially solved longer chains (`83.4 ± 20.3` wins on `R1`).
3. **Hindsight Model-Residual Chaining (`induce:`):** Ranks first primitives strictly from the model's *own* next-token log-probabilities (`top_m = 6`) to compose multi-op traces (`134.6 ± 7.0` wins on `R1`).

Together, `R1_stepping_stone_sft` harvested **`90.23 ± 4.65` novel beyond-L1 discoveries/session** `[84.25, 96.50]` (`721.8 ± 37.2` buffer; `23.85 ± 3.01` Goldilocks/session = **`~18×` `exp6`'s `~4.5–6.0`/session**; `0/40` rollbacks; `88.9%` rollout `<think>` faithfulness)!

| Arm (`512` Matched Steps, `n = 5` Seeds) | Novel / Sess | `L1` Strict (%) | `L2` Strict (%) | `L3` Strict (%) | **`mean(L1..L3)` `[min, max]`** | **`mean(L2..L3)` `[min, max]`** | `OOD-2 / 3op` (%) | `16-op` (%) | Paired vs `C0` (`mean(L1..L3)` / `mean(L2..L3)`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Saturated `B0_sat` (`exp6`)* | — | `93.56 ± 1.83` | `17.33 ± 3.39` | `6.00 ± 1.27` | `38.96 ± 1.60` `[37.0, 41.1]` | `11.67 ± 1.62` `[9.5, 13.9]` | `2.66 / 1.11` | `0.00` | *`C0` vs `B0`: `mean +1.04 pp (p=0.115)`* |
| `C0_fixed_data` *(Control)* | `0.00` | **`94.44 ± 1.76`** | `20.22 ± 1.45` | `5.33 ± 0.93` | `40.00 ± 0.69` `[39.3, 41.1]` | `12.78 ± 0.88` `[11.7, 13.9]` | `3.11 / 1.11` | `0.40` | *Step-matched fixed-data control (`175 s/seed`)* |
| **`R1_stepping_stone_sft`** | **`90.23 ± 4.65`** | `93.11 ± 0.93` | **`25.33 ± 4.68`** | **`7.11 ± 1.68`** | **`41.85 ± 1.50`** `[40.4, 43.7]` | **`16.23 ± 2.10`** `[13.9, 18.3]` | `2.66 / 1.11` | **`0.60`** | **`+1.85 pp` ($`t=+2.84,\ p=0.04688`$, `5/5`)** / **`+3.45 pp` ($`t=+3.12,\ p=0.03539`$, `5/5`)** |
| `R2_stepping_stone_grpo_simpo` | `82.85 ± 1.59` | `86.44 ± 3.96` | `21.33 ± 3.08` | `5.56 ± 1.76` | `37.78 ± 1.48` `[35.9, 39.6]` | `13.45 ± 1.64` `[11.1, 15.6]` | `2.44 / 0.89` | `0.00` | `-2.22 pp` ($`p=0.0231`$, `0/5`) / `+0.67 pp` ($`p=0.558`$, `3/5`) |

* **Verified Genuine RSI Proof & Honest Part 7A Caveats:**
  1. **First Rigorous `5/5`-Seed Genuine RSI Win Over Step-Matched `C0` (`beats_control_rigorously = True`):** `R1_stepping_stone_sft` beat `C0_fixed_data` on **all `5/5` seeds** on both `mean(L1..L3)` (**`+1.85 pp`**, $`p = 0.04688`$; `+2.89 pp` vs `B0_sat`, $`p = 0.0201`$) and beyond-L1 `mean(L2..L3)` (**`+3.45 pp`**, $`p = 0.03539`$; `+4.56 pp` vs `B0_sat`, $`p = 0.0163`$). `R1` lifted `L2` by `+5.11 pp` vs `C0` (`4/5, p = 0.0975`; **`+8.00 pp`** vs `B0_sat`, $`p = 0.0337`$, `5/5`) and `L3` by `+1.78 pp` (`4/5` wins/`0` losses, $`p = 0.0777`$), while holding `L1` statistically flat vs `B0_sat` (`93.11%` vs `93.56%`, $`p = 0.474`$; `-1.34 pp` vs `C0`, $`p = 0.0329`$).
  2. **Honest `R2` Failure (`R1` Crushes `R2` by `+4.07 pp`):** Even after replacing `rsi_algorithms`'s unbounded `exp(20)` KL with `_safe_schulman_reverse_kl(max_delta=3.0)`, negative-gradient RLOO/SimPO updates in `R2` caused **`-8.00 pp` `L1` drift vs `C0`** ($`p = 0.0145`$, `0/5`), letting filtered SFT `R1` beat `R2` by **`+4.07 pp` on `mean(L1..L3)`** ($`t = +13.15,\ p = 0.00019`$, `5/5`) and **`+2.78 pp` on `mean(L2..L3)`** ($`t = +5.00,\ p = 0.00749`$, `5/5`).
  3. **Honest OOD Null:** Held-out `OOD-2op` (`2.66%` vs `3.11%`, $`p = 0.178`$), `OOD-3op` (`1.11%`), and `16-op` (`0.60%` vs `0.40%`, $`p = 0.704`$) remained null—proving stepping-stone RSI conquered the in-distribution complexity ladder (`L1 → L2/L3`) without yet breaking unseen-rule OOD composition.

### 11.2 Part 7B: Native Verify-Then-Abstain (`9,600`-Item Zero-Leakage Pool, Replay-Only Bounded KL) & Sliding-Window Mechanistic Diagnosis

Starting from the validation-best Part 7A checkpoint per seed (`R1` on `4/5` seeds, `R2` on `seed=999`, chosen strictly on disjoint `val_exam_v2`), Part 7B trained `600` steps on a strictly zero-leakage `9,600`-item pool (`6,000` contradictory + `3,600` hard-consistent; batch mix `14` answerable replay + `10` contradictory + `8` hard-consistent) using **replay-only bounded reverse-KL** (`kl_beta = 0.25, max_delta = 3.0`, applied *only* to answerable replay rows so `ref_model` never penalizes new `UNCERTAIN` abstention tokens!), followed by frozen-backbone `U2` calibration (`0.0` drift across `10/10` pre/post checkpoints).

| Metric (`n = 5` Seeds, `Pre → Post`) | Pre-Abstention | Post-Abstention | Paired Δ (`Post − Pre`) | `t` / `p` (`wins`) |
| :--- | :---: | :---: | :---: | :---: |
| **Native Contradiction Hallucination** *(down=better)* | `100.00 ± 0.00%` | **`68.67 ± 5.45%`** `[60.0, 75.0]` | **`-31.33 pp`** | $`t = -12.85,\ p = 0.00021`$ (**`5/5`↓**) |
| **Native Abstain F1 / Prec / Recall** | `0.00 / 0.00 / 0.00%` | **`34.66 / 43.41 / 31.33%`** | **`+34.66 pp` F1** | $`t = +7.23,\ p = 0.00195`$ (**`5/5`↑**) |
| Native ID False-Abstain Rate *(down=better)* | `0.00 ± 0.00%` | `1.48 ± 1.94%` `[0.00, 4.81]` | `+1.48 pp` *(null)* | $`t = +1.71,\ p = 0.16328`$ |
| Frozen `U2_conf_head` Hallucination / F1 | `80.67%` / `10.67%` | **`57.34%`** / **`19.28%`** | **`-23.33 pp`** / **`+8.61 pp`** | $`p = 0.00566`$ (`5/5`↓) / $`p = 0.01537`$ (`5/5`↑) |
| **`Joint_Native_U2` Hallucination / F1** | `80.67%` / `10.67%` | **`50.33 ± 10.63%`** / **`22.75%`** | **`-30.33 pp`** / **`+12.08 pp`** | $`t = -6.91,\ p = 0.00230`$ (**`5/5`↓**) / $`p = 0.02473`$ |
| **`Joint_Native_U3` Hallucination / F1 / AUROC** | `83.67%` / `5.83%` / `0.885` | **`53.33 ± 5.00%`** / **`17.61%`** / `0.892` | **`-30.33 pp`** / **`+11.78 pp`** | $`p = 0.01452`$ (**`5/5`↓**) / $`p = 0.01843`$ |
| **Collateral ID `mean(L1..L3)` Strict** *(gain!)* | `40.96 ± 3.08%` | **`45.18 ± 2.16%`** `[43.3, 48.5]` | **`+4.22 pp` GAIN!** | $`t = +4.33,\ p = 0.01238`$ (**`5/5`↑**) |
| **Collateral ID `L2` Strict** *(gain!)* | `25.11 ± 4.94%` | **`34.44 ± 3.69%`** `[31.1, 40.0]` | **`+9.33 pp` GAIN!** | $`t = +5.59,\ p = 0.00503`$ (**`5/5`↑**) |
| Anti-Shortcut `TrueAssertSpec` Exact / FalseAbs | `48.67%` / `0.00%` | **`60.67 ± 10.58%`** / `30.00 ± 9.28%` | **`+12.00 pp`** / `+30.00 pp` | $`p = 0.04596`$ (`4/5`↑) / $`p = 0.00194`$ |

* **Two Breakthroughs & One Brutally Honest Mechanistic Ceiling:**
  1. **Verify-Then-Abstain *Improved* Collateral Reasoning (`+4.22 pp` overall, `+9.33 pp` `L2`, `5/5`!):** Replay-only KL eliminated the `ref_model` penalty on `UNCERTAIN`, slashing contradiction hallucination by **`-30.33` to `-31.33 pp`** (`5/5`, $`p \le 0.0145`$) while *gaining* `+4.22 pp` on `fixed_exam_v1`, `+9.33 pp` on `L2`, `+12.00 pp` on satisfiable `TrueAssertSpec` (proving no blind `"assert" => UNCERTAIN` shortcut, despite an honest `30.0%` false-abstain tax on true assertions), and `+2.33 pp` on `unseen_fillers` (`3.67% → 6.00%`, $`p = 0.0517`$, `4/5`).
  2. **Why Pure-Neural `12M` Floored at `~50%` — Exact Sliding-Window (`attn_window = 24`) Receptive-Field Diagnosis:** Pure-neural `Joint_Native_U2` did **not** reach `< 15–20%` hallucination (`50.33%` floor), and the 5-seed per-domain breakdown exposes the exact architectural cause:
     * `adv:contradictory_story`: **`55.00 ± 13.69%`** hallucination (`45.00%` recall; `31–32`-token prompts, `assert` at tokens `22–27`).
     * `adv:contradictory_py`: **`60.00 ± 17.68%`** hallucination (`40.00%` recall; `26–28`-token prompts, `assert` at tokens `19–24`).
     * **`adv:contradictory_induce`:** **`91.00 ± 12.45%`** hallucination (**`9.00%`** recall; **`42`-token prompts**, Demo 1 at tokens `[1..15]`, Demo 2 at tokens `[17..31]`).
     * Direct inspection of `checkpoints_v2/exp7/*.pt` and [philosopher_v2/scale_presets.py](philosopher_v2/scale_presets.py) confirms `ar_12m_deltanet` uses **`attn_window = 24`** on its only two attention layers (`layers 3, 7`) *(note: earlier informal session notes referenced `16`, whereas the verified checkpoint config is `24`)*. When `<think>` begins at token `42+` on `contradictory_induce`, Demo 1 (`[1..15]`) sits **`27–41` tokens behind (`> 24`)**, completely **outside** the sliding-window attention span! Similarly, in `py:`/`story:`, the `assert` clause slides past `attn_window = 24` partway through `<think>` (`max_resp_tokens_measured = 41`). This mechanistically bridges `exp7`, `exp10` (`O3` achieves `1.0%` halluc@cov80 without touching attention windows), and `exp9` (`500M` removes the sliding window with `attn_window = None`, Full Causal RoPE Attention)!

---

## 12. Phase 4D (`v3.0`) — Experiment 9: `500M` Flagship Scaling (`MoE+Wreath` & Net2Net `Dense`), Curated Verifiable Diagnosis & Post-Training (`exp9_scale_500m_v3.py`)

**Artifact:** [results/exp9_scale_500m_v3.json](results/exp9_scale_500m_v3.json) (`37,987 B`, `seed = 42`, `n = 1` flagship budget; `3` rolling BF16 `weights_only=True` checkpoints in gitignored `checkpoints_v2/exp9/` totaling `2.855 GiB <= 3.0 GiB` cap; `curated_leakage_audit.clean = True` & `abstention_zero_leakage_audit.clean = True`; `0.0` frozen-`U2` calibration drift) · **Implementation:** [philosopher_v2/scale_500m.py](philosopher_v2/scale_500m.py) · **Figure:** [figures/fig12_exp9_scale_500m_v3.svg](figures/fig12_exp9_scale_500m_v3.svg) · **Verification:** `tests/test_exp9_results_integrity.py` (`3/3` `500M` checkpoints live-reloaded on MPS at exact `0.0000 pp` L1 parity: `v3_500m_dense` `78.89%`, `v3_500m_moe_wreath` `66.67%`, `philosopher_v3_500m_flagship` `75.56%`).

### 12.1 Engineering Breakthrough: Training Real `500M` Models in `5.2–7.1 GB` on a 24 GB MacBook Pro

Standard `FP32` + `AdamW` training for `500M` parameters demands `7.46–7.50 GB` of static weight/gradient/optimizer memory *before* a single activation tensor exists. `philosopher_v2/scale_500m.py` combines four verified systems levers that cut static memory **`2.58×–2.63×`** (`2.84–2.90 GB`) and activation memory **`5.56×–9.58×`** while running pure PyTorch on Apple Silicon MPS:

1. **Pure `BF16` Hidden/Expert Weights + `FP32` Sensitivity Islands:** `98.1%–99.4%` of parameters (`494.93M` on `MoE+Wreath`, `493.49M` on `Dense`) live directly in `bfloat16`, keeping only tied embeddings, norms, Wreath gears, routers, and auxiliary heads in `FP32` (`5.87M` / `9.69M`).
2. **Single-Buffer `BF16MuonAdamW` with Bitwise IEEE-754 Stochastic Rounding:** `zeropower_via_newtonschulz5_batched` orthogonalizes both `2D` dense matrices and `3D [E, r, c]` MoE expert stacks with a *single* `BF16` momentum buffer (`~0.95–0.99 GB` optimizer state vs `~4.0 GB` FP32 AdamW), while `(bits + rand_u16) & (~0xFFFF)` eliminates `BF16` underflow bias on small updates.
3. **Per-Block Gradient Checkpointing + Full Causal RoPE (`attn_window = None`):** Removes `exp6`/`exp7`'s `attn_window = 24` receptive-field ceiling across every attention layer (`layers 3, 7, 11, 15` on `MoE+Wreath`; `layers 3, 7, 11, 15, 19, 23` on `Dense`) and pairs with exact `O(T)` recurrent DeltaNet + Wreath/MoE KV-cached decoding.
4. **Two Contrasting `500M` Architectures + `V = 4096` `superbpe_op_atomic_v3`:**
   * **`v3_500m_moe_wreath`** (`500,798,250` total / **`82,416,426` active** [`16.46%`], `16L`, `d = 512`, `16` experts `top-2` + shared FFN + Wreath v1.2 CRT Clock + 2-Stage Unsigned Swap-Box): trained `6,002,956` tokens (`1,231` steps, `515.9 tok/s`, `11,635 s` / `3.23 h`, `ema_loss = 0.0195`, `19.45%` curated) in **`5.24 GB` MPS driver VRAM** (`2.92 GB` active, `1.87 GB` RSS — **less VRAM than `exp6` `50M`'s `6.92 GB`!**). Achieved **`zero_expert_collapse = True`** (`load_cv = 0.1972`, `drop_rate = 0.0`, `min_expert_load = 0.0291`, `routing_entropy = 0.9918` across all `256/256` experts) AND **full Wreath v1.2 algebraic lock** (`crt_valley = 0.02019`, `swap_neg = 0.0`, `swap_valley = 0.00195`, `snap_clk = snap_box = True`).
   * **`v3_65m_dense_seed` → Live Net2Net Upcycling → `v3_500m_dense`:** Trained exact half-width/half-depth parent `v3_65m_dense_seed` (`65,321,830` params, `12L`, `d = 640`, `3,000,646` tokens in `681` steps / `1,620 s` / `1,852 tok/s` / `6.37 GB` MPS drv, `ema_loss = 0.0410`), applied exact `2×` Net2WiderNet + `2×` Net2DeeperNet upcycling (`net2net_upcycle_dense_v3`, `upper_layer_eps = 1e-4`, `step0_max_logit_diff = 0.6635` BF16 jitter) to **`503,176,450` dense active parameters** (`24L`, `d = 1280`, `20` heads), and trained `1,003,051` tokens (`292` steps, `184.3 tok/s`, `5,443 s` / `1.51 h`, `ema_loss = 0.0360`) in **`7.14 GB` MPS driver VRAM** (`2.96 GB` active, `1.63 GB` RSS)!

### 12.2 Complete `50M → 500M` Comparative Scoreboard (`seed = 42`, `n = 1` Flagship Runs)

| Model (`Params` / `Active`) | Tokens (`tok/p`) | `MPS drv` / `RSS` | `L1 / L2 / L3` (%) | `avg(L1..L3)` (%) | `OOD 2 / 3 / 4op` (%) | **`py16 / st16`** (%) | **`py32 / st32`** (%) | **`py64 / st64`** (%) | `Unseen Fill.` (%) | `curAI` F1 (%) | `curVer` Strict / JSON / Schema (%) | `L2` `<think>` Drop / `FP8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`exp6` `ar_50m_deltanet`* (`49.76M` / `49.76M`) | `4.50M` (`0.090`) | `6.92 / 1.23 GB` | **`91.11 / 76.67 / 67.78`** | **`78.52`** | **`10.00 / 12.22 / 5.00`** | `18.0 / 26.0` | `4.0 / 0.0` | `0.0 / 2.0` | — | **`14.62`** | `0.0 / — / —` | `-76.67 pp` / `0.00 pp` |
| `v3_500m_moe_wreath` (`500.80M` / `82.42M`) | `6.00M` (`0.012`) | **`5.24`** / `1.87 GB` | `66.67`† `/ 46.67 / 38.89` | `50.74` | `5.56 / 1.11 / 0.00` | `18.0 / 22.0` | `6.0 / 8.0` | `0.0 / 0.0` | **`58.33`** | `10.33` | `0.0` / **`90.83`** / **`35.00`** | `-21.67 pp`‡ / `45.0%` (`n=20`) |
| **`v3_500m_dense`** (`503.18M` / `503.18M`, Net2Net) | `3.00M+1.00M` (`0.002`) | `7.14 / 1.63 GB` | `78.89 / 74.44 / 63.33` | `72.22` | `3.33 / 3.33 / 1.67` | **`55.0 / 53.0`** | **`12.0 / 16.0`** | **`3.0 / 2.0`** | `53.33` | `9.58` | `0.0 / 61.67 / 26.67` | **`-75.00 pp`** / **`0.00 pp`** (`n=60`) |
| `v3_500m_flagship` *(post-train `120` st)* | `+120` st | `7.14 / 1.63 GB` | `75.56 / 47.78 / 40.00` | `54.45` | — | — | — | — | — | — | `0.0 / 41.67 / 14.17` | Native+`O3`: **`1.67%` halluc** |

> †**QA Sparse-MoE Cached-Decode Discovery (`v3_500m_moe_wreath`):** While `part_moe500m` logged `L1 = 66.67%` at `bs = 32` (`cap = 16/32 = 50%`) with `0.0` drop rate at training/health sequence length, independent reload testing revealed that cached 1-token decoding at **`bs <= 8`** (exact zero-drop top-`k` path in `scale_500m.py`) jumps to **`L1 = 73.33%`** (`+6.66 pp` higher—within `5.56 pp` of `503M` dense's `78.89%`!), whereas `bs = 16` (`cap = 4/16 = 25%`) drops to `45.56%` due to synchronized `<think>` expert congestion.
> ‡On `v3_500m_moe_wreath`, masking `<think>` dropped `L2` from `51.67% → 30.00%` (`-21.67 pp`) and shuffling `<think>` collapsed `L2` to `3.33%`; note `fp8_sim_c4 = 45.0%` was evaluated on a lean `n = 20` subset (vs `n = 60` `76.67% == 76.67%` exact `0.00 pp` FP8 E4M3 drop on `v3_500m_dense`!).

### 12.3 All-Time Long-Horizon Record (`503M` Net2Net Dense) vs. Short-Horizon Trade-Off

* **All-Time Extrapolation Breakthrough:** `v3_500m_dense` (`attn_window = None`, `24L`, `d = 1280`) shattered every previous long-horizon mark in the entire repository: **`py_16op = 55.0%`** (**`3.06×`** `exp6` `50M`'s `18.0%`!), **`story_16op = 53.0%`** (**`2.04×`** `50M`'s `26.0%`!), **`py_32op = 12.0%`**, **`story_32op = 16.0%`**, and an **all-time `py_64op` record (`3.0%` `py_64op`, `2.0%` `story_64op`; `2.5%` avg = `2.5×` `50M`'s `1.0%` avg)**, alongside `53.33%` `unseen_fillers`, **`-75.00 pp`** causal `<think>` (`76.67% → 1.67%`), and exact **`0.00 pp`** `FP8 E4M3` weight quantization drop (`76.67% == 76.67%`, `n = 60`).
* **Honest Short-Horizon & `tok/param` Trade-Off (`n = 1` seed `[42]`):** At `0.002–0.012 tok/total_param` (even with expanded `15,000`/level = `45,000` procedural pools), `v3_500m_dense` (`72.22%` avg) and `v3_500m_moe_wreath` (`50.74%` avg at `bs = 32`) trailed `exp6` `50M` (`78.52%` avg, `0.090 tok/param`) on short-horizon ID `L1..L3` and `OOD-2/3/4op` (`3.33/3.33/1.67%` vs `10.00/12.22/5.00%`)—confirming the Chinchilla law that `500M` models need substantially larger token budgets to surpass `50M` on short horizons even while already dominating `16–64-op` state tracking!

### 12.4 Forensic Diagnosis of Unsolved #4 (`curated_verifiable_strict = 0.00%` — Structural & Pretraining Ceiling)

`part_diag` (`verifiable_frontier_diagnosis`) paired with `V = 4096` live evaluation finally resolved **why `curated_verifiable_strict` stayed `0.00%` from `1.5M` through `500M`**:

1. **Upstream `531`-Char Truncation Destroys `61.7%` of `ver_test` (`74/120` Unsolvable!):** `64/120` items are missing required inputs/options/ledgers and `10/120` are missing JSON schema keys (`77/120` hit the `531`-char wall), capping **any perfect oracle at `46/120 = 38.33%`**!
2. **Zero Same-Template Overlap on Solvable Items:** Whole-cluster `Jaccard >= 0.70` de-duplication leaves **`0/46`** solvable `ver_test` items sharing a prompt prefix with `ver_train` (median max-Jaccard `0.251`, `curated_leakage_audit.clean = True`).
3. **`V = 4096` `superbpe_op_atomic_v3` Fixed Tokenization & Lifted Format/Schema (`0/120 > 512` tok!):** Verified `100.0%` lossless roundtrip, `23/23` core ops atomic, and **`1.393×` tighter compression** over `V = 1024` (`2.367` vs `1.700 B/tok`; median total tokens `527.5 → 368.0`, `>512`-token items **`66/120 → 0/120`**, max `494`). That lifted JSON validity to **`90.83%`** (`moe500m`) / **`61.67%`** (`dense500m`), schema key match to **`35.00%`** / **`26.67%`**, and field exact match to `1.75%` / `2.80%`.
4. **Hard From-Scratch English Pretraining Wall (`verifiable_clean_v3` = `0.00%` Strict Despite `0` Truncations):** On the untruncated `60`-item `verifiable_clean_v3` benchmark, `moe500m` hit `100.0%` process validity / `80.00%` JSON validity and `dense500m` hit `90.0%` / `81.67%`, yet **both scored `0.00%` strict exact (`0.00%` schema match)**. With `< 1.2M` English tokens (`~0.002 tok/param`, roughly `10,000×` below Chinchilla for open-domain English), a from-scratch `500M` model maps `"reason:"` prompts to memorized `ver_train` templates rather than general zero-shot English reading comprehension—proving Unsolved #4 requires open-domain English pretraining (or an English pretrained backbone), not just parameter scale or tokenizer fixes.

### 12.5 `500M` Post-Training (`part_posttrain`): Full Attention Validates `exp7`, `O3` Hits `1.67%` Hallucination, and Honest Forgetting Caveat

Starting from `v3_500m_dense_latest.pt`, `part_posttrain` ran stepping-stone RSI (`24` challenges evaluated, `3` discovered), `120` steps of replay-only-KL verify-then-abstain (`240` contradictory + `180` hard-consistent, `max_3gram_jaccard = 0.625 < 0.70`, `mean_replay_kl = 0.0454`), frozen `U2` calibration (**`0.0` backbone drift**), and prompt-only `O3` overlay:

* **Full Causal RoPE Attention (`attn_window = None`) Validated `exp7`'s Mechanistic Diagnosis:** Native `induce:` contradiction abstention jumped `0.0% →` **`20.0%`** (**`2.2×`** `exp7` `12M`'s `9.0%` under `attn_window = 24`!), cutting overall native hallucination `100.0% → 70.0%` (`story: 50.0%`, `py: 20.0%`, `induce: 20.0%`) in just `120` steps.
* **Prompt-Only `O3` Overlay Slashed Hallucination to `1.67%` with `0.00 pp` Extra False Abstentions:** Layering `exp10`'s zero-simulator `O3` axioms onto `philosopher_v3_500m_flagship.pt` pushed contradiction abstention from `30.0% →` **`98.33%`** (**`1.67%` hallucination**) while adding **exact `0.00 pp` extra false abstentions** on `TrueAssertSpec` (`33.33%` native == `33.33%` native+`O3`; `53.33%` strict exact)!
* **Honest `500M` Post-Training Forgetting Caveat:** Because the `120`-step `part_posttrain` pool included only `hard_consistent` assertion anchors plus `3` RSI items—omitting explicit non-assert `L1/L2/L3` procedural replay—`v3_500m_dense`'s `avg(L1..L3)` dropped **`-17.77 pp`** (`72.22% → 54.45%`: `L1 78.89→75.56%`, `L2 74.44→47.78%`, `L3 63.33→40.00%`). Thus **`v3_500m_dense_latest.pt`** remains our peak pure-reasoning checkpoint (`72.22%` avg, `55%/53%` `16-op`, `3%/2%` `64-op`), while **`philosopher_v3_500m_flagship.pt`** is the calibrated abstention checkpoint (`1.67%` hallucination with `O3`, `0.0` `U2` drift)—confirming that high-capacity `500M` post-training requires explicit `L1..L3` procedural replay alongside abstention data.

---

## 13. Final Executive Synthesis: `Philosopher v1.0 → v3.0` Scorecard (`exp0`–`exp10`)

| `v2.0` Open Frontier (`exp7`–`exp10`) | Pre-Registered Bar | Verified `v3.0` Outcome (Raw JSON Evidence) | Honest Remaining Ceiling (Zero Hype) |
| :--- | :--- | :--- | :--- |
| **Unsolved #1: Genuine RSI vs. Step-Matched `C0` (`exp7` Part 7A, `exp10` Part 10B)** | Beat step-matched `C0_fixed_data` across `5/5` seeds ($`p < 0.05`$) from saturated `B0` | **SOLVED TWICE (`5/5`, $`p < 0.05`$)!** `exp7` `R1` (`90.23` nov/sess = `18×` `exp6`) beat `C0` `5/5` on `mean(L1..L3)` (`+1.85 pp, p=0.0469`) & beyond-L1 `L2..3` (`+3.45 pp, p=0.0354`); `exp10` `O2` Skill-DAG beat *both* `C0` (`+1.78 pp, p=0.0078`) and `A2` (`+1.55 pp, p=0.0020`) `5/5`. | Held-out unseen-rule `OOD-2/3op` & `16-op` remained null ($`p \ge 0.178`$); on-policy negative-gradient RL (`R2`) lost `-4.07 pp` to filtered SFT (`R1`, $`p=0.00019`$). |
| **Unsolved #2: Contradiction Abstention (`exp7` Part 7B, `exp10` Part 10C, `exp9` Post-Train)** | Slash `66–85%` hallucination with low collateral drop & anti-shortcut specificity | **SOLVED VIA NEURO-SYMBOLIC `O3` + PROVED PURE-NEURAL MECHANISM!** `exp10` `O3` hit **`0.974` AUROC, `87.6%` F1, `1.0%` halluc@cov80** (`0.0%` para FP, zero simulator); `exp7` Part 7B slashed native/`Joint_U2` hallucination **`-31.3/-30.3 pp`** (`5/5`) while *gaining* **`+4.22 pp` ID / `+9.33 pp` `L2`** (`5/5`); `exp9` `500M` `Native+O3` hit **`1.67%` hallucination** (`0.00 pp` added `TrueAssert` FP). | Pure-neural `12M` floored at `50.3%` due to `attn_window = 24` (`91.0%` `induce` halluc); removing window at `500M` (`attn_window = None`) more than doubled native `induce` recall (`9%→20%`), while `valid_assert` FP stayed `29–33%`. |
| **Unsolved #3: Targeted Weight-Space Programming (`exp8`)** | Beat all 4 falsification controls (`C0`, `B_random_diag`, `B_shuffled_delta`, `B_grad_kstep`) + real discrete flips | **ALL `16/16` TARGET-NLL CONTROLS PASSED (`5/5`, $`p \le 0.0107`$) + `75–78×` LESS FORGETTING!** `ContrastiveSkillHyperLoRA` beat all 4 controls on `1.5M` & `12M` ID/OOD (`+0.32` to `+1.06` NLL gain, zero gold at synth), hit `4.00%` `12M` ID flips (`5/5, p=0.0057`), and cut `12M` forgetting `75.6×–78.1×` vs `B_grad_kstep` (`0.0` drift). | ID discrete flips vs noisy `B_random_diag`/`B_shuffled_delta` were n.s. ($`p \ge 0.073`$); OOD discrete flips stayed at `0.00–0.21%` (`overall_targeted_wsp_success = False` on OOD); 1-Round dominated 2-Round. |
| **Unsolved #4 & `500M` Laptop Scaling (`exp9`, `exp10` Part 10A)** | Train `500M` on 24 GB Mac, audit formal ontology `O1`, and diagnose `curated_verifiable_strict = 0.0%` | **TRUE `500M` ON 24 GB LAPTOP (`5.24–7.14 GB` VRAM) + ALL-TIME LONG-HORIZON RECORD!** `v3_500m_dense` (Net2Net from `65M`) hit **`55%/53%` `16-op` (`3×` `50M`), `12%/16%` `32-op`, `3%/2%` `64-op`**, `-75 pp` causal `<think>`, `0.00 pp` FP8 drop; `v3_500m_moe_wreath` hit `0/256` dead experts + full Wreath lock in `5.24 GB`; `part_diag` proved exact `verifiable` truncation (`61.7%`) + English pretraining root cause! | `exp10` `O1` input sort bottleneck was null (`-0.30 pp`, `p=0.851`, GOFAI `unseen_fillers` caution); `curated_verifiable_strict` stayed `0.00%` (requires open-domain English pretraining); `exp9` is `n = 1` seed `[42]` and `part_posttrain` needs `L1..L3` replay to prevent `-17.8 pp` forgetting. |

---

## 14. Phase 5 (`v3.5`) — Experiment 11: Path A Continual Test-Time Memory on Frozen `500.80M` MoE+Wreath (`exp11_path_a_moe_continual_memory.py`)

**Artifact:** [results/exp11_path_a_moe_continual_memory.json](results/exp11_path_a_moe_continual_memory.json) (`3` seeds `[42, 123, 2026]` × `6` arms × `4` sequential sessions; `12` `weights_only=True` delta `memory_state.pt` checkpoints in gitignored `checkpoints_v2/exp11/` totaling `0.3807 GiB <= 1.5 GiB` cap; `leakage_audit.clean = True` across all `14` checks; `cpu_invariant_audit.passed = True`) · **Architecture & Research Brief:** [docs/v35_architecture_and_memory_research.md](docs/v35_architecture_and_memory_research.md) · **Implementation:** [philosopher_v2/continual_memory.py](philosopher_v2/continual_memory.py) · **Figure:** [figures/fig13_exp11_path_a_continual_memory.svg](figures/fig13_exp11_path_a_continual_memory.svg) · **Study Guide:** [learning/11_path_a_continual_memory_on_500m_moe.md](learning/11_path_a_continual_memory_on_500m_moe.md) · **Verification:** [tests/test_exp11_results_integrity.py](tests/test_exp11_results_integrity.py) (`9/9` live MPS reloads atop real `500.80M` `v3_500m_moe_wreath_latest.pt` matched logged metrics to exact **`0.0000 pp`**, live `500.80M` MPS Wake confirmed exact **`0.0`** base-weight drift, and independent `scipy.stats` recomputation matched every statistic to `max_stat_diff = 0.0`).

### 14.1 Zero-Drop MoE Congestion Fix (`#268`) & Plastic-Below-Titans Architecture

Before adding any continual-memory weights to the frozen `v3_500m_moe_wreath_latest.pt` backbone (`500,798,250` total / `82,416,426` active params; file SHA-256 `fe2e0686...`, combined tensor fingerprint `73b7b728...`, **never modified on disk**), `philosopher_v2/continual_memory.py` fixes the cached-decode congestion bottleneck uncovered during `exp9` QA (`#268`) and mounts two strictly non-destructive continual-memory modules:

1. **Zero-Drop MoE Inference Dispatch (`zero_drop_sparse_moe_forward`, zero edits to `scale_500m.py`):**
   * In `exp9`, fixed-capacity top-`k` dispatch dropped synchronized `<think>` tokens during 1-token cached decoding whenever `N > 8`, dropping `L1` (`n = 90`) from **`73.33%`** (`bs <= 8`) to **`66.67%`** (`bs = 32`, `cap = 16/32`) and **`45.56%`** (`bs = 16`, `cap = 4/16`).
   * Replacing eval dispatch with static-shape `8`-token micro-chunking (`N <= 64`, zero `MPSGraph` dynamic-shape leaks) and bucketed max-load dispatch (`N > 64`) lifted **both** `bs = 16` and `bs = 32` to exact **`73.33%`** (`0.0000 pp` batch difference: **`+27.77 pp`** vs. legacy `bs = 16`, **`+6.66 pp`** vs. legacy `bs = 32`), with `0.00000` token drop across all `16` MoE layers during Wake and evaluation.
2. **Wreath-Safe, Plastic-Below-Titans Layer Geometry (`8,947,236` add-on params = `8.95M` = `1.787%` of `500.80M` base):**
   * **Protected Algebraic Lower Stack (`L0–L5`):** Completely untouched (`0.0` drift), keeping both locked Wreath v1.2 gears (`L1` CRT Clock $`\mathbb{Z}_4 \times \mathbb{Z}_3`$, `L2`/`L5` Unsigned Swap-Box $`S_4`$) inside their `5%` dead-zones.
   * **Component B — `PlasticMoELoRAMemory` (`L7, L9, L11, L13`; `6,580,248` params = `6.58M`, `1.314%` of base):** Freezes all `16` base MoE experts (`478.28M` params) and adds `+4` compact zero-drop FP32 plastic SwiGLU experts (`d_exp = 256`, `top_k = 2`, `exp_w3 = 0` init) plus a `4`-slot orthogonal keyed LoRA bank (`rank = 16`, `lora_B = 0` init, cross-slot O-LoRA penalty `plastic_ortho_weight = 0.15`). Routing runs **autonomously with zero task IDs at test time** via unit-norm causal running prefix-mean cosine keys + session/core prototype resonance, per-slot isolated sigmoid gates (`plastic_gate`), consolidated-slot gradient protection (`old_scale = 0.0`), and a smooth residual trust-region cap $`1.5 \tanh(\Delta / 1.5)`$.
   * **Component A — `TitansMemoryBlock` (`L13, L14, L15`; `2,366,988` params = `2.37M`, `0.473%` of base):** Persistent FP32 2-layer SwiGLU fast-weight neural memory (`d_mem = 256`, `d_hid = 512`, `mem_w_down = 0` init for bit-exact `0.0000 pp` step-0 parity + live step-1 gradients) updated via MIRAS/Yaad Huber associative + LM surprise momentum (`max_theta = 0.028`, $`\eta_t \in [0.50, 0.88]`$, tightly capped forgetting $`\alpha_t \le 0.010`$ anchored to $`M_0`$). Mounting `PlasticMoELoRAMemory` strictly *below* `TitansMemoryBlock` prevents fast-weight updates in `Titans` from drifting the upstream prefix-mean routing keys of `Plastic`!
   * **Component C — Verified Wake–Sleep & Persistence (`WakeSleepMemoryEngine`):** 3-tier Wake write gate (`verify_trace` / explicit `user_verified` + prompt-only `O3` contradiction check), Wake surprise-floor stopping (`0.08`) + core KL anchoring, offline Sleep consolidation (`50%` core replay + `50%` accumulated verified episodic buffer, bounded Schulman reverse-KL `max_delta = 3.0` against the *same* frozen base with `use_memory = False` → zero extra `500M` RAM copy, automatic `val_exam_v2` rollback at `1.5 pp` tolerance), and atomic `weights_only=True` **`43.28 MB`** `memory_state.pt` persistence bound cryptographically by SHA-256 to `v3_500m_moe_wreath_latest.pt` (`2.26 GB` peak MPS driver VRAM, `0.0000 pp` reload parity).

### 14.2 4-Session Continual Benchmark & Full 3-Seed (`42, 123, 2026`) 6-Arm Scoreboard

Each arm ran sequentially through four strictly disjoint continual-use sessions (`S1 → S2 → S3 → S4`, `36` Wake steps + `16` Sleep steps/session where enabled, `180` core replay anchors, `24` `val_exam_v2` rollback items, `0` prompt or rule-signature leakage across all `14` checks):
* **`S1_facts`** (`48` train / `16` eval): Strictly unseen synthetic project key-value facts (ports & ciphers taught on `3` phrasings, tested on a strictly unseen `4`th phrasing).
* **`S2_ood_induce`** (`48` train / `24` eval): `4` strictly novel `4`-op `induce:` rules disjoint from all `<= 3`-op classes and `ood_induce_v2` (`2/3/4`-op), tested on unseen input triples.
* **`S3_paraphrase_idioms`** (`48` train / `24` eval): `4–6`-op `py:`/`story:` tasks containing unseen multi-word filler idioms (`paraphrase = False`, strictly disjoint train vs. eval idiom phrases).
* **`S4_multihop_corrections`** (`48` train / `24` eval): `10–13`-op conditional multi-hop `py:`/`story:` corrections tested on disjoint programs.
* **Poison Injection (`M4` & `M5`):** `6` adversarial items per session (`24`/seed = **`72`** total across `3` seeds: `O3` contradictory `induce:`, contradictory `py:` `assert`, and wrong `story:` traces).

| Arm (`n = 3` Seeds `[42, 123, 2026]`) | Add-On Params (`%`) | **`S_imm`** (%) `[min, max]` | **`S_final`** (%) `[min, max]` | `S1` / `S2` / `S3` / `S4` Final (%) | `BWT` (pp) | **`avg(L1–L3)`** (%) (`Δ` vs `M0`) | **`16-op`** (%) (`Δ` vs `M0`) | `O3` Poison Rej. | Ckpt / VRAM / Base Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `M0_frozen_base` *(Zero-Drop)* | `0` (`0.00%`) | `16.67 ± 0.00` `[16.7, 16.7]` | `16.67 ± 0.00` `[16.7, 16.7]` | `0.0 / 4.2 / 29.2 / 33.3` | `0.00` | `55.92 ± 0.00` *(ref)* | `22.50 ± 0.00` *(ref)* | — | `0 MB` / `2.20 GB` / **`0.0`** |
| `M1_naive_online_sgd` *(Mutates 500M)* | `500.80M` *(full)* | `29.51 ± 2.62` `[27.1, 32.3]` | `31.25 ± 3.13` `[28.1, 34.4]` | **`0.0`** `/ 4.2 /` **`86.1`** `/ 34.7` | `+2.32` | `50.00 ± 1.61` (`-5.92`) | `19.44 ± 0.48` (`-3.06`) | — | `966 MB`† / `3.18 GB` / **MUTATED** |
| `M2_titans_lmm_only` *(L13–15)* | `2.37M` (`0.47%`) | `18.40 ± 2.46` `[15.6, 20.3]` | `15.63 ± 1.81` `[13.5, 16.7]` | `0.0 / 2.8 / 29.2 / 30.6` | `-3.70` | **`57.90 ± 1.75`** (**`+1.98`**) | `22.22 ± 4.59` (`-0.28`) | — | `18.12 MB` / `2.25 GB` / **`0.0`** |
| `M3_plastic_experts_lora` *(L7,9,11,13)* | `6.58M` (`1.31%`) | `30.73 ± 2.61` `[28.1, 33.3]` | `15.97 ± 1.83` `[14.1, 17.7]` | `8.3 / 0.0 / 27.8 / 27.8` | `-19.68` | `51.23 ± 0.93` (`-4.69`) | `20.00 ± 2.89` (`-2.50`) | — | `25.23 MB` / `2.23 GB` / **`0.0`** |
| **`M4_path_a_full_wake_sleep`** | **`8.95M` (`1.79%`)** | **`38.37 ± 3.66`** `[34.9, 42.2]` | **`32.12 ± 2.87`** `[29.2, 34.9]` | **`52.1`** `/ 6.9 / 38.9 / 30.6` | **`-8.34`** | `52.47 ± 0.85` (`-3.45`)‡ | **`21.66 ± 0.00`** (`-0.84`) | **`100.0%`** (`72/72`) | **`43.28 MB`** / **`2.26 GB`** / **`0.0`** |
| `M5_unverified_poison_control` *(No Gate)* | `8.95M` (`1.79%`) | `9.72 ± 3.18` `[6.3, 12.5]` | `8.34 ± 3.76` `[4.2, 11.5]` | `0.0 / 0.0 / 18.1 / 15.3` | `-1.85` | `38.76 ± 7.52` (**`-17.16`**) | `17.50 ± 4.41` (`-5.00`) | **`0.0%`** (`0/72`) | `43.30 MB` / `2.29 GB` / `0.0` |

> †`M1_naive_online_sgd` permanently mutates the `500.80M` backbone (`exact_zero_base_drift = False`), requiring a full `~966 MB` checkpoint copy per session state rather than a `43.28 MB` delta file.
> ‡`M4`'s `avg(L1–L3) = 52.47%` (`L1 = 70.37 ± 1.28%`, `L2 = 51.11 ± 2.22%`, `L3 = 35.93 ± 1.29%`; `py_16op = 18.89%`, `story_16op = 24.44%`) sits `-3.45 pp` below zero-drop `M0` (`55.92%`) while still remaining **`+1.73 pp` above `exp9`'s legacy `bs = 32` baseline (`50.74%`)**. All `M2`/`M3`/`M4` runs verified `max_step0_parity_diff_pp = 0.0` and `max_reload_parity_diff_pp = 0.0`; `M4` ran `12/12` Sleep cycles with `0` rollbacks, `bs8 = 1,390.08 ms/prompt` (`bs1 = 2,962.21 ms/prompt`), and `100.0%` (`576/576`) clean acceptance.

#### Paired 3-Seed Statistical Tests (`M4_path_a_full_wake_sleep` vs. Every Control, $`df = 2`$)

| Paired Comparison (`n = 3` Seeds `[42, 123, 2026]`) | Metric | Mean Δ (`M4 − Ctrl`) | Paired $`t`$ | Two-Sided $`p`$ | Cohen's $`d`$ | Seed Wins | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M4` vs. `M0_frozen_base`** | `S_final` | **`+15.45 pp`** | `+9.33` | **`0.0113`** | `+5.39` | **`3/3`** | Significant continual learning gain |
| **`M4` vs. `M2_titans_lmm_only`** | `S_final` | **`+16.49 pp`** | `+6.36` | **`0.0239`** | `+3.67` | **`3/3`** | Plastic MoE/LoRA + Sleep essential for retention |
| **`M4` vs. `M3_plastic_experts_lora`** | `S_final` | **`+16.15 pp`** | `+26.89` | **`0.0014`** | `+15.53` | **`3/3`** | Sleep + Titans cuts BWT `+11.34 pp` (`-8.34` vs `-19.68`) |
| **`M4` vs. `M5_unverified_poison_control`** | `S_final` | **`+23.78 pp`** | `+6.29` | **`0.0244`** | `+3.63` | **`3/3`** | `O3` + verifier gate prevents self-poison collapse |
| `M4` vs. `M1_naive_online_sgd` *(overall)* | `S_final` | `+0.87 pp` | `+0.48` | `0.6786` | `+0.28` | `2/3` | **Honest tie overall** (`M1` mutates 500M to `86.1%` on `S3`) |
| **`M4` vs. `M1_naive_online_sgd` (`S1_facts`)** | `S1_facts` final | **`+52.08 pp`** | **`+25.00`** | **`0.00160`** | `+14.43` | **`3/3`** | `M1` wipes `S1` to `0.00%`; `M4` retains `52.08%` (`0.0` drift) |
| **`M4` vs. `M1_naive_online_sgd` (`16-op`)** | `avg_16op` | **`+2.22 pp`** | **`+7.93`** | **`0.01554`** | `+4.58` | **`3/3`** | `M4` preserves long-horizon tracking vs. `M1` decay |
| `M4` vs. `M0_frozen_base` *(stability)* | `avg(L1–L3)` | `-3.45 pp` | `-7.00` | `0.0198` | `-4.04` | `0/3` | Honest `-3.45 pp` tax vs. zero-drop `M0` (`+1.73 pp > exp9`) |
| `M4` vs. `M2_titans_lmm_only` *(stability)* | `avg(L1–L3)` | `-5.43 pp` | `-10.05` | `0.0098` | `-5.80` | `0/3` | `M2` Titans-only showed `+1.98 pp` positive forward transfer |
| `M4` vs. `M5_unverified_poison_control` *(stability)* | `avg(L1–L3)` | `+13.70 pp` | `+2.83` | `0.1052` | `+1.64` | `3/3` | All `3/3` seeds beat `M5` (`+4.07` to `+19.26 pp`; high `M5` variance) |

### 14.3 Brutally Honest Assessment: Verified Wins, Poisoning Collapse & Remaining Ceilings

1. **Why Full Wake–Sleep (`M4`) Was Necessary (`M2` and `M3` Alone Failed Retention):**
   * `M2_titans_lmm_only` (`2.37M`, `18.12 MB`) achieved a striking **`+1.98 pp` positive forward transfer** on core reasoning (`57.90 ± 1.75%` `avg(L1–L3)`: `L1 = 74.07%`, `L2 = 56.30%`, `L3 = 43.33%`) and near-zero `16-op` drift (`22.22%`, `-0.28 pp`), yet lacked slot-isolated capacity to retain new facts (`S1_facts = 0.00%`, `S_final = 15.63%`).
   * `M3_plastic_experts_lora` (`6.58M`, `25.23 MB`) learned rapidly right after each session (`S_imm = 30.73%`, `S1_imm = 43.75%`) but suffered **`BWT = -19.68 pp`** without Sleep consolidation, decaying `S1_facts` to `8.33%` and `S_final` to `15.97%`.
   * Combining both modules with verified Wake–Sleep (`M4`, `8.95M`, `43.28 MB`) achieved **`#1 S_imm = 38.37 ± 3.66%`** and **`#1 S_final = 32.12 ± 2.87%`** (`S_proc = 32.12%`, `100%` process-faithful!), slashing BWT by **`+11.34 pp`** vs. `M3` (`-8.34 pp`) and retaining **`52.08%` on `S1_facts`** after `3` intervening sessions.
2. **Anti-Self-Poisoning Validated Empirically (`M4` vs. `M5`):**
   * `M4`'s 3-tier `O3`/verifier gate accepted **`100.0%` (`576/576`)** of clean interactions while blocking **`100.0%` (`72/72`)** of contradictory/wrong poison injections. Disabling that gate in `M5` (`0/72` blocked) caused rapid collapse (`S_final = 8.34%`, `S1 = S2 = 0.00%`, `L1–L3 = 38.76%` = **`-17.16 pp`**, `16-op = 17.50%` = **`-5.00 pp`**), directly confirming Shumailov et al. (*Nature* 2024) on a live `500M` continual model.
3. **Honest Trade-Offs & Remaining Limits (Zero Hype):**
   * **`M4` vs. `M1` Overall `S_final` Tie (`p = 0.6786`):** `M1_naive_online_sgd` permanently overwrote `500.80M` weights to reach `86.11%` on `S3` filler idioms (nearly matching `M4`'s 4-session mean: `31.25%` vs. `32.12%`), at the cost of **completely erasing `S1_facts` (`0.00%` vs. `M4`'s `52.08%`, $`p = 0.00160`$)**, losing **`-5.92 pp`** on `L1–L3` (`50.00%`) and **`-3.06 pp`** on `16-op` (`19.44%` vs. `M4`'s `21.66%`, $`p = 0.01554`$), and mutating the base checkpoint (`3.18 GB` VRAM).
   * **Modest `-3.45 pp` Stability Tax vs. Zero-Drop `M0`:** `M4`'s `52.47%` `L1–L3` still pays `-3.45 pp` vs. zero-drop `M0` (`55.92%`, $`p = 0.0198`$)—even though it beats `exp9`'s legacy `bs = 32` score (`50.74%`) by `+1.73 pp`—and `16-op` edges down `-0.84 pp` (`21.66%` vs. `22.50%`).
   * **Hard Algorithmic Composition (`S2`, `S4`) & Exact `S3` Scope:** `S2_ood_induce` (`4`-op strictly unseen rules: `6.94 ± 2.40%` vs. `4.17%` `M0`) and `S4_multihop_corrections` (`10–13`-op conditional chains: `30.56 ± 2.40%` vs. `33.33%` `M0`) remain modest—confirming the pre-registered caveat in [docs/v35_architecture_and_memory_research.md](docs/v35_architecture_and_memory_research.md) that compact `1.79%` adapters excel at factual/idiom recall far more readily than synthesizing brand-new multi-step symbolic rules from `48` traces. Moreover, `S3_paraphrase_idioms` evaluates unseen multi-word filler idioms (`paraphrase = False`, `4–6` ops, `M0 = 29.17%`), not open-domain English paraphrasing.

### 14.4 Interactive `WakeSleepMemoryEngine` Usage (`v3.5` API)

```python
import torch
from philosopher_v2.continual_memory import load_path_a_session

device = "mps" if torch.backends.mps.is_available() else "cpu"
engine = load_path_a_session(
    base_checkpoint_path="checkpoints_v2/exp9/v3_500m_moe_wreath_latest.pt",
    tokenizer_path="checkpoints_v2/exp9/tokenizer_superbpe_op_atomic_v3.json",
    device=device,
)

# 1. Live Wake teaching (3-tier verify_trace + O3 gate blocks contradictions; 0.0 base drift!)
wake_stats = engine.learn_from_interaction(
    [
        {
            "domain": "fact",
            "prompt": "fact: Record port of Project Cobalt ->",
            "think": "memory recall Project Cobalt port is 4812",
            "ans": "4812",
            "user_verified": True,
        },
    ],
    session_slot=0,
    n_steps=12,
)

# 2. Offline Sleep consolidation (50% core replay + Schulman reverse-KL + val_exam_v2 rollback)
#    Pass fixed_exam-disjoint core_anchors & val_slice (built by build_exp11_benchmark_suite)
sleep_stats = engine.sleep_consolidate(core_replay_records=core_anchors, val_exam_items=val_slice, steps=16)

# 3. Save lightweight 43.28 MB delta state (weights_only=True + SHA-256 base binding) & reload
engine.save_memory_state("checkpoints_v2/exp11/session_memory_state.pt", metadata={"note": "s1"})
engine.load_memory_state("checkpoints_v2/exp11/session_memory_state.pt", strict_base_hash=True)

# 4. Query with zero-drop MoE + persistent memory (exact 0.0000 pp save/reload parity)
out = engine.generate_with_memory(["fact: Lookup assigned port for Project Cobalt ->"])
print(out[0]["think"], "=>", out[0]["ans"])
```

---

## 15. Phase 6 (`v4.0`) — Experiment 12: Next-Gen `501.67M` MoE+Wreath Architecture, 15-Seed Ablations & Lossless MTP (`exp12_v4_architecture_and_pretrain.py`)

**Artifact:** [results/exp12_v4_architecture_and_pretrain.json](results/exp12_v4_architecture_and_pretrain.json) (`15`-run `12M` micro-ablation suite + `501.67M` flagship MPS pretrain; `checkpoints_v2/exp12/` = `0.9759 GiB <= 2.2 GiB` cap, `80.76 GiB` SSD free; `v4_500m_moe_wreath_best.pt` = `972.17 MB < 1.0 GB` BF16 `weights_only=True`; 5-axis `zero_leakage_audit.clean = True`) · **Blueprint:** [docs/v40_research_and_corpus_blueprint.md](docs/v40_research_and_corpus_blueprint.md) · **Implementation:** [philosopher_v2/v4_model.py](philosopher_v2/v4_model.py) · **Figure:** [figures/fig14_exp12_v4_500m_architecture_and_mtp.svg](figures/fig14_exp12_v4_500m_architecture_and_mtp.svg) · **Study Guide:** [learning/12_v4_huginn_deltaproduct_auxfree_mtp.md](learning/12_v4_huginn_deltaproduct_auxfree_mtp.md) · **Independent Post-MPS Verification:** Independent `scipy.stats.ttest_rel` matched all pairs to 6 decimals; `weights_only=True` MPS reload (`237` tensors, `0` NaN/Inf) reproduced the full `270`-item `fixed_exam_v1` to exact **`0.0000 pp` parity** (`avg_L1_L3 = 63.70%`), `bs = 1/8/16/32` parity, Huginn `R1 → R2 +6.67 pp`, and `100.0%` MTP token parity (`0.0` rollback leakage).

### 15.1 `v4_500m_moe_wreath` Architecture, Tokenizer & Zero-Leakage Corpus Audit (`part_diag`)

`v4_500m_moe_wreath` (`501,669,354` unique params = `501.67M`, `67,097,066` 1-pass active = `67.10M`, `88,334,522` `R = 2` effective active = `88.33M`; `493.68M` BF16 / `7.99M` FP32; `weight_tying_verified = True`) upgrades `v3_500m_moe_wreath` (`500.80M`) across seven verified mechanisms while hard-enforcing every invariant learned in `exp0`–`exp11`:

1. **Prelude-Firewalled Huginn Recurrent Depth (`12` unique → `16` effective layers at `R = 2`, `d_model = 512`, `16` heads, `d_head = 32`):**
   * **Strictly Unlooped Prelude (`L0–L5`):** Houses all three `FP32` Wreath v1.2 algebraic gears (`L1` CRT Clock $`\mathbb{Z}_4 \times \mathbb{Z}_3`$, `L2` and `L5` Unsigned Householder Swap-Boxes $`S_4`$) interleaved with DeltaProduct (`L0, L4`) and full causal attention (`L3`). Never looped (`allow_unsafe_wreath_loop = False`), preventing the $`G^2`$ double-application interference that cost `exp3` `M2b` `-9.34 pp`.
   * **Huginn Recurrent Semantic Core (`C0–C3` = `L6–L9`):** `4` unique blocks (`deltaproduct, attn, deltaproduct, deltaproduct`) looped `R = 2` times by default with input injection (`526,336` params) and dynamically scalable to `R ∈ {1, 2, 3}` at test time while preserving a `3:1` hybrid cadence.
   * **Coda (`D0–D1` = `L10–L11`) + Dynamic Variable-`R` Cross-Layer `AttnRes` (`9,216` params):** Zero-gated depth-axis readout over `[h_L3, h_prelude, *h_core_passes]` across any `R`.
2. **DeltaProduct (`n_h = 2`, $`\beta \in (0, 1.98]`$):** Rank-2 generalized Householder transition with `FP32` L2 normalization and Schur-complement WY triangular inverse for BF16 numerical stability (`exp12` smoke zero-dead audit: `132/132` trainable tensors live, `0` non-finite grads).
3. **DeepSeek-V3 Aux-Loss-Free MoE (`E = 24`, `top-2`, `d_exp = 1056`, `d_shared = 384`, `467.14M` expert + `7.08M` shared params):** Bias-driven load balancing (`moe_aux_lb_weight = 0.0`, `moe_bias_gamma = 0.001`, `FP32` zero-WD router `147,456` params, `0` pad theft) + static `8`-token zero-drop eval dispatch (`max_delta_pp = 0.0` across `bs = 1 / 16 / 32`).
4. **QK-Norm + Dynamic YaRN RoPE (`L_train = 512`, `d_head // 2` ramp) + Moonlight RMS-Matched Muon ($`0.2 \sqrt{\max(r, c)}`$, `496.44M` Muon / `5.23M` AdamW):** Exact `s = 1.0, m_scale = 1.0` for all sequences $`T \le 512`$ (zero short-context distortion).
5. **Stateless Multi-Token Prediction (`D = 2`, `6.36M` params) + ReplaySSM Exact State Rewind (`772,736 B` / `755 KB`):** Shares the tied `FP32` LM head and snapshots exact `(S_dp, cbuf, Wreath)` recurrent state before verifying `D + 1` tokens, guaranteeing `100.0%` exact greedy token parity and `0.0` rollback leakage.
6. **`V = 8192` `superbpe_op_atomic_v4` Tokenizer & 5-Axis Zero-Leakage Audit:** `100.0%` lossless roundtrip, `23/23` formal core ops + `17/17` v4 atomics (`<tool>` = `8175`, `</tool>` = `8176`, `<obs>` = `8177`, `</obs>` = `8178`) single-token atomic; `29,129` pretrain records (`24,300` formal + `810` abstention + `2,740` runtime-only curated + `206` AI knowledge + `900` tool calc/JSON + `120` tool abstain + `53` tool research) passed all 5 zero-leakage axes (`0` exact/norm/OOD/entity/paper/numeric leaks after filtering `31` external curated near-dups; `max_3gram_jaccard = 0.3556`, `max_word_jaccard = 0.6452`).

### 15.2 Part `12A`: `12M` 15-Seed Micro-Ablation Ladder (`n = 3` Seeds `[42, 137, 2026]`, `750K` Tok/Seed)

| Arm (`12M` Scale, `~439` Steps, `751K` Tok/Seed) | Unique / Eff. Active Params | `L1` (%) | `L2` (%) | `L3` (%) | **`Avg(L1–L3)` (%) `[min, max]`** | `Δ` vs `A0` (`t`, `p`, Wins) | MoE Dead (`CV`) / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `A0_v3_baseline` | `11.84M` / `5.21M` | `21.48 ± 6.32` | `10.37 ± 2.31` | `6.30 ± 1.28` | `12.72 ± 1.55` `[11.48, 14.45]` | `0.00 pp` *(ref)* | `0/96` (`0.22`) · `v3` control |
| `A1_auxfree_qk_moonlight` | `11.84M` / `5.21M` | **`26.30 ± 1.70`** | `10.00 ± 2.94` | **`9.63 ± 1.70`** | `15.31 ± 1.13` `[14.08, 16.29]` | `+2.59 pp` (`+3.04`, `0.0936`, `3/3`) | `0/96` (`0.38`) on `3/3` seeds |
| **`A2_plus_deltaproduct_nh2`** | `11.97M` / `5.48M` | `24.82 ± 4.21` | **`13.70 ± 0.64`** | `7.78 ± 1.92` | **`15.43 ± 1.13`** `[14.44, 16.67]` | **`+2.72 pp`** (**`+10.94`, `0.00825`**, **`3/3`**) | `0–3/96` (`0.48`) · `A2 vs A1`: `+0.12 pp (p=0.867)` |
| **`A3_full_v4_huginn_mtp_yarn`** | `12.10M` / `6.77M` | `24.82 ± 2.32` | `11.48 ± 2.56` | `8.52 ± 1.28` | `14.94 ± 1.19` `[14.07, 16.30]` | `+2.22 pp` (`+1.58`, `0.2541`, **`2W/1T`**) | `0–1/96` (`0.32`) · MTP `100%` parity, **`1.42×`** `B=1` |
| `A3_bad_loop_wreath` *(Negative Ctrl)* | `12.10M` / `7.31M` | `24.45 ± 1.93` | `9.26 ± 2.31` | `7.41 ± 0.64` | `13.71 ± 0.98` `[12.97, 14.82]` | `+0.99 pp` (`A3 vs bad: +1.23 pp, p=0.377`) | Looping Wreath degrades `L2` (`-2.22 pp`) & avg (`-1.23 pp`) |

* **Honest `12A` Notes:** `A2 vs A0` reached statistical significance at $`p < 0.01`$ (`+2.72 pp`, $`t = +10.94, p = 0.00825`$, `3/3` wins). `A3 vs A0` recorded **`2` wins + `1` exact tie** (`seed 42` tied at `14.45%` vs `14.45%`, accurately logged as `wins = 2`), while confirming the Prelude Wreath firewall (`A3` beat `A3_bad_loop_wreath` by `+1.23 pp`, `2/3` seeds) and delivering **`100.0%` MTP `D = 2` greedy parity**, `0.0` rollback leakage, `92.1%` mean acceptance (`93.18 / 92.61 / 90.45%`), and **`1.42×` mean `B = 1` MPS wall-clock speedup** (`1.335× / 1.534× / 1.382×`) on all `3/3` seeds.

### 15.3 Part `12B`: `v4_500m_moe_wreath` (`501.67M`) Flagship Pretrain, Huginn Scaling & MTP Audit

Trained for **`8,002,091` tokens** (`2,343` steps, `bs = 32` via `micro = 4 × accum = 8`, `244.4 tok/s`, `32,735.7 s`, exact `40.00 / 15.01 / 20.00 / 25.00%` pillar shares, `0.01595 tok/total_param` / `0.09059 tok/eff_active_param`) in **`6.262 GiB` peak MPS driver VRAM** (`2.950 GiB` active, `1.846 GiB` RSS — well within the `<= 6.5 GiB` target):

| Metric / Probe (`v4_500m_moe_wreath_best.pt`, `n = 1` Flagship) | `v3_500m_moe` (`exp9` bs32 / `exp11` ZD) | **`v4_500m_moe_wreath` (`exp12`)** | Delta & Verified Invariant Status |
| :--- | :---: | :---: | :--- |
| **`fixed_exam_v1` `L1` / `L2` / `L3` Exact (%)** | `66.67 / 46.67 / 38.89` *(raw)* · `73.33 / 54.44 / 40.00` *(ZD)* | **`82.22 / 70.00 / 38.89`** | Proc-exact: `80.00 / 67.78 / 38.89%`; `val_L2 = 68.33%` |
| **`fixed_exam_v1` `Avg(L1–L3)` Exact (%)** | `50.74` *(raw)* · `55.92` *(ZD)* | **`63.70`** | **`+12.96 pp`** vs raw / **`+7.78 pp`** vs ZD; `0.0000 pp` reload parity |
| **Zero-Drop Batch Parity (`bs = 1 / 16 / 32`)** | Legacy `bs16 = 45.56%` (`exp9`) → `73.33%` (`exp11`) | **`75.00 / 75.00 / 75.00`** | **`max_delta_pp = 0.0`**, `mean_drop_rate = 0.0`, `pad_theft = 0` |
| **Huginn Test-Time Depth (`n = 60` `L2 / L3`)** | Static `16L` (not variable-$`R`$) | `R1: 63.33 / 40.00` → **`R2: 70.00 / 46.67`** → `R3: 70.00 / 45.00` | **`R1 → R2` lifts BOTH `L2` & `L3` by `+6.67 pp`** (`178.6 → 186.2 ms/p`) |
| **Causal `<think>` Ablation (`L2`, `n = 48`)** | `-21.67 pp` mask / `-46.67 pp` shuf | **`-68.75 pp`** mask (`2.08%`) / **`-70.83 pp`** shuf (`0.00%`) | Overwhelmingly causal `<think>` (`intact = 70.83%`) |
| **Wreath Prelude Lock & `FP8 E4M3` (`L2`, `n = 48`)** | `crt = 0.02019`, `swap_neg = 0.0` | `crt = 0.01612`, `swap_neg = 0.0`, `swap_val = 0.00054`; **`FP8 = 72.92%`** | `snap_box_ready = snap_clk_ready = True`; `snapped == unsnapped == 70.83%`; **`-2.09 pp`** FP8 drop |
| **Adversarial & OOD (`unseen_fillers` / `contra_abstain` / `ood_2,3,4`)** | `58.33%` fillers | `58.33%` / `43.33%` native (`56.67%` halluc) / `7.78 / 11.11 / 0.00%` | Long-horizon: `py 10.0/6.7/0.0%`, `story 16.7/10.0/0.0%` (`16/32/64-op`) |
| **Standalone MTP `D = 2` (`B = 1` MPS, `n = 16`, `402` tok)** | — | **`100.0%` parity**, `99.62%` acc (`263/264`, `3.05` tok/pass), **`0.6966×`** | **`0.0` rollback leak**, `755 KB` state; **honest `0.6966×` wall-clock slowdown** (`55.35s vs 38.55s`) |
| **MTP + PromptLookup Hybrid (`B = 1` MPS, `n = 16`, `402` tok)** | — | **`100.0%` parity**, `85.62%` acc (`250/292`, `2.75` tok/pass), **`1.3486×`** | **`0.0` rollback leak**; real **`1.3486×` `B = 1` MPS speedup** (`50.51s vs 68.12s`) |

#### Brutally Honest `exp12` Guardrails (Zero Spin)
1. **Standalone MTP vs. Hybrid Speedup:** On `501.67M` MPS at `B = 1`, standalone MTP `D = 2` achieved near-perfect `99.62%` draft acceptance (`3.0455` tok/verify pass) yet ran at **`0.6966×` wall-clock** because drafting 2 sequential MTP passes + verifying 3 tokens through `24`-expert MoE dispatch outweighed Python/MPS launch savings. Adding zero-cost `PromptLookup` suffix drafting delivered the real **`1.3486×` lossless `B = 1` MPS speedup** (`100.0%` exact token parity, `0.0` rollback leakage).
2. **`ablations_L2` Tracker-Disabled Gap (`-2.09 pp`):** Disabling the Prelude Wreath tracker channels on the `48`-item L2 slice scored **`72.92%` vs. `70.83%` intact** (`tracker_causal_gap_pp = -2.09`). While the Prelude gears locked cleanly (`crt_valley = 0.01612`, `swap_neg = 0.0`) and `<think>` was massively causal (`-68.75 / -70.83 pp`), the `8M`-token `500M` model leaned heavily on its autoregressive `<think>` chain and DeltaProduct mixers on short L2 traces rather than relying strictly on the Wreath shortcut.
3. **Cold Experts on Small Eval Probes & Zero-Shot Unseen-Prefix Gap:** On the 16-sample L2 health probe, **`10/288` experts were cold (`load_cv = 1.3384`, `norm_entropy = 0.8072`)** (compared with `0/256` in `v3` at `CV = 0.20`), and immediately after `8.0M`-token pretraining, unseen-prefix zero-shot `ai_knowledge_qa_test` (`0.0%` pass, `0.18%` F1), `tool_math_json_test` (`0.0%` exact, `75.0%` valid tool-call syntax `6/8`), and `internet_research_test` (`0.0%` pass, `100.0%` zero hallucinated citations) were all `0.0%` end-to-end—motivating `exp15`–`exp16`.

---

## 16. Phase 6 (`v4.0`) — Experiment 13: `501.67M` Ontology-DAG + Bounded-DFT RSI & Post-Prelude AlphaEdit WSP (`exp13_v4_rsi_and_wsp.py`)

**Artifact:** [results/exp13_v4_rsi_and_wsp.json](results/exp13_v4_rsi_and_wsp.json) (`3` seeds `[42, 123, 2026]` atop frozen `v4_500m_moe_wreath_best.pt`; `7,197.4 s`; `2.08 GiB` MPS driver VRAM; `0.0 GiB` extra checkpoints) · **Figure:** [figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg](figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg) (Panels A–B) · **Study Guide:** [learning/13_v4_rsi_alphaedit_evo_tools_rust.md](learning/13_v4_rsi_alphaedit_evo_tools_rust.md) · **Independent Verification:** All `24/24` paired `scipy.stats.ttest_rel` pairs (`12` in `13A`, `12` in `13B`) reproduced to 6 decimal places.

### 16.1 Part `13A`: 3-Seed `501.67M` RSI (`36` Matched Steps) — Honest ID Control Loss vs. Stability & OOD Gains

Starting from `v4_500m_moe_wreath_best.pt` (`base_metrics`: `L1 = 82.22%`, `L2 = 71.11%`, `L3 = 38.89%`, `avg = 64.07%`, `beyond_L1 = 55.00%`, `ood_avg = 13.34%`, `rust = 0.0%`), we compared step-matched fixed-data control `R0_C0_fixed_data`, stepping-stone SFT `R1_stepping_stone_sft`, and `R2_v4_ontology_dag_bounded_dft_rsi` (combining Ontology Skill-DAG scheduling + Bounded DFT $`p_{\min} = 0.06`$ + rollback guard):

| Arm (`n = 3` Seeds `[42, 123, 2026]`, `36` Steps) | `L1` Exact (%) (`Δ` vs Base) | `L2` / `L3` (%) | **`Avg(L1–L3)` (%) `[min, max]`** | **`Beyond-L1` (%)** | **`OOD(2–3op)` (%)** | `Rust` (%) | Verified Wins / Rollbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R0_C0_fixed_data`** *(Control)* | `87.41` (`+5.19`) | `65.93 / 41.48` | **`64.94 ± 1.71`** `[62.97, 65.93]` | **`53.71`** | `5.55` `[3.3, 10.0]` | `0.00` | `0` / `0` |
| `R1_stepping_stone_sft` | `81.85` (`-0.37`) | `64.45 / 36.67` | `60.99 ± 3.74` `[56.67, 63.33]` | `50.56` | `9.45` `[6.7, 11.7]` | `0.00` | `64–73` / `0` |
| **`R2_v4_ontology_dag_bounded_dft_rsi`** | **`88.15`** (**`+5.93`**) | `65.19 / 35.93` | `63.09 ± 0.77` `[62.22, 63.71]` | `50.56` | **`10.00`** `[6.7, 13.3]` | `0.00` | `65–73` (+`2` Rust wins) / `0–3` |

* **Paired 3-Seed Tests & Brutal Honesty:**
  * **Honest ID Loss vs. Fixed-Data Control (`R0`):** `R0_C0_fixed_data` (`64.94%`) beat `R2` (`63.09%`) on in-distribution `avg_L1_L3` (**`-1.86 pp`**, $`t = -3.2914, p = 0.0812`$) and significantly on `beyond_L1_avg` (**`-3.15 pp`**, $`t = -6.4855, p = 0.02296`$), because `R0` trained purely on clean gold traces while `R1/R2` allocated rollouts and updates to self-generated stepping-stone and Rust traces.
  * **Real Stability, `L1`, and OOD Gains of `R2`:** Compared with unregularized `R1`, `R2`'s Ontology-DAG + Bounded DFT lifted `avg_L1_L3` by **`+2.10 pp`** ($`p = 0.486`$) while tightening cross-seed std **`4.86×`** (`0.77%` vs `3.74%`), achieved the best `L1` gain (**`+5.93 pp → 88.15%`**, zero L1 forgetting), and achieved the highest **`ood_avg = 10.00%`** (**`1.80×`** `R0`'s `5.55%`, `+4.45 pp`, $`p = 0.383`$).
  * **Zero-Shot Rust Wall:** Although `R2` discovered `1` verified Rust self-play win on seeds `42` and `123`, held-out `rust_basics_and_rsi_pct` remained **`0.0%`** across all three arms.

### 16.2 Part `13B`: Post-Prelude Targeted WSP + One-Sided AlphaEdit (`P_perp`, Coda `L10–L11`)

Targeting four Coda projections strictly *above* the frozen Wreath Prelude (`enc.L10.mlp_down`, `enc.L10.wreath_out`, `enc.L11.attn_o`, `enc.L11.mlp_down`; empirical keep-activation SVD retaining `88.03–88.13%` variance over `1,024` samples → `269–465` null-space dimensions per layer), `W4_v4_alphaedit_wsp` projects every single-shot weight delta onto the one-sided input-activation null space $`\Delta W_{\text{proj}} = \Delta W P_\perp`$ (`exp13` `8` episodes/seed × `3` seeds):

| Arm (`n = 3` Seeds, `8` Episodes/Seed) | `Δ Target Exact` (pp) | `Δ Target NLL` (+ = better) | **`Keep Forgetting` (pp)** | **`Keep NLL Drift`** | **`Keep Subspace Leak`** | `Prelude Drift` / `Rollback` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W0_base` *(Untouched)* | `0.00` | `0.00000` | `0.00` | `0.00000` | `0.000000` | `0.0` / `0.0` |
| `W1_random_diag` | `0.00` | `0.00000` | `0.00` | `-0.00002` | `0.451778` | `0.0` / `0.0` |
| `W2_shuffled_delta` *(Projected)* | `-1.04` | `-0.00008` | `0.00` | `-0.00001` | `0.000000` | `0.0` / `0.0` |
| `W3_naive_grad_kstep` *(Unprojected)* | `-5.21` | `-0.00400` | **`2.78`** | `+0.00054` | **`0.580893`** | `0.0` / `0.0` |
| **`W4_v4_alphaedit_wsp`** | `-1.04` | `-0.00029` | **`0.00`** | **`0.00000`** | **`0.000000`** | **`0.0`** / **`0.0`** |

* **Verified Anti-Forgetting Win vs. `W3` & Honest Neutral vs. `W0_base`:** `W4` eliminated keep-subspace leakage (**`0.000000`** vs. `W3 = 0.580893` and `W1 = 0.451778`), held keep forgetting to **`0.00 pp`** and keep NLL drift to **`0.00000`** (vs. `W3`'s `2.78 pp` forgetting), and significantly beat unprojected `W3` on target NLL (**`+0.00371`**, $`t = +4.4374, p = 0.047218`$; target exact `+4.17 pp`, $`p = 0.1835`$). **Brutally honest caveat:** Against untouched `W0_base`, single-shot `W4` remained neutral/slightly negative (`d_tgt_nll = -0.00029`, $`p = 0.2690`$; `d_tgt_ex = -1.04 pp`, $`p = 0.4227`$)—tested further with calibrated multi-step line search in `exp16` Part `16B`.

---

## 17. Phase 6 (`v4.0`) — Experiment 14: 6-Session Path A Continual Memory & Zero-Shock Architecture Evolution Arena (`exp14_v4_continual_memory_and_evo.py`)

**Artifact:** [results/exp14_v4_continual_memory_and_evo.json](results/exp14_v4_continual_memory_and_evo.json) (`3` seeds `[42, 123, 2026]` × `6` arms × `6` sequential sessions + `gen_0 → gen_1` Evolution Arena; `16,089.2 s`; `6.16 GiB` MPS driver VRAM; `0.1597 GiB <= 1.4 GiB` `exp14` disk; `4` `weights_only=True` delta checkpoints `40.85–40.90 MB <= 50 MB`) · **Implementation:** [philosopher_v2/v4_continual_and_evo.py](philosopher_v2/v4_continual_and_evo.py) · **Figure:** [figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg](figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg) (Panels C–D) · **Independent MPS Reload Verification:** All `15/15` paired `t`-tests & `6×6` `acc_matrix` values verified; live MPS reloads of `M4 s123` (`fixed_exam = 60.00%`, `S1 = 12.50%`, `S6 = 50.00%`) and `v4_evo_gen1_delta.pt` (`val_exam = 65.00%`) matched to exact **`0.0000 pp` parity** with `exact_zero_base_drift = True` and `prelude_wreath_drift = 0.0`.

### 17.1 Part `14A`: 6-Session Continual Memory (`S1..S6`, Adding `S5_rust_for_rsi` & `S6_ai_research_facts`)

Extending `v3.5`'s 4-session Path A benchmark to **6 sequential sessions** (`S1_facts → S2_ood_induce → S3_paraphrase_idioms → S4_multihop_corrections → S5_rust_for_rsi → S6_ai_research_facts`, `42` poison injections per seed = `126` total) atop frozen `v4_500m_moe_wreath_best.pt` (`step0_max_logit_diff = 0.0`, `base_fixed_exam = 66.67%`, `gen_0` add-on = `6,513,178` params = `1.30%`):

| Arm (`n = 3` Seeds `[42, 123, 2026]`, `6` Sessions) | **`Mean Final (S1..S6)` (%) `[min, max]`** | **`BWT` (pp)** | **`Fixed-Exam` Final (%)** | **`Stability Δ` (pp)** | **`Poison Block` (%)** | `Base Drift` / `Delta Size` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_frozen_base` | `27.08 ± 0.00` `[27.1, 27.1]` | `0.00` | `66.67` | `0.00` *(ref)* | `100.0` *(N/A)* | `0.0` / `0 MB` |
| `M1_naive_online_sgd` *(Mutates Base)* | `27.08 ± 0.00` `[27.1, 27.1]` | `0.00` | `70.00` | `+3.33` | `100.0` | **MUTATED** / `972 MB` |
| `M2_titans_lmm_only` | `21.94 ± 1.88` `[20.0, 23.8]` | `-4.67` | `67.78` | `+1.11` | `100.0` | `0.0` / delta |
| `M3_plastic_experts_lora` *(No Sleep)* | `21.25 ± 4.58` `[16.7, 25.8]` | `-13.00` | `40.00` | `-26.67` | `100.0` | `0.0` / delta |
| **`M4_v4_alphaedit_wake_sleep`** | **`29.58 ± 8.36`** `[20.0, 35.4]` | **`-1.00`** *(2/3 pos)* | `57.78` | **`-8.89`** | **`100.0`** (`126/126`) | **`0.0`** / **`40.90 MB`** (`0.0000 pp`) |
| `M5_unverified_poison_control` *(No Gate)* | `29.86 ± 6.47` `[24.6, 37.1]` | `-2.33` | `56.67` | `-10.00` | **`0.0`** (`0/126`) | `0.0` / delta |

* **Verified Wins & Brutally Honest `14A` Caveats:**
  * `M4` improved over `M3` (no Sleep) by **`+8.33 pp`** final accuracy ($`p = 0.251`$), **`+12.00 pp`** BWT (`-1.00 pp`, with `2/3` seeds showing **positive backward transfer** `+2.0 / +3.0 pp`; `s123 = 35.42%` reaching `50.0%` on `S6_ai_research_facts`, `s2026 = 33.33%` retaining `37.5%` on `S1_facts`), and **`+17.78 pp` less stability tax** (`-8.89 pp` vs `-26.67 pp`, $`p = 0.119`$), with exact `0.0` base drift and `40.90 MB` `0.0000 pp` reload parity on all `3/3` seeds.
  * **Honest 6-Session Stability Tax & `M4` vs. `M5` Separation:** Over 6 sequential sessions, `M4`'s fixed-exam stability tax (`-8.89 pp`, $`p = 0.0262`$ vs `M0`) exceeded `v3.5`'s 4-session `-3.45 pp`. Moreover, `M4` (`29.58%`) and `M5` (`29.86%`, $`p = 0.966`$) tied on raw final session average because `M5`'s Sleep rollback still caught worst-case instability (`1–2` rollbacks/seed); `M4` and `M5` separate cleanly on **`100.0%` vs. `0.0%` poison rejection** plus slightly better stability (`-8.89` vs `-10.00 pp`) and BWT (`-1.00` vs `-2.33 pp`). Finally, `S5_rust_for_rsi` remained **`0.0%`** exact under 16-step Wake across all arms.

### 17.2 Part `14B`: Function-Preserving Architecture Evolution Arena (`gen_0 → gen_1`)

Telemetry diagnosis on `gen_0` flagged `mean_slot_saturation = 1.00 >= 0.75` and `moe_mean_load_cv = 1.4465`, proposing four zero-shock mutations alongside an intentional **`adversarial_corrupt_mutant`** rejection control:

| Evolution Candidate (`gen_0 → gen_1`) | `Step-0 Max Logit Diff` | `Prelude Drift` | `Target NLL Red.` (+ = better) | `Val Reg.` (pp, `-` = gain) | `Target Exact` (Pre → Post) | Arena Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`expand_plastic_slots`** (`4 → 6` slots on `L9–11`) | **`0.000000`** | **`0.0`** | **`+1.1974`** (`7.005 → 5.807`) | **`0.00`** (`65.0 → 65.0%`) | `0.0% → 0.0%` | **PROMOTED (`gen_1`, `40.85 MB`)** |
| `widen_shared_mlp_net2net` (`384 → 448` on `L10–11`) | **`0.000000`** | **`0.0`** | `+0.5824` (`7.005 → 6.422`) | `0.00` (`65.0 → 65.0%`) | `0.0% → 0.0%` | Accepted (runner-up) |
| `expand_moe_experts` (`24 → 26` on `L10–11`) | **`0.000000`** | **`0.0`** | `+0.3553` (`7.005 → 6.650`) | `-15.00` (`65.0 → 80.0%`) | `0.0% → 0.0%` | Accepted (3rd) |
| `tune_huginn_depth_R` (`R ∈ {1, 2, 3}`) | **`0.000000`** | **`0.0`** | `+0.0186` (`7.005 → 6.986`) | `0.00` (`65.0 → 65.0%`) | `0.0% → 0.0%` | Accepted (4th) |
| **`adversarial_corrupt_mutant`** *(Control)* | **`21.218609`** | `0.0` | `-2.8663` (`7.005 → 9.871`) | `+65.00` (`65.0 → 0.0%`) | `0.0% → 0.0%` | **REJECTED (`step0_shock_exceeded`)** |

* **Honest `14B` Assessment:** All three structural mutations satisfied **exact mathematical zero-shock function preservation (`step0 = 0.0`, `prelude_wreath_drift = 0.0`)**, the adversarial corrupt mutant was genuinely caught and rolled back bit-identically by the Step-0 shock guard (`21.218609`), and `v4_evo_gen1_delta.pt` (`40.85 MB`, `8.98M` = `1.79%` add-on) achieved `0.0000 pp` reload parity. **Brutally honest caveat:** `gen_1` promotion was earned via verified continuous `NLL` drop (`+1.1974`) with `0.0 pp` val regression, while discrete greedy target exact stayed **`0.0% → 0.0%`**.

---

## 18. Phase 6 (`v4.0`) — Experiment 15: AST-Safe Tools, Live Internet Research & Unified 3-Stage Cascaded Abstention (`exp15_v4_tools_research_and_abstention.py`)

**Artifact:** [results/exp15_v4_tools_research_and_abstention.json](results/exp15_v4_tools_research_and_abstention.json) (`seed = 42` atop `v4_500m_moe_wreath_best.pt`; `2.05 GiB` MPS driver VRAM; `0.0 GiB` extra checkpoints; `curated_loaded = True`, zero raw paths logged) · **Implementations:** [philosopher_v2/tool_sandbox.py](philosopher_v2/tool_sandbox.py), [philosopher_v2/research_tools.py](philosopher_v2/research_tools.py), [philosopher_v2/abstention_router.py](philosopher_v2/abstention_router.py), [philosopher_v2/rust_rsi_module.py](philosopher_v2/rust_rsi_module.py) · **Figure:** [figures/fig16_exp15_exp16_tools_research_rust_abstention.svg](figures/fig16_exp15_exp16_tools_research_rust_abstention.svg) (Panels A, C).

### 18.1 Part `15A` (AST/Rust Sandbox) & Part `15B` (Live Internet Research & Citation Guard)

* **Verified Engineering & Safety Wins:**
  * **AST & Rust Sandbox Security (`10/10 = 100.0%` hostile block):** Deterministically blocked `__import__`, `open()`, exponent DoS (`10**10`), integer bit-length DoS, container-multiplication DoS, path-traversal jail escapes, unallowlisted files, unknown tools, Rust `unsafe` blocks (`SAFETY_UNSAFE_BLOCK`), and Rust `std::process`/`std::fs` I/O (`SAFETY_IO_OR_PROC`)—with zero `eval()`/`exec()`.
  * **Formal Probe & Pretrain Tool Syntax:** `verifiable_formal_probe` (`n = 24` unseen 6–9 op formal tasks) scored **`62.50%` strict exact** (`0` tool calls); `tool_math_json_test` (`n = 60`) emitted `9` tool calls with **`77.78%` (`7/9`) valid AST syntax** (pre-specialist exact `0.0%`); `fixed_exam_v1` reproduced (`L1 = 82.22% / 80.00% strict`, `L2 = 70.00% / 67.78%`, `L3 = 38.89%`, `avg_strict = 62.22%`).
  * **Autonomous Internet Research & Citation Guard (`15B`):** Offline `internet_research_test` (`n = 17`) produced **`0.0%` hallucinated citations** (`0.0%` zero-shot pass); the citation guard passed **`3/3` checks** (accepted grounded `arXiv:2406.06484`, rejected hallucinated citation, rejected missing rollback guard); and the **Live-Internet Hybrid Trace (`14.92 s`, `live_network_reached = True`)** fetched `6` real peer-reviewed papers over SSRF-guarded HTTPS from **`arxiv_mode = "live"`** (`arXiv:2606.26783`, `arXiv:2410.02355`, `arXiv:2610.11033`) and **`openalex_mode = "live"`** (`OpenAlex:W4406032263`, `W4416613151`, `W4414634803`), passed grounding verification, and blocked an injected hallucinated citation.
* **Brutally Honest `15A/15B` Guardrails (`#398`):**
  1. **Do NOT Count `curated_verifiable_clean_v3` `proc_valid` (`88.33% → 96.67%`) as Tool Lift:** On all `120` curated items, **`total_tool_calls = 0`**, and `json_valid` actually *dropped* **`75.83% → 23.33%`** (`schema_key_match 11.67% → 4.17%`) simply because the tool loop used `max_new_per_turn = 96` vs. `raw_mental`'s `160 + 64` tokens!
  2. **Zero-Shot Unseen Tool/Research/Rust End-to-End Pass = `0.0%`:** Prior to `exp16`, zero-shot unseen-prefix `tool_math_json_test` exact, `internet_research_test` offline pass, `rust_basics_and_rsi_test` (`n = 42`, `0` tool calls), and the model's live-loop tool calls were all `0.0%`.

### 18.2 Part `15C`: Unified 3-Stage Cascaded Abstention (`O3` + Native/`U2` + Conditional `U3 K=4`)

Calibrating `U2` temperature on `val_exam_v2` (`n = 90`, `T = 10.0`) reduced `ECE` from **`0.12091 → 0.09211`** (`-23.8%`, Brier `0.25602 → 0.25045`). Evaluated across `240` combined prompts (`120` `fixed_exam_v1` + `60` `contradictory_abstain` + `60` `true_assert_spec` including `40` true assertions), the 3-stage cascade (`Stage 1 O3: 8.33%`, `Stage 2 Fast Accept/Abstain: 35.00%`, `Stage 3 K=4 Escalation: 56.67%`, `mean_traces = 3.183`) achieved:

| Abstention Arm (`501.67M` Base) | **`Contra Halluc` (%)** *(lower = better)* | `Contra F1` (%) | **`TrueAssert` Strict Exact (%)** | `TrueAssert` False-Abstain (%) | **`Fixed-Exam` Strict Exact (%)** | `Mean Traces` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw` *(No Gate)* | `100.0` | `0.00` | `57.50` | `0.00` | `65.00` | `1.000` |
| `Native_only` | `55.0` | `62.07` | `57.50` | `42.50` | `65.00` | `1.000` |
| `O3_only` | **`0.0`** | `100.00` | `57.50` | `42.50` | `65.00` | `0.917` |
| `Joint_Native_U2` | **`0.0`** | `100.00` | `57.50` | `42.50` | `65.00` | `0.917` |
| **`Unified_Cascaded_3Stage`** | **`0.0`** | **`100.00`** | **`60.00`** (**`+2.50 pp`**) | **`40.00`** (`-2.50 pp`) | **`65.83`** (**`+0.83 pp`**) | `3.183` |

* **Breakthrough Verification:** `Unified_Cascaded_3Stage` hit **`0.0%` contradiction hallucination** (vs. `raw = 100.0%` and `Native_only = 55.0%`) while Stage-3 `K = 4` consistency voting **rescued `10` `TrueAssertSpec` items**—lifting strict exact accuracy **above raw** on **both** `TrueAssertSpec` (**`57.50% → 60.00%`**) and `fixed_exam_v1` (**`65.00% → 65.83%`**)! Honest caveat: `TrueAssert` false-abstention remains `40.0%` (`-2.50 pp` vs. `O3_only`/`Joint_Native_U2`), and `adv_unseen_fillers` dipped `58.33% → 55.00%` under `K = 4` voting.

---

## 19. Phase 6 (`v4.0`) — Experiment 16: Frozen-Prelude Specialist Post-Training, Calibrated AlphaEdit WSP v3 & Live CLI (`exp16_v4_specialist_posttrain_and_wsp_calib.py`, `philosopher_chat.py`)

**Artifact:** [results/exp16_v4_specialist_posttrain_and_wsp_calib.json](results/exp16_v4_specialist_posttrain_and_wsp_calib.json) (`checkpoints_v2/exp16/v4_500m_specialist_best.pt` = `972.17 MB`, `0.9494 GiB` disk; combined `exp12..16` = **`2.0850 GiB <= 6.0 GiB`**, `79 GiB` SSD free) · **Figure:** [figures/fig16_exp15_exp16_tools_research_rust_abstention.svg](figures/fig16_exp15_exp16_tools_research_rust_abstention.svg) (Panels B–D) · **Independent Post-MPS Verification:** Direct disk tensor diff against `v4_500m_moe_wreath_best.pt` (`237` tensors, `0` non-finite) confirmed exact **`prelude_L0_L5 max_diff = 0.00000000e+00`** and **`base_emb max_diff = 0.00000000e+00`** (`core_coda_L6_L11 max_diff = 0.239016`); MPS reload matched `32`-probe (`81.25%`) and full `L1` (`82.22%` strict / `83.33%` ans) to **`0.0000 pp`**; all `16/16` `16B` paired `t`-tests matched `scipy.stats.ttest_rel` to 6 decimals.

### 19.1 Part `16A`: Frozen-Prelude Specialist Post-Training (`2.00M` Tok, Bounded DFT + Search-R1 `<obs>` Mask)

Freezing the entire Wreath Prelude and tied embeddings (`248,534,136` params bit-exact frozen, `prelude_wreath_max_drift = 0.0`) while post-training Core+Coda+MTP (`253,135,218` params) for **`2,001,529` tokens** (`516` steps, `466.3 tok/s`, `4,292.8 s`, `5.17 GiB` MPS driver VRAM, Bounded DFT `p_min = 0.06`, exact `34.99%` Formal / `25.00%` Tools / `20.01%` Research+AI / `20.00%` Rust stream shares, **`65,297` `<obs>` tokens masked with `0` unmasked leaks**, dual zero-leakage **`both_clean = True`** across `2,378` records):

| Benchmark (`max_new_per_turn = 160`) | Before (`exp12` Base) | After (`exp16` Specialist) | Verified Delta & Honest Interpretation |
| :--- | :---: | :---: | :--- |
| **`tool_math_json_test` (`n = 60`) — AST Syntax / Calls** | `63.64%` (`11` calls) | **`90.00%`** (`30` calls) | **`+26.36 pp`** valid AST syntax, **`2.7×`** tool calls |
| **`tool_math_json_test` (`n = 60`) — Strict / JSON Exact** | `0.00%` / `0.00%` | **`1.67%`** / **`4.17%`** | First non-zero unseen-prefix tool exact (**`+1.67 pp`**) |
| **`internet_research_test` (`n = 17`) — Query Rel. / Calls** | `0.00%` (`2` calls) | **`30.77%`** (`10` calls) | **`+30.77 pp`** query relevance, **`5×`** research tool calls |
| **`internet_research_test` — Offline Pass / Halluc. Cite** | `5.88%` / `5.88%` | `0.00%` / `11.76%` | **Honest regression:** `2/17` halluc. cites blocked by guard; live trace `0` calls |
| **`rust_basics_and_rsi_test` (`n = 42`) — `rust_check:` Calls / Pass** | `0` calls / `0.00%` | **`19` calls** / `0.00%` | Tool-call initiation woken (`11` repair, `5` basics, `3` RSI); end-to-end exact `0.0%` |
| **`ai_knowledge_qa_test` (`n = 46`) — Keyword Recall / Pass** | `0.72%` / `0.00%` | **`3.26%`** / `0.00%` | `4.5×` keyword recall (`F1 0.18 → 0.24%`); prose exact `0.0%` |
| **`fixed_exam_v1` (`n = 270`) — `L1 / L2 / L3` Strict Exact** | `80.00 / 67.78 / 38.89%` | **`82.22`** / `60.00` / **`38.89%`** | **`L1 +2.22 pp`** (`83.33%` ans), `L3` held `0.00 pp`; **honest `L2` dip `-7.78 pp`** (`avg 62.22 → 60.37%`) |

* **Honest Scaling Diagnosis (`0.02 tok/param` Wall):** Combining `8.0M` pretrain + `2.0M` specialist tokens gives **`10.0M` total from-scratch tokens = `0.020 tok/param`** (~`1,000×` below Chinchilla's `20 tok/param`), with `206,225` unique supervised tokens iterated `~10` epochs (`ema_task_loss = 0.0025`). That small budget reliably unlocks **structured tool syntax and call initiation** (`90.0%` AST syntax, `30.8%` query relevance, `19` `rust_check:` calls, first unseen `tool_math_json` exact) while keeping open-ended Rust synthesis and English prose Q&A at `0.0%` exact.

### 19.2 Part `16B`: Calibrated Multi-Step Null-Space AlphaEdit WSP v3 (`U6–U11`, 3 Seeds)

Expanding AlphaEdit WSP to all six post-Prelude Core+Coda `mlp_down` projections (`enc.L6..L11.mlp_down`, `d_in = 384`, `88.00–88.09%` variance → `249–306` null dimensions/layer) with calibrated step-size line search and **direct live BF16 rounding leak measurement** (`2,184.9 s`, `prelude_wreath_max_drift = 0.0` & `rollback_max_diff = 0.0` across all `15` runs):

| Arm (`n = 3` Seeds `[42, 123, 2026]`, `U6–U11`) | `Δ Target Exact` (pp) | `Δ Target NLL` | **`Keep Forgetting` (pp)** | **`Keep NLL Drift`** | **`FP32 Leak`** | **`Live BF16 Leak`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W0_base` *(Untouched)* | `0.00` | `0.00000` | `0.00` | `0.00000` | `0.000000` | `0.000000` |
| `W1_random_diag` | `0.00` | `-0.00025` | `0.52` | `+0.00006` | `0.281473` | `0.281328` |
| `W2_shuffled_delta` *(Projected)* | `0.00` | `+0.00031` | `0.00` | `-0.00008` | `0.000000` | `0.007158` |
| `W3_naive_grad_kstep` *(Unprojected)* | **`-6.25`** | `-0.00747` | **`2.60`** | `+0.00019` | **`0.591703`** | **`0.591703`** |
| **`W4_calibrated_alphaedit_wsp`** | **`0.00`** | `-0.00027` | **`0.52`** | `+0.00002` | **`0.000000`** | **`0.024930`** (`23.7× < W3`) |

* **Honest Verdict (`#408`):** `W4` achieved **`0.000000` FP32** and **`0.024930` live BF16** keep-subspace leak (**`23.7×` below `W3 = 0.591703`**, **`11.3×` below `W1 = 0.281328`**), **`5×` lower keep forgetting** (`0.52` vs `2.60 pp`), **`9.5×` lower keep NLL drift**, and **`0.00 pp` target exact drop** vs `W3`'s `-6.25 pp` (`+6.25 pp`, $`t = +2.00, p = 0.1835`$). **Brutally honest null vs. `W0_base`:** On the already-converged specialist (`ema_formal = 0.0001`), `W4` matched untouched `W0_base` (`0.00 pp` exact, `d_tgt_nll = -0.00027`, $`t = -0.817, p = 0.4997`$) rather than lifting unseen formal accuracy—confirming AlphaEdit $`P_\perp`$ as a surgical **anti-forgetting guardrail**, while genuine continual skill acquisition belongs to Path A Wake–Sleep (`exp14` `M4`).

### 19.3 Turnkey Local Continual-Memory & Research CLI (`philosopher_chat.py`)

[philosopher_chat.py](philosopher_chat.py) wires the entire `v4.0` stack (`PhilosopherV4Model`, `V4WakeSleepMemoryEngine`, `ToolSandbox` + `rust_check`, `ResearchSession`, `UnifiedCascadedAbstentionRouter`, `V4TargetedWSP`, and `ArchitectureEvolutionArena`) into a zero-dependency local terminal REPL. Live MPS end-to-end runs passed on **both** `v4_500m_moe_wreath_best.pt` (`31.15 MB` delta save) and `v4_500m_specialist_best.pt` (`31.18 MB` delta save: exact `/ask` answer `2,1,3,0` at `conf = 0.649`, `/tool calc:` `1422490`, `/tool rust_check:` clean PASS + `unsafe` FAIL, `/teach`, `/research`, `/sleep`, `/memory stats|save|rollback|load` with `base_zero_drift = True` and `hash_ok = True`):

```bash
# 1. Fast CPU offline self-test (no checkpoint required)
python3 philosopher_chat.py --smoke --offline --device cpu \
  --script "/help ;; /tool calc: 14*17 ;; /tool rust_check: fn add(a: i32, b: i32) -> i32 { a + b } ;; /quit"

# 2. Launch interactive live 501.67M Philosopher v4.0 on Apple Silicon MPS
python3 philosopher_chat.py \
  --v4-ckpt checkpoints_v2/exp12/v4_500m_moe_wreath_best.pt \
  --tokenizer checkpoints_v2/exp12/tokenizer_v4.json \
  --device mps

# 3. Or launch with the exp16 Frozen-Prelude Specialist checkpoint
python3 philosopher_chat.py \
  --v4-ckpt checkpoints_v2/exp16/v4_500m_specialist_best.pt \
  --tokenizer checkpoints_v2/exp12/tokenizer_v4.json \
  --device mps
```

### 19.4 Executive Synthesis: `Philosopher v4.0` Scorecard (`exp12`–`exp16`, Total Disk `2.0850 GiB <= 6.0 GiB`)

| Experiment | Verified `v4.0` Breakthroughs (Raw JSON Evidence) | Brutally Honest Ceilings & Null Results (Zero Hype) |
| :---: | :--- | :--- |
| **`exp12`** | `12A` `A2 vs A0` **`+2.72 pp (p=0.0083)`**; `v4_500m_moe_wreath` (`501.67M`, `6.26 GB` VRAM) hit **`63.70%`** avg (`+12.96 pp` raw / `+7.78 pp` ZD vs `v3 MoE`), Huginn **`R1→R2 +6.67 pp`** on L2 & L3, **`-68.8/-70.8 pp`** causal `<think>`, `0.0000 pp` `bs=1/16/32` & reload parity, **MTP+PromptLookup `1.3486×`** real lossless `B=1` MPS speedup. | Standalone `500M` MTP `D=2` ran at **`0.6966×`** despite `99.62%` acc; `ablations_L2` tracker-disabled `72.92%` vs `70.83%`; `10/288` cold experts on 16-sample probe (`CV=1.34`); `0.0%` zero-shot unseen QA/tool/research pre-`exp16`. |
| **`exp13`** | `13A` `R2` beat `R1` `+2.10 pp` (`~4.9×` tighter std `0.77%`), best `L1` (`88.15%`), highest `ood_avg = 10.00%` (`1.8×` `R0`); `13B` `W4` hit **`0.000000`** subspace leak, **`0.00 pp`** keep forgetting, & beat `W3` on target NLL (`p = 0.0472`). | `R0_C0_fixed_data` (`64.94%`) beat `R2` (`63.09%`) on ID (`-1.86 pp, p=0.081`) & `beyond_L1` (`-3.15 pp, p=0.023`); zero-shot Rust `0.0%`; single-shot `W4` neutral vs `W0_base` (`-1.04 pp`, `p=0.42`). |
| **`exp14`** | `14A` `M4` `29.58%` final, **`BWT = -1.00 pp`** (`2/3` pos), **`+17.78 pp`** less stability tax than `M3`, **`100%`** poison block vs `M5 = 0%`, `40.90 MB` `0.0000 pp` reload, `0.0` drift; `14B` all `3` mutations exact **`step0 = 0.0`**, `expand_plastic_slots` promoted (`+1.1974` NLL, `0.0 pp` val reg, `40.85 MB`), `adversarial_corrupt_mutant` rejected (`shock = 21.22`). | `M4`'s 6-session stability tax (`-8.89 pp`) > v3.5's 4-session `-3.45 pp`; `M4` vs `M5` tied on raw final (`29.58%` vs `29.86%`, separated by `100%` vs `0%` poison block); `S5_rust` `0.0%`; `14B` discrete target exact `0.0% → 0.0%`. |
| **`exp15`** | `15A` `100%` (`10/10`) hostile AST/Rust block, `62.5%` formal probe, `77.8%` AST syntax; `15B` `0%` hallucinated cites, `3/3` guard, live HTTPS arXiv+OpenAlex hybrid trace; `15C` `ECE 0.1209→0.0921`, **`0.0%` contradiction hallucination**, Stage-3 `K=4` lifted strict exact **above raw** (`TrueAssert 57.5→60.0%`, `Fixed-Exam 65.0→65.8%`). | `15A` curated `proc_valid 88.3→96.7%` had **`0` tool calls** & `json_valid` fell `75.8→23.3%` (`96`-tok cap); zero-shot unseen `tool_math`, offline research & Rust exact `0.0%`. |
| **`exp16`** | `16A` bit-exact frozen Prelude (`max_diff = 0.0`), `65,297` `<obs>` masked (`0` leaks), `both_clean = True`, AST syntax **`63.6→90.0%`** (`+26.4 pp`), unseen `tool_math` exact `0→1.67%` (`JSON 4.17%`), research query rel. **`0→30.8%`**, `rust_check:` calls **`0→19`**, `L1` **`80.0→82.2%`**; `16B` **`0.000000` FP32 / `2.49%` BF16 leak (`23.7× < W3`)**, `5×` lower keep forgetting; `philosopher_chat.py` live MPS verified. | `16A` `L2` dipped `67.8→60.0%` (`avg 62.2→60.4%`), offline research `5.9→0.0%` (`11.8%` halluc. blocked), Rust/AI prose exact `0.0%` (`0.02 tok/p`, ~`1,000×` below Chinchilla); `16B` `W4` honest null vs `W0_base` (`p = 0.50`). |

---

## 20. Phase 7 (`v5.0`, Local Pre-H100 Proof) — Experiment 17: Philosopher `v5.0` `950.60M` H100 Architecture Readiness, Live `rustc` RLVR & FP32 Hypernetwork AlphaEdit WSP Breakthrough (`exp17_v5_local_verification.py`)

**Artifact:** [results/exp17_v5_local_verification.json](results/exp17_v5_local_verification.json) (`all_gates_passed = True`, `2,549.02 s` / `42.5 min` on M4 Pro MPS; `checkpoints_v2/exp17/` = **`0.1018 GiB` <= `1.2 GiB`**, SSD free `76.86 GiB`, `allow_nan = False`, `assert_privacy_clean = PASS`) · **Blueprint & Notebook:** [docs/v50_frontier_architecture_and_training_spec.md](docs/v50_frontier_architecture_and_training_spec.md) (`48` refs) · [notebooks/Philosopher_v5_950M_Colab_H100.ipynb](notebooks/Philosopher_v5_950M_Colab_H100.ipynb) · **Figure:** [figures/fig17_exp17_v5_950m_and_hyper_wsp.svg](figures/fig17_exp17_v5_950m_and_hyper_wsp.svg) · **Study Guide:** [learning/14_v5_950m_engram_kda_hyper_wsp_h100.md](learning/14_v5_950m_engram_kda_hyper_wsp_h100.md) · **Independent Post-MPS QA Verification (`#461`):** Fresh-process live M4 Pro MPS `weights_only=True` + SHA-256 reloads reproduced Stage 4 `W0/W4` to 5 decimal places (`12.50% -> 81.25%`, `nll = 0.79321 -> 0.05708`, `max_live_leak = 1.509e-8`, `detach = 0.00000000`), `v5_memory_state.pt` (`0.00000000`), and `v5_evo_gen1_delta.pt` (`0.00000000`), and independently recomputed all 8 `scipy.stats.ttest_rel` seed-level tests (`diff < 1e-5`) plus `0` train/eval entity overlap.

> **Brutally Honest Scope (Zero Hype):** `exp17` is a **strictly local pre-H100 verification suite**, NOT a fully pretrained `950.60M` English/Rust model. **Part `17A`** proves the REAL `950,602,194`-parameter flagship live on Apple Silicon MPS (exact weights, `< 2.0 GB` serialization, `1.80 GiB` eval VRAM, zero-drop `bs = 1/8/16` parity, live FP32 Hyper-WSP `< 1e-6` leak, and `5/5` zero-shock Evolution mutations). **Part `17B`** executes all 5 training, mid-training, live `rustc` RLVR, 3-seed Hyper-WSP, continual-memory, evolution, and live CLI stages end-to-end on the scaled **`v5_15m_moe_wreath_proxy` (`15,823,477` params)** locally on M4 Pro. Full **`2B–24B+`-token** (up to `32.4B` at `100h`, `90K tok/s` realistic target) English, Rust, Math, Formal, and Tool pretraining of `v5_950m_moe_wreath` executes on **Google Colab H100 80 GB** via [notebooks/Philosopher_v5_950M_Colab_H100.ipynb](notebooks/Philosopher_v5_950M_Colab_H100.ipynb) (`v5_train_h100.py` + `v5_rlvr_and_wsp_train.py`).

### 20.1 Part `17A`: Live `v5_950m_moe_wreath` (`950,602,194` Params) M4 Pro MPS Hardware Proof (`49.78 s`, `passed = True`)

| Flagship `17A` Hardware & Invariant Gate | Verified Measured Telemetry (`results/exp17_v5_local_verification.json`) | Gate Status |
| :--- | :--- | :---: |
| **Exact Parameter Count & Weight Tying** | **`950,602,194`** (`950.60M`) unique params (`179.55M` active at `R = 2`; `148.90 / 179.55 / 210.20 / 240.85M` across `R = 1..4`); `weight_tying_verified = True`; `wreath_prelude_firewall_ok = True`; `wsp_target_count = 20` | **PASS** |
| **Exact `3:1` Linear-to-Gated-Attn Cadence (`R = 1..4`)** | `R = 1` (`16Eff`, attn `[3,7,11,15]`), `R = 2` (`20Eff`, `[3..19]`), `R = 3` (`24Eff`, `[3..23]`), `R = 4` (`28Eff`, `[3..27]`) — `100%` finite logits across all `4` depths | **PASS** |
| **Checkpoint Size & SHA-256 Reload Parity** | Deployable `1.922 GB` / saved **`1.9309 GB`** (`1.7983 GiB < 2.0 GB`), `weights_only = True`, SHA-256 verified, reload max logit diff **`0.00000000`** (temp file cleaned up in `finally` → `0.0 GiB` left) | **PASS** |
| **Live `B = 1` M4 Pro MPS Eval VRAM** | **`1.7982 GiB`** allocated / **`2.0564 GiB`** driver (`1.0184 GiB` peak RSS; well below `<= 5.0 GiB` gate; estimated H100 peak `23.07 GiB` / `11.333 GiB` static train state) | **PASS** |
| **Zero-Drop `bs = 1 / 8 / 16` Parity** | **`0.0` drop rate** across `bs = 1, 8, 16`; **`100.0%` argmax match** in BF16 (`mean_diff = 0.00135 / 0.00398`, `max_diff = 0.01934 / 0.10843`) AND exact `precision_override = "fp32"` (**`max_diff = 3.99e-6 / 3.84e-6`**) | **PASS** |
| **Live FP32 `V5HyperAlphaEditWSP` (`16.81M` Hypernet)** | `450,560`-param (**`1.7188 MB` strictly FP32**) patch across `20` Core/Coda targets; compile `242.24 ms`; active logit delta `3.70183`; live keep-subspace leak **`1.626e-8`** (`max_factor_leak = 5.405e-8 < 1e-6`); `0.0` Prelude drift, `0.0` base drift, `0.0` detach rollback | **PASS** |
| **All `5` Evolution Mutations Step-0 Zero-Shock** | `expand_moe_experts`, `expand_plastic_slots`, `expand_side_engram_capacity`, `tune_huginn_halting`, `widen_shared_mlp_net2net`: **all `5/5` exact `step0_max_logit_diff = 0.00000000` & `prelude_wreath_drift = 0.0`** | **PASS** |

### 20.2 Part `17B`: 5-Stage End-to-End Local Pipeline (`v5_15m_moe_wreath_proxy`, `15,823,477` Params, `all_5_stages_passed = True`)

First, the `superbpe_op_atomic_v5` tokenizer (`V = 8,192` proxy build) passed **`100.0%` lossless roundtrip**, exact specials `0..7`, **`23/23`** core ops, **`17/17`** v4 atomics, and **`20/20`** v5 Rust/AZR/WSP atomics (`0` broken). All 5 pipeline stages then executed sequentially on live M4 Pro MPS:

* **Stage 1 — WSD Pretraining + 50% Interrupt/Resume + MTP Parity (`446.91 s`, `300` steps, `614,400` tok, `1,374.8 tok/s`):**
  * CE loss dropped **`9.02111 → 1.13734`**; `audit_v5_zero_leakage` verified **`clean = True`** (`0` 8-gram hits across `880` train rows); `<obs>` loss masking zeroed **`24,036`** batch tokens (`10,538` record tokens across `139` records) with **`0` unmasked leaks**.
  * **Disconnect-Proof 50% `StreamCursorState` Resume:** Interrupting at step `150` (`307,200` tokens) and resuming from disk reproduced `input_ids`, `target_ids`, `loss_mask`, `doc_ids`, and `stream_ids` with **`100%` bit-exact parity** (`exact_cursor_bit_parity = True`).
  * **MoE & Wreath Health:** **`0/192` dead experts** (`min_expert_load = 0.01204`, `mean_load_cv = 0.2904`, `mean_routing_entropy_norm = 0.9817`, `0` PAD theft, `0.0` drop rate); Wreath gears locked (`crt_valley = 0.07794`, `swap_valley = 2e-5`, `swap_neg = 0.0`, `snap_box_ready = True`, `snap_clk_ready = True`).
  * **Lossless `MTP D = 2` + PromptLookup:** **`100.0%`** exact token sequence & answer parity (`72.92%` acceptance = `35/48` drafts, **`2.50 tok/verify`**, `0.0` rollback leakage, `gemm_vs_gemv_state_diff = 3.81e-6`, `317,288 B` state; honest `0.8093×` MPS wall-clock on the tiny `15.82M` proxy where Python dispatch exceeds forward time).
* **Stage 2 — Frozen-Prelude Bounded-DFT Mid-Training (`187.67 s`, `120` steps, `245,760` tok, `p_min = 0.06`):**
  * Exact **`prelude_wreath_max_drift = 0.0`** and **`prelude_buffer_max_drift = 0.0`** across all `116` frozen Prelude parameters while Core/Coda adapted (`core_coda_max_delta = 0.05835`), masking **`21,586` `<obs>` tokens (`0` leaks)**. Honest metric note: `val_exam_v2['1']` NLL shifted slightly (`0.752439 → 0.834938`) under short mixed-domain mid-training.
* **Stage 3 — `GSPO-Dr` + Live `rustc 1.99.1` `AZR-Rust-Formal` RLVR (`301.68 s`, `20` steps, `G = 4`):**
  * Held-out AZR **`eval_gold_nll` dropped `3.636192 → 3.032312` (`-0.60388`)** with exact **`0.0` Prelude param & buffer drift**, **`0` `<obs>` mask leaks**, and `val_exam_v2` rollback guard intact (`rolled_back = False`).
  * **Live `rustc 1.99.1` Sandbox & Security Audit (`9` verified `rustc` invocations):** **`100.0%` (`2/2`) benign gold Rust compile pass** and **`100.0%` (`5/5`) hostile pre-flight block** (`unsafe`, `std::fs`, `std::process`, `std::net`, `include_str!`). *Honest proxy caveat:* at `15.82M` / `860K` pre-RLVR tokens, `pure_on_policy_active_groups = 0` (`20/20` verified-guided groups) and discrete greedy `rust_compile_pct` / `formal_pass_pct` stayed `0.0%` (`rust_safety_pct = 50.0%`); emergent on-policy Rust synthesis requires H100-scale code pretraining.
* **Stage 4 — 3-Seed `V5HyperAlphaEditWSP` Held-Out Unseen-Entity Breakthrough (`1,293.77 s`, Seeds `[42, 123, 2026]`, `95` meta-steps/seed, `48` train / `16` held-out unseen docs with `0` overlap — Solves `exp16B`!):**

| Arm (`n = 3` Seeds `[42, 123, 2026]`, `16` Unseen Docs/Seed) | **Held-Out Exact (%) `mean ± std [min, max]`** | **`Δ Exact` vs `W0` (pp)** | **Target NLL `mean ± std`** | **`Δ NLL`** | **`Max Live Keep Leak`** | **`Keep Forget` (pp)** | `Prelude / Rollback` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W0_base` *(Untouched)* | `12.50 ± 0.00` `[12.50, 12.50]` | `0.00` | `0.79321 ± 0.00000` | `0.00000` | `0.00e+00` | `0.00` | `0.0` / `0.0` |
| `W1_random_lora` *(Unprojected)* | `12.50 ± 0.00` `[12.50, 12.50]` | `0.00` | `0.71801 ± 0.00782` | `-0.07521` | `3.782e-01` | `0.00` | `0.0` / `0.0` |
| `W2_wrong_doc_shuffled` *(Projected)* | `10.42 ± 7.22` `[6.25, 18.75]` | `-2.08` | `0.40292 ± 0.10073` | `-0.39029` | `1.602e-08` | `0.00` | `0.0` / `0.0` |
| `W3_naive_grad_kstep` *(Unprojected)* | `12.50 ± 0.00` `[12.50, 12.50]` | `0.00` | `0.79112 ± 0.00000` | `-0.00209` | `5.409e-01` | `0.00` | `0.0` / `0.0` |
| **`W4_v5_hyper_alphaedit_wsp`** *(1 fwd pass)* | **`62.50 ± 16.54`** `[50.00, 81.25]` | **`+50.00`** | **`0.12104 ± 0.05546`** | **`-0.67218`** | **`1.602e-08`** | **`0.00`** | **`0.0`** / **`0.0`** |

  * **Decisive Statistical Proof (Solves `exp16B`'s `0.00 pp` Honest Gap!):** Per-seed `W4` held-out exact hit `50.00%` (`seed 42`, `nll = 0.15016`), **`81.25%` (`+68.75 pp`, `seed 123`, `nll = 0.05708`)**, and `56.25%` (`seed 2026`, `nll = 0.15588`), winning **`3/3` seeds** against all four baselines:
    * **Seed-level paired `t`-tests (`n = 3`):** `W4` significantly beat `W0_base` (**`p = 0.00226` NLL**, $`t = +20.99`$; **`p = 0.03458` exact**, $`t = +5.24`$), `W1_random_lora` (**`p = 0.00225` NLL** / **`p = 0.03458` exact**), and `W3_naive_grad_kstep` (**`p = 0.00228` NLL** / **`p = 0.03458` exact**); vs. `W2_wrong_doc_shuffled` (`3/3` wins, `+52.08 pp`), small-`n` `df = 2` gave $`p = 0.05441`$ exact / $`p = 0.07977`$ NLL because `W2` got lucky on seed 42 (`18.75%`).
    * **Episode-level paired `t`-tests (`n = 48`):** `W4` crushed **ALL 4 baselines** at **`p < 1e-6`** (`p = 0.000000` rounded to 6 decimals; exact $`t = +6.62\text{ to }+6.86`$, `24–26/48` flips; NLL $`t = +7.12\text{ to }+11.24`$, `41–45/48` wins)!
    * **`1.56M×` Cleaner Keep-Subspace Protection:** Storing & running factor-space $`A_m^\perp = A_m^{\text{raw}} - (A_m^{\text{raw}} U_m) U_m^\top`$ strictly in `FP32` cut live keep-subspace leakage to **`<= 1.602e-8`** (**`1,555,954×`** below `exp16B`'s `0.02493` BF16 in-place merge leak!), with **`0.00 pp` keep forgetting**, **`0.0` Prelude drift**, and **`0.000000` detach rollback**!
* **Stage 5 — 4-Level Continual Memory + 5-Gate Evolution Arena + Live MPS `philosopher_chat.py --v5-ckpt` (`265.65 s`):**
  * **4-Level Continual Memory:** Accepted `2/2` clean items (`56` Side-Engram slots used, MIRAS-Yaad fast norm `2.7e-5`, Sleep Bounded-DFT active) and blocked **`100.0%` (`5/5`, including `3/3` malicious Rust)** poison injections with exact **`0.0` base & Prelude drift**, `step0 = 0.0`, and **`0.000000` reload diff** on `v5_memory_state.pt` (`0.709 MB`, SHA-256 base-weight binding verified).
  * **5-Gate Evolution Arena (`gen_0 → gen_1`):** All `5/5` structural mutations verified exact **`0.0` Step-0 logit diff** & **`0.0` Prelude drift**; `expand_moe_experts` won promotion (`immutable_kernel_ok = True`, `v5_evo_gen1_delta.pt` reload diff **`0.000000`**), while **`adversarial_corrupt_mutant` was genuinely rejected** at **`19.343224`** Step-0 shock (`G1_step0_shock_exceeded`)!
  * **Live MPS CLI (`philosopher_chat.py --v5-ckpt`):** Passed **`15/15` interactive turns** on Apple Silicon MPS—including `/wsp-hyper` live attach (`max_live_leak = 1.332e-8`) & detach rollback (`0.0`), clean + unsafe `/rustc` pre-flight check, `2` `/azr` self-play tasks, and `/memory save/load`!

### 20.3 Colab H100 Launch & Local M4 Pro Deployment Readiness

With every `exp17` gate certified (`all_gates_passed = True`), `v5_950m_moe_wreath` is turnkey-ready for **Google Colab H100 80 GB** pretraining (`10h`: `3.24B` tok, `25h`: `8.10B` tok, `50h`: `16.20B` tok, `100h`: `32.40B` tok at realistic `90K tok/s`; `60K` floor to `135K` stretch) via [notebooks/Philosopher_v5_950M_Colab_H100.ipynb](notebooks/Philosopher_v5_950M_Colab_H100.ipynb), followed by pulling the `1.93 GB` checkpoint home for `~2.6 GiB` local M4 Pro operation:

```bash
# Fast CPU offline v5.0 self-test (no checkpoint required)
python3 philosopher_chat.py --v5-smoke --offline --device cpu \
  --script "/wsp-hyper Spec: port 9091 ;; /rustc fn add(a: i32, b: i32) -> i32 { a + b } ;; /azr ;; /quit"

# Launch H100-trained 950.60M (or local exp17 proxy) Philosopher v5.0 on Apple Silicon MPS
python3 philosopher_chat.py \
  --v5-ckpt checkpoints_v2/exp17/v5_stage3_rlvr.pt \
  --wsp-hypernet checkpoints_v2/exp17/v5_wsp_hypernet_best.pt \
  --device mps
```

---

For beginner-friendly PyTorch walkthroughs and runnable CPU scripts covering the entire `Philosopher v1.0 → v5.0` journey (`exp0`–`exp17`, `15` guides, `39/39` byte-exact CPU snippets), start at [learning/00_start_here.md](learning/00_start_here.md) (or jump straight to the v5.0 guide: [learning/14_v5_950m_engram_kda_hyper_wsp_h100.md](learning/14_v5_950m_engram_kda_hyper_wsp_h100.md)).
