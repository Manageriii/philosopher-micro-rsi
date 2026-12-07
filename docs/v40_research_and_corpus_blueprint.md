# Philosopher v4.0 Research, Architecture & Corpus Blueprint

> **Target Platform:** Apple Silicon M4 Pro (24 GB Unified Memory, PyTorch MPS, `460 GiB` SSD with `84 GiB` free).
> **Baseline Host Codebase:** [v35_architecture_and_memory_research.md](./v35_architecture_and_memory_research.md), [scale_500m.py](../philosopher_v2/scale_500m.py), [continual_memory.py](../philosopher_v2/continual_memory.py), [wsp_v2.py](../philosopher_v2/wsp_v2.py), [ontology_module.py](../philosopher_v2/ontology_module.py), [results/exp9_scale_500m_v3.json](../results/exp9_scale_500m_v3.json), and [results/exp11_path_a_moe_continual_memory.json](../results/exp11_path_a_moe_continual_memory.json).
> **Audience:** Actionable engineering specification for the `v4.0` architecture (`philosopher_v2/v4_architecture.py`), tooling/research/abstention/corpus stack (`philosopher_v2/tool_sandbox.py`, `philosopher_v2/research_tools.py`, `philosopher_v2/abstention_router.py`, `philosopher_v2/v4_corpus.py`), and `exp12`–`exp15` empirical verification suite.
> **Epistemic Standard:** Grounded strictly in verified repository baselines, audited lessons from two prior local research threads, and primary peer-reviewed / arXiv literature (2022–2026). Every proposed upgrade specifies exact tensor shapes, numerical stability guards, MPS memory/disk budgets, falsification controls, and brutally honest capability ceilings for a laptop-trained `500M` model.

---

## Executive Summary

1. **Disk Space & Hard `v4.0` Storage Budget (`Section 1`):** The host volume holds **`84 GiB` free** (`347 GiB / 460 GiB`, `81%` used), with existing `checkpoints_v2/` occupying **`8.8 GiB`** across `exp1`–`exp11`. To keep `>= 78 GiB` free for macOS unified-memory swap headroom and APFS snapshots, **all `v4.0` artifacts across `exp12`–`exp15` are hard-capped at `<= 6.0 GiB` total** via BF16 weight-only rolling atomic saves (`~975 MB` per `500M` base checkpoint; `<= 45 MB` per continual/WSP/evolution delta checkpoint; zero optimizer state saved on disk).
2. **Prior Local Research Synthesis (`Section 2`):** Auditing both prior local research threads yields **11 high-ROI, empirically battle-tested mechanisms** (Zero-Shock residual-gate expansion, AlphaEdit null-space projection, Search-R1 `<obs>` masking, Bounded DFT for SFT consolidation, Dynamic YaRN `s = 1.0` short-context preservation, `FP32` zero-weight-decay MoE routers, 100% `</think>` supervision, ReplaySSM-style exact state rollback, ULP-safe FP32 verification logits, AST-safe tool sandboxing, and DGM/AlphaEvolve archive-gated evolution) alongside **7 explicit rejections/deferrals** (pure VQ-VAE concept tokenizers, two-sided `BiOrtho` on warm-started deltas, naive Gaussian Shrink-and-Perturb, cross-basis `Muon` linear averaging, MoBA sparse attention below `64K`, `2,800`-token marathon `<think>` traces, and unsafe `exec()` self-rewriting).
3. **Philosopher `v4.0` `500M` MoE+Wreath Core Spec (`Section 3`):** **`v4_500m_moe_wreath`** upgrades `v3_500m_moe_wreath` (`500.80M` / `82.42M` active) to a **`12`-unique-layer → `16`-effective-layer (`R = 2`) Huginn Prelude / Recurrent-Core / Coda** topology (`501.69M` total unique, `67.12M` 1-pass Flash active, `88.36M` `R = 2` effective active) with:
   - **Strictly unlooped Prelude `L0–L5`** protecting all three `FP32` Wreath v1.2 algebraic gears (`L1` CRT Clock, `L2/L5` Unsigned Swap-Boxes) from `G^2` double-application interference (`exp3` `M2b` `-9.34 pp`),
   - **Huginn Recurrent Semantic Core `C0–C3`** (`4` unique blocks looped `R = 2` by default, scalable `R ∈ {1, 2, 3, 4}` at test time with exact `3:1` hybrid cadence at every `R`),
   - **DeltaProduct (`n_h = 2`, `β ∈ (0, 1.98]`)** generalized rank-2 Householder mixers with `FP32` L2-norm and WY triangular inverse for BF16 stability,
   - **DeepSeek-V3 Aux-Loss-Free MoE** (`E = 24`, `top-2`, `d_exp = 1056`, `d_shared = 384` = `15.4%` active FFN width, `γ = 1e-3 -> 0.0`, FP32 zero-WD router, static zero-drop eval dispatch),
   - **Coda `D0–D1` + Dynamic Variable-`R` Cross-Layer `AttnRes`** (`D1` zero-gated bilinear depth-axis softmax readout over dynamic tap list `[h_L3, h_prelude, *h_core_passes]`, `33.3K` params, works for all `R ∈ {1, 2, 3, 4}`),
   - **QK-Norm + Dynamic YaRN RoPE (`d_head // 2` ramp, `m_scale = 1.0` when `T <= L_train`) + Moonlight RMS-Matched Muon** ($`0.2 \sqrt{\max(r, c)}`$),
   - **Stateless Multi-Token Prediction (`D = 2`)** with shared tied LM head (zero MTP KV-cache drift) and exact `< 0.8 MB` FP32 recurrent state-checkpoint rewind (`0.0000 pp` greedy parity, `rollback_leakage == 0.0`),
   - **`V = 8192` `superbpe_op_atomic_v4`** tokenizer (`+11.1%` AI/RSI doc compression over `V = 4096` with `23/23` formal ops + `<tool>/<obs>` tags 100% single-token atomic),
   - **Estimated Peak MPS Training VRAM:** **`4.96 GiB`** (`<= 6.5 GiB` driver observed target, well under the `<= 8.0 GiB` M4 Pro cap).
4. **Grounded v4.0 Corpus, Tooling, Internet Research & Cascaded Abstention (`Section 4`):** Unifies 4 strictly zero-leakage training streams (Pretrain `40%` Formal + Verify-Then-Abstain / `15%` Runtime-Only Curated Reasoning / `20%` Grounded AI/Architecture/RSI/WSP Literature Q&A / `25%` Multi-Turn `<tool>`/`<obs>` Trajectories; Post-Train `25% / 10% / 20% / 45%`) with Search-R1 `<obs>` loss masking, Bounded DFT post-training, AST-safe `calc`/`json_check`/`verify_trace`/`inspect_metric` sandboxing, SSRF-hardened `search_arxiv`/`search_openalex`/`fetch_url`/`search_local_kb`/`propose_upgrade` with anti-hallucination citation checks, and the 3-stage `O3 + Native + U2 + Conditional-U3` cascaded abstention router.
5. **Falsifiable `exp12`–`exp15` Experimental Matrix (`Section 5`):** Defines hard pass/fail bars across pretraining + MTP parity (`exp12`), tool-calling & cascaded abstention (`exp13`), safe zero-shock growth + WSP v3.0 AlphaEdit/SVF + DGM archive self-evolution (`exp14`), and autonomous literature-grounded research + Path A continual learning (`exp15`), anchored by a brutally honest capability ceiling table.

---

## 1. Host Disk Space Audit & Strict `v4.0` Checkpoint Budget

### 1.1 Measured Host Baseline (`df -h .` & `du -sh`)

| Path / Volume | Measured Size / Capacity | Notes |
| :--- | :---: | :--- |
| Host Data Volume (`/System/Volumes/Data`) | `460 GiB` total / `347 GiB` used / **`84 GiB` free** (`81%` full) | Must preserve `>= 78 GiB` free for macOS unified-memory swap & APFS snapshots |
| `checkpoints_v2/` (all `exp1`–`exp11`) | **`8.8 GiB`** | Dominated by `exp9` (`2.9 GiB`), `exp6` (`2.6 GiB`), `exp7` (`1.2 GiB`) |
| `checkpoints_v2/exp9/` (v3.0 `500M` flagship) | `2.9 GiB` | `v3_500m_moe_wreath_latest.pt` (`966.5 MB`) + `v3_500m_dense_latest.pt` (`965 MB`) + `65M` seed + post-train |
| `checkpoints_v2/exp11/` (v3.5 Path A 3-seed) | `390 MiB` (`0.3807 GiB`) | `12` lightweight `memory_state.pt` delta files (`~32–43 MB` each) |
| `checkpoints/` (`v1.0` immutable baseline) | `5.9 MiB` | `checkpoints/brain.pt` (`5.8 MiB`, **STRICTLY IMMUTABLE**) |
| `results/` + `figures/` + `docs/` + `philosopher_v2/` | `7.7 MiB` | Negligible disk footprint |

### 1.2 Hard `v4.0` Disk Budget (`exp12`–`exp15`)

All `v4.0` runs MUST follow four storage invariants enforced before every checkpoint write:
1. **Hard Total Campaign Cap: `<= 6.0 GiB`** across `checkpoints_v2/exp12`–`exp15` combined (leaves `>= 78 GiB` free at peak).
2. **BF16 Weight-Only Atomic Rolling Saves (`weights_only=True`):** Never persist optimizer momentum buffers (`BF16MuonAdamW` saves `~1.0 GiB/ckpt`), deduplicate tied `base_head.weight` (already proven in [scale_500m.py](../philosopher_v2/scale_500m.py#L3950-L3953)), and overwrite `*_latest.pt` / `*_best.pt` atomically via `.tmp -> replace`.
3. **Per-Experiment Allocation:**
   - `checkpoints_v2/exp12/` (v4.0 `500M` Pretrain + `12M` proxy ablations): **`<= 2.2 GiB`** (`1` flagship `v4_500m_moe_wreath_best.pt` `~975 MB` + `1` rolling `latest.pt` `~975 MB` pruned to best on exit + `3`-seed `12M` proxies `~150 MB` total).
   - `checkpoints_v2/exp13/` (Tool-Calling SFT/RLVR + Cascaded Abstention): **`<= 1.4 GiB`** (`1` post-trained `v4_500m_tool_best.pt` `~975 MB` OR LoRA/delta overlay `<= 120 MB` + `3`-seed `12M` tool/abstention controls `~200 MB`).
   - `checkpoints_v2/exp14/` (Zero-Shock Growth + WSP v3.0 AlphaEdit/SVF + DGM Evolution): **`<= 1.4 GiB`** (frozen base referenced by SHA-256 without copying; `<= 120 MB` per evolved archive delta/plastic-expert overlay + `3`-seed `12M` controlled growth arms).
   - `checkpoints_v2/exp15/` (Autonomous Literature Research + Continual Memory Integration): **`<= 1.0 GiB`** (`~45 MB` Path A + Research memory delta states across 3 seeds + compact `< 400 KB` offline research index).
4. **Runtime Disk Guard:** Abort checkpointing cleanly if `shutil.disk_usage(".").free < 65 * 1024**3` (`65 GiB` hard safety floor).

---

## 2. Synthesis of Prior Local Research Threads (Adopt vs. Defer/Reject)

Two extensive prior local engineering threads were audited end-to-end across their technical reports, architecture probes, and experimental logs:
- **Prior Local Research Thread A (Revisable Pyramid Reasoning, Progressive Upcycling, Latent Recurrence & Weight Self-Modification):** Iteratively evolved a hybrid reasoning model through 12 generations of depth upcycling, `MTP` distillation, `SEAL + SVF + AlphaEdit` null-space weight surgery, `Bounded DFT`, `CrossLayerAttnRes`, and `Huginn` latent recurrence.
- **Prior Local Research Thread B (Subspace Surgery, MoE Upcycling, Speculative Serving & Verifier Bridges):** Investigated `BiOrtho` vs. `CorePerp` vs. convex subspace merging, supervised domain-routed MoE upcycling, `YarnRoPE` short-context failure forensics, `PromptLookup + SharedHead MTP` rollback parity, `ThinkingBudgetValve`, surgical mixed-precision fusion, and pure VQ-VAE concept tokenizers.

### 2.1 High-ROI Findings to ADOPT in Philosopher v4.0

| # | Mechanism & Origin | Verified Empirical Finding | Concrete `v4.0` Adoption Spec |
| :-: | :--- | :--- | :--- |
| **1** | **Zero-Gate Residual Expansion** *(Thread A: SandwichNorm / LLaMA-Pro upcycling)* | Zero-initializing ONLY the residual down-projection / post-norm gate (`w3 = 0` or `out_proj = 0`, keeping up/gate projections non-zero) achieved **`Step-0 max logit diff = 0.000000`** across 4 depth expansions while avoiding the $`1/\sqrt{\varepsilon}`$ Jacobian blowup of zeroing RMSNorm inputs. | Use exact zero-init output projections (`exp_w3 = 0` / `out_proj = 0` with non-zero input weights) for `exp14` Zero-Shock Expert/Block Expansion and all plastic add-on branches. |
| **2** | **AlphaEdit One-Sided Null-Space Projection** *(Thread A `v12.1` + Thread B `BiOrtho`/`CorePerp` forensics)* | Thread B proved two-sided `BiOrtho` $`(I - U U^\top)\Delta W(I - V V^\top)`$ destroys warm-started specialist deltas living in the tangent bundle $`U V_\perp^\top \oplus U_\perp V^\top`$, and even `CorePerp` loses specialist signal stored in $`U^\top \Delta W V`$. Conversely, Thread A `v12.1` proved **one-sided input-activation null-space projection** $`P_\perp = I - U_{\text{keep}} U_{\text{keep}}^\top`$ (AlphaEdit, `arXiv:2410.02355`) grafted new deep-reasoning deltas while recovering `100%` on preserved math/audit tasks. | Upgrade `wsp_v2.py` → **WSP v3.0** (`exp14`) with **one-sided empirical activation null-space projection** $`\Delta W_{\text{proj}} = \Delta W P_\perp`$ over `fixed_exam`-disjoint core anchor activations, NEVER two-sided `BiOrtho`! |
| **3** | **Dynamic YaRN with `s = 1.0` Guard & Exact `d_head // 2` Indexing** *(Thread B YaRN forensics)* | Applying static YaRN (`m_scale = 1.069315`) unconditionally at short lengths caused an immediate **`-18.75 pp`** short-context drop from attention-logit over-sharpening; furthermore, indexing the ramp over `d_head` instead of `d_head // 2` corrupted rotary pairs. Switching to dynamic `m_scale = 1.0` for `T <= L_train` restored `+18.75 pp` instantly. | Implement **Dynamic YaRN** in `V4CausalAttentionBlock`: exact `s = 1.0, m_scale = 1.0` whenever $`T \le L_{\text{train}}`$ (`0.0000` short-context distortion), engaging NTK-by-parts over exact **`d_head // 2`** frequency pairs only for $`T > L_{\text{train}}`$. |
| **4** | **100% `</think>` Supervision + Search-R1 `<obs>` Masking** *(Thread B `<think>` trap + Search-R1)* | Thread B proved masking `</think>` loss to `0.0` lowers teacher-forced val loss while breaking autoregressive `</think>` closure; unbalanced `<think></think>` stubs also teach premature token-0 closure. Meanwhile, Search-R1 (`arXiv:2503.09516`) proved masking external `<obs>...</obs>` tokens prevents wasting capacity memorizing external tool outputs. | Enforce strict `1:1` balanced `<think>...</think>` and `<tool>...</tool>` tags with **`loss_mask = 1.0`** on ALL model-emitted structural tokens (`<think>`, `</think>`, `<tool>`, `</tool>`, `<ans>`, `</ans>`) and **`loss_mask = 0.0`** strictly on prompt and `<obs>...</obs>` tokens! |
| **5** | **Bounded Dynamic Fine-Tuning (DFT)** *(Thread A `v12` + Wu et al., `arXiv:2508.05629`)* | Standard SFT Cross-Entropy suffers $`1/p_t`$ gradient spikes on low-probability tokens, collapsing `<think>` entropy (`train_loss -> 0.003`). Weighting SFT CE by $`\operatorname{sg}(\operatorname{clip}(p_t, 0.06, 1.0))`$ prevented memorization collapse while preserving plasticity. | Use standard CE for from-scratch pretraining (`exp12`) so early $`p_t \approx 1/V`$ learns cleanly; switch to **Bounded DFT** ($`\operatorname{sg}(\operatorname{clip}(p_t, 0.06, 1.0)) \cdot \mathcal{L}_{\text{CE}}`$) for post-training tool/research SFT (`exp13`–`exp15`). |
| **6** | **FP32 Zero-WD Routers & Router-Distribution Protection** *(Thread B MoE audit)* | BF16 sub-ULP rounding and weight decay on MoE routers degraded routing purity; out-of-model attention grafts shifted `post_attention_layernorm` inputs into frozen routers and collapsed specialist accuracy (`11/16 -> 7/16`). | Keep all MoE routers strictly **`FP32` with `weight_decay = 0.0`**; never graft attention weights beneath a frozen MoE router without co-training or activation null-space clamping. |
| **7** | **Exact Speculative State Rollback + BF16 ULP Parity Audit** *(Thread A `v6` + Thread B `v2.5`)* | Both threads caught `1`-ULP BF16 GEMV-vs-GEMM tie flips (`0.0625–0.125`) during speculative verification AND showed non-trimmable recurrent caches (`ArraysCache` / `GatedDeltaNet`) corrupt output if draft steps leak into state (`rollback_leakage`). | Keep `out_norm` + `base_head` and `S_dp` strictly in **`FP32`**, snapshot exact recurrent `(S_dp, cbuf, Wreath)` states (`< 0.8 MB`) before verifying `D + 1` tokens, roll back cleanly to `t + n_accept`, and assert **`rollback_leakage_max_diff == 0.0`** + `0.0000 pp` accuracy parity. |
| **8** | **Variable-`R` Cross-Layer `AttnRes` Readout** *(Thread A `v8–v11`)* | Adding a tiny zero-gated depth-axis softmax read (`~33K` params at `D = 512`) at upper attention layers over earlier checkpoint states prevented middle reasoning traces from diluting Turn-1 problem premises. | Mount zero-gated bilinear **`CrossLayerAttnRes`** (`W_q, W_k: D -> 32` + `RMSNorm` + zero-init scalar `res_scale`, **`33.3K` / `0.033M`** params) at Coda `D1` accepting the dynamic tap list `[h_L3, h_prelude, *h_core_passes]` across any `R ∈ {1, 2, 3, 4}` (`Step-0 logit diff == 0.000000`). |
| **9** | **Revisable Pyramid Reasoning (`[L1]/[L2]/[L3]` & `[AUDIT]/[PRESERVE]/[REBUILD]/[KEEP]`)** *(Thread A)* | Compact structured revision tags slashed false reconstructions (`66.7% -> 0.0%`) and lifted premise-revision accuracy (`15% -> 85%`) while exposing distractor-resilience failure modes cleanly. | Include compact 2-turn belief-revision & distractor-keep trajectories inside `v4_corpus.py` (`40–140` think tokens) alongside Philosopher's formal traces. |
| **10** | **Hybrid `PromptLookup + Neural MTP` + `ThinkingBudgetValve`** *(Thread B `v2.4/v2.5` + Thread A `v8/v11`)* | Combining `2–4`-gram suffix lookup with `D = 2` sequential MTP achieved `1.6×–2.6×` lossless speedups on structured JSON/tool/code outputs; a deterministic thinking-budget valve eliminated runaway `<think>` loops (`0` truncations). | Support lossless `MTP (D = 2)` + optional `PromptLookup` fallback and a hard `<think>` token budget valve closing runaway traces cleanly before `<ans>`. |
| **11** | **DGM/AlphaEvolve Archive + Execution-Gated `SVF` Self-Evolution** *(Thread A `v6–v11`)* | Pairing an evolutionary lineage archive with `python3 -I` / deterministic test gating and `val_exam_v2` rollback delivered measurable out-of-sample self-improvement (`+4.17 pp` to `+16.6 pp`) with zero unvalidated weight corruption. | Implement safe archive-driven `exp14` self-evolution over bounded architectural/expert/WSP mutations with deterministic `val_exam_v2` rollback gating. |

### 2.2 Ideas Explicitly REJECTED or DEFERRED for Philosopher v4.0 (Brutal Honesty)

| Rejected / Deferred Idea | Origin | Exact Scientific / Hardware Reason to Skip on `500M` M4 Pro |
| :--- | :---: | :--- |
| **Pure VQ-VAE Next-Concept Tokenizers (NCM-VQ)** | Thread B (`v2.4`) | **Empirically falsified (`0.0%` on HumanEval/MBPP/GSM8K/MMLU).** Lossy chunk-VQ codes destroy exact syntax, arithmetic digits, and JSON keys. Keep lossless `superbpe_op_atomic_v4`. |
| **Two-Sided `BiOrtho` Subspace Projection on Warm-Started Deltas** | Thread B (`L37530`) | Zeros out the first-order tangent bundle $`U_0 V_\perp^\top \oplus U_\perp V_0^\top`$, collapsing specialist scores (`15/16 -> 6/16`). Use one-sided AlphaEdit input null-space projection instead. |
| **Naive Full-Rank Gaussian Shrink-and-Perturb** | Thread A (`v12`) | Injected uncompensated noise across $`D - r`$ orthogonal dimensions, causing a `-21.4 pp` regression on crisp math/audit tasks until replaced by denoised null-space grafting. |
| **Cross-Basis Linear `WiSE-FT` Merging Across `Muon` Generations** | Thread A (`v11`) | `Muon` Newton-Schulz orthogonalization rotates weight singular bases; linearly averaging checkpoints from distant `Muon` trajectories causes singular-value collapse. Only apply `WiSE-FT` between parent/child sharing a direct recent ancestor. |
| **MoBA / Native Sparse Attention (NSA) Block-Sparse Routing** | Thread A (`v8/v10.1`) & v3.5 brief | Even on `20K` prompts, coarse block pooling dropped `75–85%` of system constraints and was slower on Metal without custom block-sparse kernels. At Philosopher's `T <= 2048`, dense Metal Flash/SDPA on `4` Full-Attn layers is exact and fast. |
| **`2,800`-Token Marathon `<think>` Traces** | Thread A (`v12`) | Appropriate for `3B+` pretrained models; on a laptop-trained `500M` model (`T <= 512–1024`), long meandering prose amplifies drift and wastes MPS training tokens. Keep `<think>` crisp (`25–180` tokens) and offload heavy math/lookup to `<tool>`. |
| **Unconstrained `exec()` Code Self-Rewriting / 14B–34B Multi-Model Soups / Rendering Stacks** | Thread B (`v10–v12`) | `exec()` violates Philosopher's zero-`eval`/`exec` security invariant; `14B–34B` GGUF soups and 2D/3D rendering stacks are outside the scope of a clean, from-scratch `500M` PyTorch MPS scientific model. |

---

## 3. Philosopher v4.0 `500M` MoE+Wreath Architecture Specification

### 3.1 Frontier Literature Foundations (2024–2026)

1. **DeltaProduct (`Siems et al., 2025, arXiv:2502.10297`):** Generalizes Gated DeltaNet (`Yang et al., ICLR 2025, arXiv:2412.06464`) to $`n_h`$ virtual generalized Householder sub-steps per token with $`\beta_{t,j} \in (0, 2)`$, enabling negative eigenvalues, 2D planar rotations, and non-abelian group state tracking while maintaining strict spectral contraction ($`\|I - \beta k k^\top\|_2 \le 1`$).
2. **Huginn Recurrent Depth (`Geiping et al., 2025, arXiv:2502.05171`):** Splits the transformer into **Prelude** $`P`$ (unlooped input encoding), **Recurrent Core** $`C`$ (shared blocks iterated $`R`$ times with Prelude state injection), and **Coda** $`Q`$ (unlooped output projection), decoupling parameter count from test-time reasoning depth.
3. **DeepSeek-V3 Aux-Loss-Free MoE & MTP (`DeepSeek-AI, 2024, arXiv:2412.19437`; `Wang et al., 2024, arXiv:2408.15664`; `Gloeckle et al., ICML 2024, arXiv:2404.19737`):** Replaces gradient-interfering Switch load-balancing loss with non-differentiable per-expert bias updates ($`\gamma = 10^{-3} \to 0`$), widens the always-on shared expert, and trains sequential `D = 2` Multi-Token Prediction modules using the tied LM head for denser supervision and lossless self-speculative decoding.
4. **ReplaySSM State-Checkpoint Rewind (`2026` hybrid linear-RNN serving literature):** Solves speculative rollback for fixed-size linear RNN states by snapshotting compact base recurrent states and discarding rejected speculative branches without corrupting cumulative state matrices.
5. **QK-Norm + Moonlight RMS-Matched Muon (`Dehghani et al., ICML 2023, arXiv:2302.05442`; `Liu et al., 2025, arXiv:2502.16982`):** Normalizes attention queries/keys per head before RoPE and calibrates Newton-Schulz5 matrix updates by $`0.2 \sqrt{\max(r, c)}`$ so Muon matches AdamW's update RMS across all rectangular 2D/3D weight shapes and transfers learning rates from `12M` proxy → `500M`.
6. **Dynamic YaRN RoPE (`Peng et al., ICLR 2024, arXiv:2309.00071`):** Smoothly extrapolates `4` Full-Attention layers beyond `L_train` for `64–256-op` horizon tests with zero short-context distortion.
7. **Vocabulary Scaling Laws (`Tao et al., NeurIPS 2024, arXiv:2407.13623`):** Establishes how larger models and multi-domain corpora benefit from expanded vocabulary size up to the token-sparsity knee.

### 3.2 Exact `v4_500m_moe_wreath` Layer Map & Topology (`12` Unique → `16` Effective Layers)

To reconcile **Huginn recurrent depth** (`arXiv:2502.05171`) with Philosopher's falsified **`exp3` `M2b` discovery** (`-9.34 pp`, $`p = 0.0341`$ when looping Wreath layers applied $`G^2`$ double-group interference), `v4_500m_moe_wreath` enforces a **hard architectural firewall**: all three Wreath v1.2 algebraic gears live strictly inside the **unlooped Prelude (`L0–L5`)**, while the **Recurrent Semantic Core (`C0–C3`)** loops `4` pure `DeltaProduct + FullAttn` blocks `R = 2` times by default (`R ∈ {1, 2, 3, 4}` at inference), preserving an exact **`3:1` DeltaProduct-to-Attention cadence at EVERY recurrence depth `R`**!

| Stage | Unique Idx | Effective Depth (`R=2`) | Sequence Mixer | Precision (Mixer / MoE) | Loop Policy & Special Hooks |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Prelude** | `U0` | `L0` | `DeltaProduct (n_h=2)` | `BF16` GEMM / `FP32` WY / `BF16` MoE | **Strictly Unlooped (`R_p === 1`)** |
| **Prelude** | `U1` | `L1` | **`Wreath v1.2 CRT Clock (ℤ₄ × ℤ₃)`** | **`FP32` Gear** / `BF16` MoE | **Strictly Unlooped — Zero `G^2` interference** |
| **Prelude** | `U2` | `L2` | **`Wreath v1.2 Swap-Box (S₄, 2-refl)`** | **`FP32` Gear** / `BF16` MoE | **Strictly Unlooped — Zero `G^2` interference** |
| **Prelude** | `U3` | `L3` | `Full Causal Attn (QK-Norm + DynYaRN)` | `BF16` GEMM / `FP32` QK-Norm / `BF16` MoE | **Strictly Unlooped**; taps `h_L3` for `AttnRes` |
| **Prelude** | `U4` | `L4` | `DeltaProduct (n_h=2)` | `BF16` GEMM / `FP32` WY / `BF16` MoE | **Strictly Unlooped** |
| **Prelude** | `U5` | `L5` | **`Wreath v1.2 Swap-Box (S₄, 2-refl)`** | **`FP32` Gear** / `BF16` MoE | **Strictly Unlooped**; taps `h_prelude` anchor |
| *Core Adapter* | — | *entry `r=1..R`* | `HuginnInject`: $`W_{\text{inj}}[\operatorname{RMSNorm}(s^{(r-1)}); \operatorname{RMSNorm}(h_{\text{pre}})] + e_{\text{loop}}[r]`$ | `BF16` (`FP32` norms/emb) | Anchors every core iteration to Prelude state |
| **Recurrent Core** | `U6` (`C0`) | `L6` (`r=1`), `L10` (`r=2`) | `DeltaProduct (n_h=2)` | `BF16` GEMM / `FP32` WY / `BF16` MoE | **Looped `R=2`** (test-time `R ∈ {1,2,3,4}`) |
| **Recurrent Core** | `U7` (`C1`) | `L7` (`r=1`), `L11` (`r=2`) | `Full Causal Attn (QK-Norm + DynYaRN)` | `BF16` GEMM / `FP32` QK-Norm / `BF16` MoE | **Looped `R=2`**; distinct cache slot `(r, C1)`! |
| **Recurrent Core** | `U8` (`C2`) | `L8` (`r=1`), `L12` (`r=2`) | `DeltaProduct (n_h=2)` | `BF16` GEMM / `FP32` WY / `BF16` MoE | **Looped `R=2`**; distinct cache slot `(r, C2)`! |
| **Recurrent Core** | `U9` (`C3`) | `L9` (`r=1`), `L13` (`r=2`) | `DeltaProduct (n_h=2)` | `BF16` GEMM / `FP32` WY / `BF16` MoE | **Looped `R=2`**; appends `h_core^(r)` tap each pass |
| **Coda** | `U10` (`D0`) | `L14` | `DeltaProduct (n_h=2)` | `BF16` GEMM / `FP32` WY / `BF16` MoE | **Unlooped**; primary Path A / WSP v3.0 mount |
| **Coda** | `U11` (`D1`) | `L15` | `Full Causal Attn (QK-Norm + DynYaRN)` + **`CrossLayerAttnRes`** | `BF16` GEMM / `FP32` AttnRes / `BF16` MoE | **Unlooped**; zero-gated bilinear depth read over dynamic `[h_L3, h_prelude, *h_core_passes]` |
| **Heads** | — | Output | `enc_norm_f` + `out_norm` (`FP32`) + Tied `base_head` (`V=8192`) + **`MTP (D=2)`** + `probe_{a,b,c,t}` + `conf_head` + `abstain_head` | `FP32` logits / `BF16` MTP blocks | Exact `FP32` verification logits; `0.0` drift |

**Key Geometric Invariants:**
- **Exact `3:1` Hybrid Cadence for Any `R`:** `R=1` (`12L` Flash: Attn at `L3, L7, L11`), `R=2` (`16L` Standard: Attn at `L3, L7, L11, L15` — matching `v3.0`), `R=3` (`20L` Deep: Attn at `L3, L7, L11, L15, L19`), `R=4` (`24L` Ultra-Deep: Attn at `L3, L7, L11, L15, L19, L23`).
- **Huginn Entry Injection Initialization:** Initialize $`W_{\text{inj}} = [0.5 I_D,\; 0.5 I_D]`$ with $`s^{(0)} = h_{\text{prelude}}`$ and $`e_{\text{loop}}[r] = 0`$ at Step 0 so $`z^{(1)} = \operatorname{RMSNorm}(h_{\text{prelude}})`$ starts smoothly without signal attenuation or gradient vanishing, and each pass $`r`$ maintains an independent recurrent/KV cache tuple `states[(r, c)]` during cached AR decode.
- **Test-Time Depth Training Distribution (Randomized Recurrence):** During `exp12` pretraining, sample `R = 2` on `85%` of steps and `R = 1` on `15%` of steps (optional `R = 3` on `5%` in final quarter) so the model learns well-calibrated representations across variable test-time compute budgets without losing `R = 2` throughput.

### 3.3 Exact Core Component Equations & Stability Rules

#### A. DeltaProduct (`n_h = 2`) with BF16-Safe FP32 Householder Scan
Each non-Wreath linear mixer (`U0, U4, U6, U8, U9, U10`) executes $`n_h = 2`$ generalized Householder transitions per token $`t`$ via shared query $`q_t \in \mathbb{R}^{H \times d_h}`$ and two key/value/beta sub-steps $`(k_{t,j}, v_{t,j}, \beta_{t,j})_{j=1}^{2}`$:

```math
S_t = \alpha_t S_{t-1} \prod_{j=1}^{2}\!\left(I - \beta_{t,j} \hat{k}_{t,j} \hat{k}_{t,j}^\top\right)
+ \sum_{j=1}^{2} \beta_{t,j} v_{t,j} \hat{k}_{t,j}^\top \prod_{m=j+1}^{2}\!\left(I - \beta_{t,m} \hat{k}_{t,m} \hat{k}_{t,m}^\top\right), \qquad y_t = S_t \hat{q}_t
```

- **BF16 Numerical Stability Contract (MANDATORY on MPS):**
  1. Run causal depthwise `conv1d` (`kernel_size = 4`, `FP32`) strictly on the **real token sequence `T`** (with PAD token activations explicitly zeroed BEFORE `conv1d`!) *prior* to projecting `(q, k_1, k_2, v_1, v_2)` and interleaving to length `2T`.
  2. Compute $`\hat{q}_t, \hat{k}_{t,j}`$ L2-normalization strictly in **`FP32`** (`eps = 1e-6`), never in BF16 (where 7-bit mantissa rounding lets $`\|\hat{k}\|_2^2 \approx 1.015`$ and $`|1 - \beta \|\hat{k}\|_2^2| > 1`$ explode across `T >= 512`!).
  3. Parameterize $`\beta_{t,j} = 1.98 \, \sigma(z_{\beta,t,j}) \in (0, 1.98)`$ (enabling negative eigenvalues $`1 - \beta \in (-0.98, 1)`$ for reflections & 2D rotations while guaranteeing strict contraction $`\|I - \beta \hat{k}\hat{k}^\top\|_2 \le 1.0`$).
  4. Apply decay $`\alpha_t \in (0, \alpha_{\max}]`$ (`std_alpha_max = 0.45` on Prelude/lower DP to keep state tracking anchored in Wreath `L1/L2/L5`; `std_alpha_max = 0.995` on Core/Coda DP for semantic recall) ONLY on sub-step $`j = 1`$, setting $`\alpha_{t,2} \equiv 1.0`$ on sub-step $`j = 2`$.
  5. Interleave virtual steps into length-$`2T`$ tensors and run `chunk_parallel_delta_scan` with `chunk_size = 32` (`16` real tokens × `2` sub-steps), keeping BOTH the small `[B, H, 32, 32]` WY triangular solve AND the recurrent state matrix $`S_{\text{dp}}`$ strictly in **`FP32`** (`9 × 64 KB = 576 KB` for `B = 1`, preventing `64–256-op` BF16 accumulation drift!) while `qkv` and `out_proj` GEMMs run natively in **`BF16`**. Read out odd indices `y[:, 1::2]`. On PAD tokens (`pad_mask == 0`), set `alpha = 1.0, beta = 0.0` for BOTH sub-steps!

#### B. DeepSeek-V3 Aux-Loss-Free MoE (`E = 24`, `top-2`, `d_exp = 1056`, `d_shared = 384`)
Every unique layer (`U0..U11`) mounts `AuxFreeSparseSwiGLUMoE`:
- **Router (`FP32`, `weight_decay = 0.0`, orthogonal init `gain = 0.02`):**
  ```math
  s_{t,e} = \sigma\!\left(w_e^\top h_t\right), \qquad
  \mathcal{K}_t = \operatorname{TopK}\!\left(s_{t,e} + b_e,\; K = 2\right), \qquad
  g_{t,e} = \frac{s_{t,e}}{\sum_{j \in \mathcal{K}_t} s_{t,j} + 10^{-6}} \;\; (e \in \mathcal{K}_t)
  ```
- **Non-Differentiable Bias Update (Outside Autograd, Strictly Over Real Non-PAD Tokens `v_mask`):**
  ```math
  b_e \leftarrow \operatorname{clip}\!\left(b_e + \gamma \cdot \operatorname{sign}\!\left(\frac{1}{E} - f_e\right),\; -0.25,\; +0.25\right),
  \qquad \gamma = \begin{cases} 10^{-3} & \text{first } 90\% \text{ of steps} \\ 0.0 & \text{final } 10\% \text{ cooldown} \end{cases}
  ```
  Paired ONLY with DeepSeek-V3's tiny complementary sequence-wise balance check ($`\alpha_{\text{seq}} = 10^{-4}`$) and zero Switch LB loss (`moe_aux_lb_weight = 0.0`) so routing gradients never fight LM cross-entropy!
- **3× Wider Shared SwiGLU Expert (`d_shared = 384`):** Raises always-on shared capacity from `5.0%` (`d_shared = 128` in `v3.0`) to **`15.4%`** of active FFN width (`384 / (2*1056 + 384)`), absorbing common `<think>`, `<tool>`, JSON, and punctuation syntax while freeing `24` routed experts (`276` active expert pairs) for domain specialization. Keeps `shared_down` as `BF16FastWeightLinear` for seamless WSP v3.0 compatibility.
- **Zero-Drop Eval & PAD-Safe Static Training Dispatch:** Training uses static-shape fixed-capacity dispatch (`capacity_factor = 2.0`, PAD tokens masked to `0.0` before `topk` so zero PAD capacity theft occurs). Eval/decode ALWAYS uses the `exp11`-proven **zero-drop micro-chunked dispatch** (`M = 8` static chunks for `N <= 64`, 16-aligned max-load bucket for `N > 64` → exact `0.0000` drop rate across all batch sizes!).

#### C. QK-Norm + Dynamic YaRN RoPE + Moonlight RMS-Matched Muon
1. **QK-Norm (`V4CausalAttentionBlock`):** Apply per-head `nn.RMSNorm(d_head)` (`FP32` affine weight, `64` floats/attn layer) to `q` and `k` right before RoPE.
2. **Dynamic YaRN RoPE (`L_train = 512`, `rope_base = 10000.0`, `beta_fast = 16.0`, `beta_slow = 1.0`):**
   - For any sequence with $`T \le L_{\text{train}}`$: **$`s = 1.0`$, `m_scale = 1.0`** (identical to native RoPE; **`0.0000` short-context distortion**).
   - For $`T > L_{\text{train}}`$: $`s = T / L_{\text{train}}`$, compute NTK-by-parts wavelength ramp $`\gamma_i \in [0, 1]`$ strictly over the **`d_head // 2` (`16`) frequency pairs**, interpolate $`\theta'_i = (1 - \gamma_i)\theta_i / s + \gamma_i \theta_i`$, and multiply post-RoPE `q` and `k` by $`\sqrt{1/t} = 0.1 \ln(s) + 1.0`$ (guarded against double-scaling!).
3. **Moonlight RMS-Matched `BF16MuonAdamW` (`arXiv:2502.16982`):**
   - Replace `scale = sqrt(max(1.0, rows / cols))` in [scale_500m.py](../philosopher_v2/scale_500m.py#L910) with Moonlight's exact AdamW-RMS-matched formula for both 2D `[r, c]` and 3D MoE `[E, r, c]` matrices:
     ```math
     \Delta W = -\eta \cdot 0.2 \sqrt{\max(r, c)} \cdot \operatorname{NewtonSchulz5}(B_t) - \eta \lambda W
     ```
   - Enables a **single unified base learning rate** (`lr = 1.0e-3` tuned on `v4_12m_proxy` and transferred directly to `v4_500m_moe_wreath`), with `weight_decay = 0.01` on 2D/3D hidden matrices and **`weight_decay = 0.0`** on routers, norms, embeddings, Wreath gears, and biases. Retains `BF16` single-buffer Nesterov momentum + unbiased IEEE-754 stochastic rounding (`~2.86 GiB` static training RAM!).

#### D. Multi-Token Prediction (`D = 2`) & Exact Lossless Speculative Cache Rewind
1. **Architecture — Stateless SwiGLU MTP Default (`+6.36M` unique params, `0` extra vocab params, ZERO MTP KV-cache drift!):**
   For lookahead depth $`k \in \{1, 2\}`$, define sequential stateless MTP module $`\operatorname{MTP}_k`$:
   ```math
   h_t^{(0)} = h_{\text{enc}, t}, \qquad
   u_t^{(k)} = W_{\text{eh}, k} \big[\operatorname{RMSNorm}(h_t^{(k-1)});\; \operatorname{RMSNorm}(E(x_{t+k}))\big], \qquad
   h_t^{(k)} = u_t^{(k)} + \operatorname{BF16SwiGLU}_k\!\left(\operatorname{RMSNorm}(u_t^{(k)})\right)
   ```
   with `d_mtp = 1728` (`3.18M` params/depth → **`6.36M`** for `D = 2`), projecting to logits through the **shared tied `FP32` `out_norm` + `base_head`**.
   - **Why Stateless SwiGLU MTP Is Strictly Preferred Over Causal-Attn MTP:** Because $`h_t^{(0)}`$ already incorporates full sequence history from `4` Full-Attention + `9` DeltaProduct + `3` Wreath layers, a stateless residual SwiGLU `MTP_k` guarantees **100% exact train-vs-decode mathematical equivalence with ZERO extra KV caches to sync or rewind** (eliminating the causal-attn MTP cache-desync hazard!). *(Note: if a causal-attention `MTP_k` ablation is ever instantiated, it MUST prefill, step, and slice `2` additional MTP KV caches alongside the `4` backbone KV caches on every accepted token!)*
   ```math
   \mathcal{L}_{\text{pretrain}} = \mathcal{L}_{\text{NTP}} + \frac{\lambda_{\text{MTP}}}{2} \sum_{k=1}^{2} \mathcal{L}_{\text{CE}}\!\left(W_{\text{head}} \operatorname{out\_norm}(h_t^{(k)}),\; x_{t+k+1}\right), \qquad \lambda_{\text{MTP}} = 0.30
   ```
   *(Compute logits for `k = 0, 1, 2` sequentially inside the loss helper so only ONE `[B, T, V]` `FP32` tensor = `32 MB` lives in MPS VRAM at any instant!)*
2. **Exact Lossless Self-Speculative Decode & ReplaySSM-Style Cache Rewind (`0.0000 pp` Parity):**
   - At decode step $`t`$ (last committed token $`x_t`$, final hidden state $`h_t^{(0)}`$ already computed):
     1. **Draft (`2` stateless MTP steps):** Run `MTP_1(h_t^{(0)}, E(x_{t+1}^{\text{greedy}}))` → draft $`\hat{x}_{t+2}`$, then `MTP_2(h_t^{(1)}, E(\hat{x}_{t+2}))` → draft $`\hat{x}_{t+3}`$ (`< 2.5%` of backbone FLOPs, zero KV updates!).
     2. **Snapshot Recurrent States (`~0.77 MB` total for `B = 1`):** Clone ONLY the tiny fixed-size `FP32` recurrent tensors:
        - `9` eff DeltaProduct layers: `S_dp [B, 16, 32, 32]` strictly **`FP32`** (`64 KB`) + `cbuf [B, 512, 3]` (`6 KB`) = `~630 KB`,
        - `3` Wreath gears (`L1` CRT dials + `L2/L5` Swap-Box `U, S_swap, S_std`, `FP32`) = `~140 KB`,
        - `4` eff Full-Attn KV caches: save integer prefix length `kv_len_t` (**zero-copy O(1) slice rollback**!).
     3. **Parallel Target Verify (`L = 3` tokens `[x_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}]` in ONE batched forward pass!):**
        Record intermediate recurrent states at positions `p ∈ {0, 1, 2}` (`3 × 0.77 MB = 2.31 MB`), compute `FP32` verification logits $`z_0, z_1, z_2`$, and accept the longest greedy-matching prefix $`n_{\text{acc}} \in \{1, 2, 3\}`$ (`x_{t+1}` is ALWAYS accepted because it came from step `t`'s exact backbone!).
     4. **Exact Zero-Leakage Rewind:** Commit recurrent states from position `n_acc - 1` (never retain states from rejected tokens!), slice all `4` backbone KV caches cleanly to `kv_len_t + n_acc`, and emit the verified bonus token from $`\arg\max z_{n_{\text{acc}}-1}`$.
   - **Hard Verification Invariants (`exp12`):**
     - `rollback_leakage_max_diff == 0.0` (verified by comparing state tensors after a forced rejection vs. clean 1-token stepping!),
     - **`0.0000 pp` exact accuracy delta** vs. 1-token greedy decode across `fixed_exam_v1`, `tool_math_json_test`, and `internet_research_test` (auditing both `FP32` bit-exact token match and `BF16` `L = 3` GEMM vs. `L = 1` GEMV `max_bf16_ulp_gap` so any 1-ULP logit tie flip is caught and logged transparently!),
     - Target wall-clock `B = 1` MPS speedup: **`1.5×–2.3×`** on structured `<think>` / `<tool>` / JSON traces (`> 65%` token acceptance).

### 3.4 Tokenizer Decision: `V = 8192` vs. `V = 4096` (`superbpe_op_atomic_v4`)

We empirically benchmarked `superbpe_op_atomic` at `V = 4096` vs. `V = 8192` directly on this repository's formal traces, verifiable JSON tasks, AI/RSI markdown docs (`docs/*.md`, `README.md`), and multi-turn tool trajectories:

| Metric | `V = 4096` (`v3`) | **`V = 8192` (`v4` Recommended)** | Delta / Engineering Impact |
| :--- | :---: | :---: | :--- |
| `23/23` Core Formal Ops Single-Token Atomic | `100.0%` | **`100.0%`** | Zero regression on Wreath boundary atomicity |
| Lossless Roundtrip (`formal + JSON + tool`) | `100.0%` | **`100.0%`** | Bit-exact roundtrip |
| Formal `py:/story:/induce:` Compression (`B/tok` / avg len) | `3.142` / `57.9` | `3.142` / `57.9` | Identical |
| Verifiable JSON Compression (`B/tok` / avg len) | `3.850` / `126.1` | **`4.035` / `120.3`** | **`+4.8%`** tighter JSON packing |
| AI/Architecture/RSI Technical Docs (`B/tok` / avg len) | `2.578` / `556.8` *(>512!)* | **`2.865` / `500.9`** *(<512!)* | **`+11.1%`** compression — fits inside `512`-tok window! |
| Tied Embedding Params (`D = 512`, FP32) | `2.10M` (`0.42%`) | `4.19M` (`0.84%`) | Only `+2.10M` params (`+8.0 MB` disk) |
| Peak MPS Training VRAM (`B = 4, T = 256`) | `4.88 GiB` | `4.96 GiB` | Only `+0.08 GiB` (`+1.6%` VRAM) |

**Verdict & Concrete Reservation Spec (`superbpe_op_atomic_v4`):**
- **Use `V = 8192` for `v4_500m_moe_wreath`** (trained on `8M–15M` multi-domain tokens → `~975–1,830` mean tokens/vocab-entry, avoiding the `V >= 32K` tail-starvation cliff predicted by Tao et al. `arXiv:2407.13623` while recovering `+11.1%` context density on AI/RSI/tool text!). *(For tiny `12M` pure-formal ablations under `< 2M` tokens, `V = 4096` remains supported via config.)*
- **Mandatory Single-Token Tool & Control Reservations:** Preserve IDs `0..7` bit-identically (`0:PAD, 1:MASK, 2:BOS, 3:EOS, 4:<think>, 5:</think>, 6:<ans>, 7:</ans>`) and reserve **`<tool>`, `</tool>`, `<obs>`, `</obs>`** plus core tool prefixes (`calc:`, `json_check:`, `verify_trace:`, `inspect_metric:`, `search_arxiv:`, `search_openalex:`, `search_local_kb:`, `propose_upgrade:`) as **1-token atomic entries** (without reservation, BPE splits `<tool>`/`</tool>` into `2–3` tokens!).

### 3.5 Exact Parameter, Memory & Disk Budgets (`v4_500m_moe_wreath`, `v4_12m_proxy`, `v4_smoke`)

| Preset | Geometry (`U_L / Eff_L / D / H / E / K / d_exp / d_sh / V`) | Total Unique Params | Active 1-Pass / `R=2` Eff | Disk Ckpt (BF16+FP32) | Static Train RAM | Est. Peak MPS Train (`B=4, T=256`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v4_500m_moe_wreath`** *(Flagship)* | `12U -> 16Eff (6+4×2+2)`, `D=512`, `H=16`, `E=24`, `K=2`, `d_exp=1056`, `d_sh=384`, `n_h=2`, `MTP D=2`, `V=8192` | **`501.69M`** | `67.12M` / **`88.36M`** | **`974.7 MB`** (`0.952 GiB`) | `2.86 GiB` | **`4.96 GiB`** (`<= 6.5 GiB` drv, cap `<= 8.0 GiB`) |
| **`v4_12m_moe_wreath_proxy`** *(Multi-seed Ablations)* | `12U -> 16Eff (6+4×2+2)`, `D=160`, `H=8`, `E=8`, `K=2`, `d_exp=160`, `d_sh=64`, `n_h=2`, `MTP D=2`, `V=4096` or `8192` | **`~12.2M`** | `~4.4M` / `~5.6M` | `~26 MB` | `~0.10 GiB` | `~0.65 GiB` |
| **`v4_smoke`** *(CPU/CI Invariants)* | `6U -> 8Eff (3+2×2+1)`, `D=64`, `H=4`, `E=4`, `K=2`, `d_exp=48`, `d_sh=32`, `n_h=2`, `MTP D=2`, `V=512` | **`~0.48M`** | `~0.28M` / `~0.35M` | `~1.1 MB` | `< 0.02 GiB` | CPU `< 2s` |

**Exact Component Breakdown of `v4_500m_moe_wreath` (`501.69M` unique params):**
- Tied Embedding + LM Head (`8192 × 512`, FP32): **`4.19M`** (`0.84%`)
- `12` Unique Mixers (`3` Attn+QKN `3.15M` + `6` DeltaProduct `n_h=2` `9.61M` + `1` Wreath CRT `0.69M` + `2` Wreath Swap `2.21M` + Huginn `W_inj`/loop emb `0.53M` + bilinear variable-`R` `AttnRes` `0.033M`): **`16.22M`** (`3.23%`)
- `12` Unique Aux-Loss-Free MoEs (`24` routed experts × `d_exp=1056` = `467.14M` + `12` FP32 routers `0.15M` + `12` Shared SwiGLU `d_shared=384` = `7.08M`): **`474.37M`** (`94.55%`)
- Sequential Stateless `MTP (D = 2, d_mtp = 1728)` Heads (`2 × 3.18M`): **`6.36M`** (`1.27%`)
- Auxiliary Heads (`probe_{a,b,c,t}`, `conf_head`, `abstain_head`, `enc_norm_f`, `out_norm`): **`0.55M`** (`0.11%`)

---

## 4. v4.0 Training Data, Tool-Calling, Internet Research & Abstention Curriculum Spec

### 4.1 Four-Pillar Grounded Training Mixture (`philosopher_v2/v4_corpus.py`)

Directly aligned with `@corpus-tools-v4`'s modules (`tool_sandbox.py`, `research_tools.py`, `abstention_router.py`, `v4_corpus.py`), Philosopher v4.0 trains on a strictly decontaminated, zero-leakage **4-pillar curriculum** (target pretraining budget `8M–12M` tokens on `500M` M4 Pro MPS in `~4–6` hours; `~2–3M` tokens on `12M` multi-seed proxies):

| Pillar | Pretrain Share (`exp12`) | Tool/Research Post-Train (`exp13`–`exp15`) | Exact Content & Format Discipline | Zero-Leakage & Verification Rules |
| :--- | :---: | :---: | :--- | :--- |
| **P1. Formal Reasoning & Verify-Then-Abstain** | **`40%`** | `25%` *(Core replay anchor!)* | `py:`, `story:`, `induce:` (`L1–L3`, `1–12` ops, `TRAIN_FILLERS`), plus verified contradiction/abstention pairs (`UNCERTAIN`) and compact 2-turn RPR `[AUDIT]/[PRESERVE]/[REBUILD]/[KEEP]` belief-revision items. | `0%` overlap with `fixed_exam_v1`, `val_exam_v2`, `ood_induce_v2`, `UNSEEN_ADV_FILLERS`; 100% deterministic `verify_trace` pass. |
| **P2. Runtime-Only v1.0 Curated Reasoning** | **`15%`** | `10%` | Loaded strictly at runtime via `--curated-dir` / `PHILOSOPHER_CURATED_DIR` (gracefully optional; NEVER committed to repo!). Supplies natural reasoning syntax, JSON formatting, and multi-step explanations. | Strictly `curated.all_train` only; `0%` exact/Jaccard `>= 0.70` overlap with `verifiable_test` / `ai_think_test`. |
| **P3. Grounded AI, Architecture, RSI & WSP Knowledge** | **`20%`** | `20%` | Concept Q&A, math derivations, and architecture trade-off synthesis built from repo `docs/*.md`, `LAB_NOTEBOOK.md`, `learning/*.md`, and real offline-indexed public arXiv/OpenAlex abstracts (MoE, DeltaNet/DeltaProduct, Wreath, Titans/O-LoRA, AlphaEdit/SVF/Text-to-LoRA, Huginn, MTP, Search-R1, DGM, AlphaEvolve, Model Collapse). Formatted strictly as `<think>...</think> <ans>...</ans>`. | Paraphrased train/eval split strictly disjoint by topic template, paper IDs, and 8-gram overlap (`0` shared eval questions with `ai_knowledge_qa_test`). |
| **P4. Multi-Turn `<tool>` Arithmetic, JSON & Autonomous Research Trajectories** | **`25%`** | **`45%`** | Interleaved `<think> ... </think> <tool> name: args </tool> <obs> ... </obs> <think> ... </think> <ans> ... </ans>` across: (a) `calc:` + `json_check:` multi-digit math/ratios/tables, (b) `search_arxiv:` / `search_openalex:` / `search_local_kb:` / `inspect_metric:` → grounded `propose_upgrade:` JSON specs with rollback guards, (c) **negative/abstain tool cases** (missing source, contradictory premise, uncomputable query → `UNCERTAIN`!). | **Search-R1 Token Masking (`arXiv:2503.09516`):** `loss_mask = 0.0` on ALL prompt and `<obs>...</obs>` tokens; `loss_mask = 1.0` on ALL `<think>`, `</think>`, `<tool>`, `</tool>`, `<ans>`, `</ans>` tokens! Disjoint arithmetic operands, entity IDs, paper queries, and schemas vs. `tool_math_json_test` & `internet_research_test`. |

### 4.2 Small-Model (`500M`) Tool-Calling & Autonomous Research Engineering Rules

Primary literature (**Toolformer** `arXiv:2302.04761`, **ToRA** `arXiv:2309.17452`, **ReAct** `arXiv:2210.03629`, **Search-R1** `arXiv:2503.09516`, **DeepResearcher** `arXiv:2504.03160`) plus our own `exp9` findings show why small (`300M–1B`) models fail at tool calling unless four design rules are enforced:
1. **Atomic Low-Entropy Syntax:** Reserve `<tool>`, `</tool>`, `<obs>`, `</obs>` and canonical tool names (`calc:`, `json_check:`, `search_arxiv:`, `search_openalex:`, `search_local_kb:`, `inspect_metric:`, `propose_upgrade:`) as **single tokens** in `superbpe_op_atomic_v4` and keep argument syntax ultra-regular (`name: args` or compact key-sorted JSON). Never ask a `500M` model to navigate deeply nested OpenAI XML/JSON tool schemas!
2. **Retrieved-Token Loss Masking (Search-R1):** Masking `<obs>...</obs>` (`loss_mask = 0.0`) prevents noisy external API excerpts from corrupting the model's language prior and eliminates gradient variance spikes during multi-turn SFT & RLVR.
3. **AST-Safe & SSRF-Safe Deterministic Harness (`tool_sandbox.py` & `research_tools.py`):**
   - Zero `eval()`, zero `exec()`, zero `compile()`, zero `subprocess`, zero dynamic `__import__`.
   - Strict exponent/iteration bounds (`calc:`), strict path-jail inside `results/` (`inspect_metric:`) and repo docs (`search_local_kb:`), strict HTTPS domain allowlist + private/loopback/link-local IP blocking (`fetch_url:`).
   - **Anti-Hallucination Citation Guard (`propose_upgrade:`):** Every source ID in `evidence_sources` MUST appear verbatim in the current session's `<obs>` history; fabricated arXiv IDs or DOIs are deterministically rejected with an error observation so RLVR/SFT directly penalizes hallucinated citations!
4. **Calibrated Tool-vs-Mental Boundary + Negative Cases:** Include `15–20%` negative/unnecessary-tool and unsolvable-premise trajectories so the model learns *when NOT to call a tool* and *when to abstain (`UNCERTAIN`)* instead of blindly spamming `<tool>` calls (directly mitigating Search-R1's documented over-search/under-search pathology!).

### 4.3 Unified 3-Stage Cascaded Abstention Router (`philosopher_v2/abstention_router.py`)

Targets `exp10`'s exact remaining gap (`O3_symbolic_only`: `0.974` AUROC and `1.0%–1.67%` contradiction hallucination, but `29.3%–33.3%` false-abstention tax on `TrueAssertSpec` when the model's own single-pass `<think>` slips on a variable):
- **Stage 1 (Zero-Cost `O3` Hard Prompt Axioms):** Immediately emit `UNCERTAIN` on prompt-intrinsic impossibilities (e.g., `induce:` duplicate-input conflict $`f(x) = y_1 \neq y_2`$, dual conflicting `assert` on the same variable). **`0.0%` false positives on valid `TrueAssertSpec`.**
- **Stage 2 (Single Greedy Pass + `Native` + `U2` + `O3` Soft Assert Check):** Emit answer immediately if `Native` does not abstain, `U2` confidence exceeds high threshold $`\tau_{\text{hi}}`$, and `O3` finds zero `pred_state != asserted_val` conflict. Escalate ONLY the borderline `~10–20%` band (`pred_assert_conflict` OR $`\tau_{\text{lo}} \le p_{\text{U2}} \le \tau_{\text{hi}}`$) to Stage 3.
- **Stage 3 (Conditional `U3` `K = 4` Process-Verified Majority Escalation):** Sample `K = 4` traces (optionally tool-verified for arithmetic) ONLY on escalated items. If a process-consistent majority trace satisfies the prompt's `assert`, rescue and return that verified answer (slashing `TrueAssertSpec` false abstentions from `~30% -> < 12%`!); if all consistent traces violate `assert` or consensus collapses, abstain cleanly (holding contradiction hallucination `< 2.0%` at `< 1.4×` average compute!).

---

## 5. Experimental Matrix (`exp12`–`exp15`) & Brutally Honest Falsification Bars

Every experiment enforces: (1) **Pre-MPS CPU Invariant Gate** audited independently by `@qa-v4` (exact param counts, `0` dead params including all `24/24` experts/layer, `0` PAD capacity theft, `0` leakage, `0` PII, static MPSGraph bucketing, safe disk budget), (2) **Multi-Seed Statistical Rigor** (`3` seeds on `12M` controlled ablations with paired two-sided `t`-tests via `scipy.stats`, plus full `500M` flagship validation), and (3) **Post-MPS Disk Reload Verification** (`weights_only=True`, exact `0.0000 pp` reload parity).

### 5.1 Experiment Matrix Summary

| Exp | Title & Primary Hypothesis | Arms / Controls | Hard Falsification & Success Bars | Disk / MPS Cap |
| :-: | :--- | :--- | :--- | :---: |
| **`exp12`** | **`v4.0` `500M` MoE+Wreath Core Pretraining, Huginn Depth & Lossless `MTP (D=2)`** | **Part 12A (`12M`, 3 seeds):** `A0_v3_baseline` vs. `A1_auxfree_qk_moonlight` vs. `A2_plus_deltaproduct_nh2` vs. `A3_full_v4_huginn_mtp_yarn` (plus `A3_bad_loop_wreath` negative control verifying `L0–L5` unlooped necessity!).<br>**Part 12B (`500M` Flagship):** `v4_500m_moe_wreath` (`501.69M`, `V=8192`, `8M–12M` tokens, `R=2`) evaluated at `R ∈ {1, 2, 3}` + `MTP (D=2)` self-speculative decode benchmark. | 1. **Zero Dead Experts (`0/288`)**, `load_cv <= 0.20`, Wreath gears locked (`crt_valley < 0.05`, `swap_neg == 0.0`).<br>2. **`0.0000 pp` exact greedy parity** between `MTP (D=2)` speculative decode and 1-token greedy decode + **`rollback_leakage_max_diff == 0.0`** + wall-clock speedup **`>= 1.35×`** on structured outputs.<br>3. `A3_full_v4` beats `A0_v3` on `avg_L1_L3` + `32–64-op` (`p < 0.05`, `3/3` seeds); `v4_500m` beats `v3_500m` zero-drop (`55.92%` `L1–L3`, `18–22%` `16-op`, `6–8%` `32-op`, `0%` `64-op`) AND beats `v3` on `ai_knowledge_qa_test`! | `<= 2.2 GiB` disk / `<= 7.5 GiB` MPS VRAM |
| **`exp13`** | **AST-Safe Tool-Calling (`<tool>`/`<obs>`) & Unified 3-Stage Cascaded Abstention** | **Part 13A (Tool Lift — `12M` 3-seed + `500M`):** `T0_mental_only` vs. `T1_tool_sft_no_obs_mask` *(ablation)* vs. `T2_tool_sft_search_r1_masked_dft` vs. `T3_tool_plus_rlvr`.<br>**Part 13B (Cascaded Abstention):** `O3_symbolic_only` vs. `Native_only` vs. `U2_only` vs. **`Cascaded_O3_Native_U2_CondU3`**. | 1. **Zero Security Leaks:** `100%` AST sandbox tests pass (blocks `eval`, `exec`, `open`, `__import__`, `10**10**10`, `../`).<br>2. **Tool Lift:** `T2/T3` beats `T0_mental_only` on held-out `tool_math_json_test` by **`>= +25 pp`** (`p < 0.01`, `3/3` seeds) AND breaks `verifiable_clean_v3` `0.00%` ceiling via verified `calc:`/`json_check:` calls without harming `fixed_exam_v1` (`drop <= 1.5 pp`).<br>3. **Abstention Rescue:** Cascaded router cuts `TrueAssertSpec` false abstentions by **`>= 15 pp`** relative to `O3_symbolic_only` while keeping contradiction hallucination **`<= 2.5%`** and mean rollout factor `<= 1.45×`. | `<= 1.4 GiB` disk / `<= 7.5 GiB` MPS VRAM |
| **`exp14`** | **Safe Zero-Shock Architecture Growth, WSP v3.0 (`AlphaEdit + SVF`) & DGM Archive Evolution** | **Part 14A (Zero-Shock Expansion — `12M` 3-seed + `500M`):** `G0_fixed_parent` vs. `G1_naive_random_expand` vs. **`G2_zero_shock_expert_split_and_plastic`** (`+4` experts/layer with exact zero-init `exp_w3`, Step-0 logit diff `== 0.000000`).<br>**Part 14B (WSP v3.0 — `12M` 3-seed + `500M`):** `W0_no_edit` vs. `W1_wsp_v2_unprojected` vs. `W2_biortho_control` *(negative control)* vs. **`W3_wsp_v3_alphaedit_svf`** (`P_perp` input null-space + SVF singular-value gains) + `B_random_diag` & `B_shuffled_delta` controls.<br>**Part 14C (DGM Empirical Archive):** `3`-generation bounded archive mutation (`mutation_space = {expert_growth, wsp_svf_patch, plastic_rank, lr_schedule}`) gated strictly on `val_exam_v2` rollback vs. `DGM_no_rollback_control`. | 1. **Exact Zero-Shock Identity:** `G2` Step-0 max logit diff **`== 0.000000`** (`0.0000 pp` accuracy shift) vs. `G1` shock; post-adaptation `G2` beats `G0` on new OOD/tool skill while keeping `fixed_exam_v1` forgetting `<= 1.0 pp`.<br>2. **WSP v3.0 Causal Specificity:** `W3_wsp_v3_alphaedit_svf` beats `B_random_diag` AND `B_shuffled_delta` (`p < 0.05`), shows strictly lower keep-set forgetting than `W1` (`exp8` `-1.46 pp`), and beats two-sided `W2_biortho_control` on specialist retention!<br>3. **DGM Safety:** Rollback-gated archive strictly improves or holds held-out test metrics across generations while `DGM_no_rollback_control` exposes unguarded drift. | `<= 1.4 GiB` disk / `<= 7.5 GiB` MPS VRAM |
| **`exp15`** | **Autonomous Grounded Internet Research & Continual Memory Integration (`Path A + Research Tools`)** | **Part 15A (Grounded Research Bench — offline deterministic + live arXiv/OpenAlex smoke):** `R0_parametric_no_tools` vs. `R1_unverified_search_no_cite_guard` vs. **`R2_grounded_search_cite_guard_propose`** on held-out `internet_research_test` & `ai_knowledge_qa_test`.<br>**Part 15B (Continual Learning of Discovered Literature — 3 seeds):** Feed verified research `<obs>` findings into `WakeSleepMemoryEngine` (`Titans + PlasticMoELoRA` mounted on `D0–D1` strictly above Wreath `L0–L5`!) vs. `M0_frozen` & `M5_poison_control`. | 1. **Zero Citation Hallucination Acceptance:** `100.0%` of fabricated paper IDs blocked by `propose_upgrade`; SSRF unit suite `100%` pass; live `search_arxiv` & `search_openalex` verified end-to-end.<br>2. **Research Quality Lift:** `R2` beats `R0` on `internet_research_test` grounded-citation & valid-proposal accuracy (`p < 0.01`, `3/3` seeds) with `>= 80%` valid tool-call syntax.<br>3. **Cross-Session Retention:** Newly learned paper insights persist across `memory_state.pt` reload (`0.0000 pp` reload parity, `0.0` base weight drift) and lift post-session `ai_knowledge_qa_test` recall while blocking `100%` contradictory/unverified poison. | `<= 1.0 GiB` disk / `<= 6.5 GiB` MPS VRAM |

### 5.2 Brutally Honest Capability Ceiling: What a Laptop-Trained `500M` Model CAN vs. CANNOT Achieve

To preserve Philosopher's scientific integrity, all `exp12`–`exp15` reports MUST uphold this explicit boundary:

| Capability Axis | **REALISTIC & ACHIEVABLE** on M4 Pro `500M` (`8M–15M` tok) | **UNREALISTIC / IMPOSSIBLE** Without `10B+`-Token Pretraining or External Warm-Start |
| :--- | :--- | :--- |
| **Formal & Symbolic State Tracking (`py:/story:/induce:`)** | High mastery (`L1–L3 > 65–80%`), strong `16–64-op` extrapolation via `Wreath v1.2 + DeltaProduct (n_h=2) + Dynamic YaRN`, exact `0.0000 pp` MTP speedup (`1.5×–2.3×`). | Arbitrary open-ended theorem proving or unseen NP-hard synthesis without external solver tools. |
| **Multi-Digit Math & Structured JSON (`verifiable_clean_v3`, `tool_math_json_test`)** | **High accuracy when assisted by `<tool> calc:` / `json_check:`**, converting mental arithmetic/rounding misses into deterministic passes! | High **unassisted** mental multi-digit floating-point division or zero-shot comprehension of arbitrary novel English prose phrasing (`Chinchilla` requires `~10B` English tokens = `~224` laptop-days at `516 tok/s`; solving Unsolved #4 *unassisted* still requires MOHAWK/LoLCATs English backbone warm-start!). |
| **Autonomous Literature Research (`internet_research_test`)** | Reliable structured `<tool> search_arxiv` / `search_openalex` / `search_local_kb` query formulation on AI/RSI/architecture topics, faithful extraction of real paper IDs/metrics from `<obs>`, and schema-valid `propose_upgrade` JSON with anti-hallucination citation enforcement. | Open-domain web journalism synthesis, reading raw 40-page LaTeX PDFs end-to-end, or discovering genuinely novel publishable ML theorems autonomously. |
| **Self-Evolution & Weight-Space Editing (`exp14`)** | Measurable, statistically significant gains from bounded, archive-gated mutations (`zero-shock +4 experts`, `AlphaEdit + SVF` WSP v3.0 patches, Path A `Titans + PlasticMoELoRA` Wake-Sleep) with `0.0` unverified base drift and automatic `val_exam_v2` rollback. | Unbounded recursive intelligence explosion or safely rewriting its own PyTorch/Metal kernel codebase from scratch without human/harness engineering. |

---

## 6. Primary Literature References (2022–2026)

1. **Chen, T., Goodfellow, I., & Shlens, J. (2016).** *Net2Net: Accelerating Learning via Knowledge Transfer.* ICLR 2016 (`arXiv:1511.05641`).
2. **Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023).** *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023 (`arXiv:2210.03629`).
3. **Gao, L., et al. (2023).** *PAL: Program-aided Language Models.* ICML 2023 (`arXiv:2211.10435`).
4. **Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023).** *Toolformer: Language Models Can Teach Themselves to Use Tools.* NeurIPS 2023 (`arXiv:2302.04761`).
5. **Dehghani, M., et al. (2023).** *Scaling Vision Transformers to 22 Billion Parameters (QK-Norm).* ICML 2023 (`arXiv:2302.05442`).
6. **Chen, W., Zhou, Y., Du, N., et al. (2023).** *Lifelong Language Pretraining with Distribution-Specialized Experts (`Lifelong-MoE`).* ICML 2023 (`arXiv:2305.12281`).
7. **Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2024).** *YaRN: Efficient Context Window Extension of Large Language Models.* ICLR 2024 (`arXiv:2309.00071`).
8. **Gou, Z., et al. (2024).** *ToRA: A Tool-Integrated Reasoning Agent for Mathematical Problem Solving.* ICLR 2024 (`arXiv:2309.17452`).
9. **Wang, X., et al. (2023).** *Orthogonal Subspace Learning for Language Model Continual Learning (`O-LoRA`).* Findings of EMNLP 2023 (`arXiv:2310.14152`).
10. **Wu, C., Gan, Y., Ge, Y., Lu, Z., Wang, J., Feng, Y., Shan, Y., & Luo, P. (2024).** *LLaMA Pro: Progressive LLaMA with Block Expansion.* ACL 2024 (`arXiv:2401.02415`).
11. **Liang, Y.-S., & Li, W.-J. (2024).** *InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning.* CVPR 2024 (`arXiv:2404.00228`).
12. **Gerstgrasser, M., et al. (2024).** *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data.* COLM 2024 (`arXiv:2404.01413`).
13. **Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024).** *Better & Faster Large Language Models via Multi-token Prediction.* ICML 2024 (`arXiv:2404.19737`).
14. **Tao, C., Liu, Q., Dou, L., Muennighoff, N., Wan, Z., Luo, P., Lin, M., & Wong, N. (2024).** *Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies.* NeurIPS 2024 (`arXiv:2407.13623`).
15. **Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024).** *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.* (`arXiv:2408.15664`).
16. **Fang, J., Jiang, H., Wang, K., Ma, Y., Wang, X., He, X., & Chua, T.-S. (2025).** *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models.* ICLR 2025 Outstanding Paper (`arXiv:2410.02355`).
17. **Xie, Y., et al. (2024).** *MoE-Pruner: Pruning Mixture-of-Experts Large Language Model Using the Hints from Its Router.* (`arXiv:2410.12013`).
18. **Yang, S., Kautz, J., & Hatamizadeh, A. (2025).** *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025 (`arXiv:2412.06464`).
19. **DeepSeek-AI (2024).** *DeepSeek-V3 Technical Report.* (`arXiv:2412.19437`).
20. **Behrouz, A., Zhong, P., & Mirrokni, V. (2025).** *Titans: Learning to Memorize at Test Time.* (`arXiv:2501.00663`).
21. **Sun, Q., Cetin, E., & Tang, Y. (2025).** *Transformer-Squared: Self-adaptive LLMs (`SVF`).* (`arXiv:2501.06252`).
22. **Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025).** *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (`Huginn`).* (`arXiv:2502.05171`).
23. **Siems, J., Carstensen, T., Zela, A., Hutter, F., Pontil, M., & Grazzi, R. (2025).** *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products.* (`arXiv:2502.10297`).
24. **Liu, J., Su, J., Yao, X., et al. (2025).** *Muon is Scalable for LLM Training (`Moonlight`).* (`arXiv:2502.16982`).
25. **Jin, B., Zeng, H., Yue, Z., Yoon, J., Arik, S., Wang, D., Zamani, H., & Han, J. (2025).** *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.* (`arXiv:2503.09516`).
26. **Zheng, Y., et al. (2025).** *DeepResearcher: Scaling Deep Research via Reinforcement Learning in Real-world Environments.* (`arXiv:2504.03160`).
27. **Zhang, J., Hu, S., Lu, C., Lange, R., & Clune, J. (2025).** *Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents (`DGM`).* (`arXiv:2505.22954`).
28. **Charakorn, R., Cetin, E., Tang, Y., & Lange, R. T. (2025).** *Text-to-LoRA: Instant Transformer Adaption.* ICML 2025 (`arXiv:2506.06105`).
29. **Novikov, A., et al. / Google DeepMind (2025).** *AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery.* (`arXiv:2506.13131`).
30. **Zweiger, A., Pari, J., Guo, H., Akyürek, E., Kim, Y., & Agrawal, P. (2025).** *Self-Adapting Language Models (`SEAL`).* (`arXiv:2506.10943`).
31. **Wu, Y., et al. (2025).** *On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification (`Dynamic Fine-Tuning / DFT`).* (`arXiv:2508.05629`).
32. **Sakana AI (2026).** *Doc-to-LoRA: Learning to Instantly Internalize Contexts.* (`arXiv:2602.15902`).
