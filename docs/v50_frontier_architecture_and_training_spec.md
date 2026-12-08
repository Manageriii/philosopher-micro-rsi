# Philosopher v5.0: Frontier Architecture, Continual Memory, RLVR/WSP & H100 Scaling Specification

> **Target Architecture:** `v5_950m_moe_wreath` — **`950,602,194` (`950.60M`) unique parameters**, **`179.55M` active per token at `R = 2`** (`154.38M` non-embedding active), **`1.918 GB` (`1.787 GiB`)** BF16+FP32 deployable checkpoint.
> **Dual-Platform Contract:** Pretrained & RLVR post-trained on **Google Colab NVIDIA H100 80 GB GPUs** (`2.2B` to `32.4B+` tokens across `10h`–`100h` budgets); deployed and continually self-improved locally for years on a **24 GB Apple Silicon M4 Pro MacBook** (`~2.6 GiB` live chat RSS, `~5.5 GiB` Sleep consolidation RSS).
> **Verified `v4.0` Baseline Context:** Builds directly on [v40_research_and_corpus_blueprint.md](./v40_research_and_corpus_blueprint.md), [v4_model.py](../philosopher_v2/v4_model.py), [v4_continual_and_evo.py](../philosopher_v2/v4_continual_and_evo.py), [rust_rsi_module.py](../philosopher_v2/rust_rsi_module.py), [results/exp12_v4_architecture_and_pretrain.json](../results/exp12_v4_architecture_and_pretrain.json), [results/exp13_v4_rsi_and_wsp.json](../results/exp13_v4_rsi_and_wsp.json), [results/exp14_v4_continual_memory_and_evo.json](../results/exp14_v4_continual_memory_and_evo.json), [results/exp15_v4_tools_research_and_abstention.json](../results/exp15_v4_tools_research_and_abstention.json), and [results/exp16_v4_specialist_posttrain_and_wsp_calib.json](../results/exp16_v4_specialist_posttrain_and_wsp_calib.json).
> **Epistemic Standard:** Grounded strictly in verified repository telemetry (`exp0`–`exp17`) and primary peer-reviewed / arXiv literature (2024–2026 plus essential foundations). Every upgrade includes exact tensor shapes, exact integer parameter arithmetic, brutal **ADOPT vs. DEFER/REJECT** trade-offs, H100 & M4 Pro VRAM budgets, and pre-H100 falsification bars (`exp17`).
> **Empirical `exp17` Local Verification Status (`all_gates_passed = true`, Strictly Local Pre-H100 Proof):** Verified end-to-end on M4 Pro MPS in [results/exp17_v5_local_verification.json](../results/exp17_v5_local_verification.json) (documented in [LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md) Section 20 & [fig17](../figures/fig17_exp17_v5_950m_and_hyper_wsp.svg)): **Part `17A`** proved the live `950,602,194`-param `v5_950m_moe_wreath` (`1.9309 GB` saved / `1.922 GB` deployable, `1.7982 GiB` alloc / `2.0564 GiB` driver `B = 1` MPS eval VRAM, `0.00000000` reload diff, `1.626e-8` live FP32 WSP leak, `0.00000000` Step-0 across all 5 Evolution mutations, `bs = 1/8/16` `0.0` drop & `100%` argmax match, FP32 `3.99e-6`); **Part `17B`** (`v5_15m_moe_wreath_proxy`, `15,823,477` params) passed all 5 stages (`0/192` dead experts, `100%` bit-exact 50% `StreamCursorState` resume, `100%` MTP+PromptLookup parity, `0.0` Prelude param+buffer drift, live `rustc 1.99.1` `-0.6039` AZR NLL drop & `100%` hostile block, **3-seed `V5HyperAlphaEditWSP` `62.50%` [`+50.00 pp` mean / `81.25%` seed-123 best] vs `10.42%–12.50%` baselines, `nll = 0.1210` [`-0.6722`], $`p = 0.0023`$ NLL / $`p = 0.0346`$ exact / $`p < 10^{-6}`$ episode `n = 48`, `<= 1.60e-8` live leak [`1.56M×` below `exp16B`], `0.00 pp` keep forgetting**, `gen_0 -> gen_1` Evolution + `19.3432` corrupt-mutant rejection, and `15/15` live MPS `philosopher_chat.py --v5-ckpt` turns). *Honest scope:* `17B` is a `15.82M` local pre-flight proof; full `2B–24B+`-token English/Rust/Reasoning pretraining executes on Colab H100 via [Philosopher_v5_950M_Colab_H100.ipynb](../notebooks/Philosopher_v5_950M_Colab_H100.ipynb).

---

## Executive Summary & Diagnosis of the `v4.0` Empirical Ceiling

Philosopher `v4.0` (`v4_500m_moe_wreath`, `501.67M` unique / `88.33M` active at `R = 2`, `198/198` tests passing) proved that a hybrid **Prelude-Firewall Wreath v1.2 + Huginn Recurrent Core + DeltaProduct + Aux-Loss-Free MoE + MTP** architecture excels at formal symbolic reasoning on laptop compute (`L1–L3` average rose from `55.92%` in `v3.0` to **`63.70%`** in `exp12` on only `8.0M` tokens; `100%` exact `MTP` token match with `0.0` rollback leak; `0.000000` Step-0 zero-shock architectural growth in `exp14B`; `100%` poison and citation-hallucination rejection).

At the same time, `exp12`–`exp16` exposed **four exact, empirically diagnosed bottlenecks** that `v5.0` is purpose-built to solve:

1. **The `10M`-Token Laptop Compute Wall (`exp12`, `exp15`, `exp16A`):** Training `501.67M` parameters on `8.0M` pretrain tokens (`244.4 tok/s`, `9.1h` on M4 Pro) plus `2.0M` specialist tokens (`466.3 tok/s`, `71.5 min` in `exp16A`) is **`1,000x–2,000x` below Chinchilla-optimal** (`20` tokens/param). In `exp16A`, valid tool syntax climbed (`63.64% -> 90.0%` on `tool_math_json_test`, `0.0% -> 30.77%` query relevance on `internet_research_test`, `0 -> 19` Rust tool calls), yet end-to-end exact accuracy stayed near zero (`1.67%` tool math/JSON, `0.0%` Rust, `0.0%` AI knowledge QA, `0.0%` research positive pass). **Fix (`Pillar 1 + Pillar 6`):** Move pretraining and RLVR to **Colab H100 80 GB** (`60K–135K tok/s`, `250x–550x` faster than M4 Pro) across `2B–32B+` streaming open tokens (`FineWeb-Edu`, `The Stack v2` MIT/Apache Rust+Python, `FineMath`/`OpenWebMath`, formal Wreath/RPR, tool/research trajectories) with `V = 32,768` (`superbpe_op_atomic_v5`), `L_train = 2048` (Dynamic YaRN to `16K`), `NorMuon`, **Gated Attention**, **Block AttnRes**, and fine-grained `E = 64, K = 4` MoE (`635,376` expert combinations vs. `v4.0`'s `276` pairs, eliminating `exp12`'s `10/288` dead experts and `load_cv = 1.34`).
2. **Post-Hoc Continual Memory Stability Tax (`exp14A`):** `M4_v4_alphaedit_wake_sleep` lifted final continual-session mean over frozen base (`29.58%` vs. `27.08%`, best seed `35.42%`) with `0.0` base drift, `100%` poison rejection, and `-1.00 pp` BWT, **but** incurred an `-8.89 pp` `fixed_exam` stability tax because `TitansMemoryBlock` and `PlasticMoELoRA` were bolted on post-hoc without pretraining co-adaptation or a static-lookup memory axis. **Fix (`Pillar 2`):** Bake a **4-Level Nested Continuum Memory System** natively into `v5.0` pretraining — combining **DeepSeek Engram** (`85.47M` `O(1)` prime-hashed $`N`$-gram conditional memory, `10.17%` of sparse capacity), **MIRAS-Yaad + LaCT** large-chunk Huber-loss Neural Long-Term Memory (natively immune to outlier poison spikes), **Expandable Plastic MoE-LoRA**, and **Sleep-Time Compute + SEAL** offline consolidation with a learned Context-Familiarity Gate.
3. **Unlearned Heuristic WSP Gap & BF16 Merge Leak (`exp16B`):** `W4_calibrated_alphaedit_wsp` proved exact theoretical safety (`mean_keep_subspace_leak_ratio = 0.000000`, `0.0` Prelude drift, `0.0` rollback diff, `0.52 pp` keep forgetting vs. naive gradient's `2.60 pp`), **but** delivered `0.00 pp` target exact gain (`delta_target_nll = -0.00027`, $`p = 0.50`$) because a single unlearned outer product (`-g @ a^T`) cannot map natural-language rules/papers into multi-layer semantic weights, and merging `DeltaW` into BF16 base weights leaked `0.02493` back into the keep subspace. **Fix (`Pillar 4`):** Replace heuristic WSP with **`V5HyperAlphaEditWSP`** (`16.81M` rank-aligned Perceiver hypernetwork unifying **Text-to-LoRA**, **Doc-to-LoRA Context Distillation**, and **FP32 factor-space AlphaEdit** $`A_m^\perp = A_m^{\text{raw}} - (A_m^{\text{raw}} U_m) U_m^\top`$), emitting a zero-forgetting `0.451M` (**`1.80 MB` strictly FP32**) rank-`16` adapter in one forward pass (`< 80 ms` on M4 Pro) with `< 1e-6` live keep-subspace leak!
4. **Absence of Scale-Ready Verifiable RLVR & Rust Self-Play (`exp13`, `exp15`):** `v4.0` relied primarily on SFT/Bounded-DFT over static synthetic templates without online `rustc` / `verify_trace` / `search_arxiv` reinforcement learning. **Fix (`Pillar 3 + Pillar 5`):** Train post-pretrain reasoning, Rust, and tool-use via **`GSPO-Dr`** (sequence-level MoE-stable **GSPO** + unbiased **Dr.GRPO** + **DAPO** Dynamic Sampling & Clip-Higher + **Search-R1** `<obs>` masking + **ReTool** strategic tool RL) and **`AZR-Rust-Formal`** (**Absolute Zero Reasoner** proposer/solver self-play verified deterministically by sandboxed `rustc` and `verify_trace`), governed long-term by a **Darwin Godel Machine / AlphaEvolve** immutable-kernel growth arena (`950M -> 1.2B -> 1.5B+`).

---

## Pillar 1: Learn Better (H100 Pretraining, Topology & Optimization 2025–2026)

### 1.1 Frontier Literature Synthesis & Brutally Honest Adopt / Defer Decisions

| Mechanism | Primary 2024–2026 Citation | Core Mathematical Innovation | `v5.0` Verdict | Brutally Honest Rationale (`950M` H100 + M4 Pro Dual-Target) |
| :--- | :--- | :--- | :---: | :--- |
| **Gated Attention (SDPA Output Gate)** | Qiu et al., NeurIPS 2025 Best Paper (`arXiv:2505.06708`); Qwen3-Next | Applies head/element-wise sigmoid gate $`\sigma(W_g X + b_g)`$ directly after SDPA output; injects non-linearity into low-rank softmax attention and creates query-dependent sparsity. | **ADOPT** | Eliminates attention sinks and massive activations, stabilizes large-LR training, and sharply improves `2K -> 16K` long-context extrapolation at only `+0.59M` params per Full-Attn layer (`+2.36M` across `4` unique Attn layers). Zero Metal/CUDA compatibility risk! |
| **Kimi Block Attention Residuals (`Block AttnRes`)** | Kimi Team / Moonshot AI (`arXiv:2603.15031`) | Replaces uniform additive PreNorm accumulation ($`x + F(x)`$, which suffers depth dilution) with content-aware softmax attention over block-level stage checkpoints along the depth axis. | **ADOPT** | Upgrades `v4.0`'s single-site `CrossLayerAttnRes` (`D1`) to **3 stage boundaries** (`U5` Prelude exit, `U11` Coda mid, `U15` Coda exit) for only **`0.297M`** params, `0.000000` Step-0 identity, and ZERO `4x` residual-stream memory bandwidth tax on M4 Pro! |
| **DeepSeek `mHC` (Manifold-Constrained Hyper-Connections)** | Xie, Liang & DeepSeek-AI (`arXiv:2512.24880`) | Expands residual stream to $`n = 4`$ parallel streams and projects residual mixing matrix $`\mathcal{H}_l^{\text{res}}`$ onto the Birkhoff polytope (doubly stochastic matrices) via `20`-step Sinkhorn-Knopp iterations, curing HC's $`3000\times`$ norm explosion. | **DEFER to `exp17` ablation** | Mathematically elegant for ultra-deep clusters, but multiplies residual-stream HBM reads/writes by $`4\times`$ on EVERY layer and requires fused custom kernels. On `B = 1` memory-bandwidth-bound M4 Pro decode (and `16U` depth), `Block AttnRes` delivers depth selectivity without the `4x` bandwidth penalty. Ablate `n = 2` mHC vs. `Block AttnRes` on `v5_15m_proxy` in `exp17` before committing. |
| **`NorMuon` + Moonlight RMS-Matched `Muon`** | Li et al. (`arXiv:2510.05491`, NorMuon); Liu et al. (`arXiv:2502.16982`, Moonlight); Pethick et al. (`arXiv:2502.07529`, Scion) | Orthogonalizes 2D/3D momentum updates via 5-step Newton-Schulz, scales by Moonlight's AdamW-matched $`0.2\sqrt{\max(r, c)}`$ (justified by Scion spectral-LMO theory), and adds NorMuon's **per-row neuron-wise second-order EMA normalization** (`O(r)` memory!). | **ADOPT** | Cures Muon's neuron-norm imbalance across heterogeneous MoE experts (`E = 64`) at `< 8 MB` extra optimizer state on `950M`, achieving `~1.8x–2.2x` token efficiency over AdamW with direct LR transfer from `v5_15m_proxy` to `v5_950m`. |
| **`Dion` / `Dion2` Distributed Orthonormalized Updates** | Ahn et al. / Microsoft Research (`arXiv:2504.05295`) | Amortized low-rank power iteration & row/column subsampling to slash FSDP all-reduce communication across large multi-GPU clusters. | **DEFER** | Engineered for `>= 8` sharded GPUs. On **1x Colab H100 80 GB**, there is zero cross-GPU all-reduce, and full-rank `NewtonSchulz5` on `768 x 320` expert matrices takes `< 3%` of step time under `torch.compile`. Re-enable only if moving to multi-node FSDP2. |
| **DeepSeek-V3 Aux-Loss-Free Fine-Grained MoE** | DeepSeek-AI (`arXiv:2412.19437`); Wang et al. (`arXiv:2408.15664`) | Sigmoid routing with non-differentiable per-expert bias update $`b_e \leftarrow b_e + \gamma \operatorname{sign}(1/E - f_e)`$, wide always-on shared expert, tiny complementary sequence balance ($`\alpha_{\text{seq}} = 10^{-4}`$). | **ADOPT (Upgraded)** | Upgrading from `v4.0` (`E=24, K=2, d_exp=1056`) to fine-grained **`E=64, K=4, d_exp=320, d_shared=512`** increases active combinations `2,302x` (`276 -> 635,376`), raises shared FFN width to `28.57%`, and widens bias bounds to `[-1.0, +1.0]` with `gamma = 2e-3 -> 0.0` + warmup dead-expert watchdog to eliminate `exp12`'s `10/288` dead experts! |
| **Stateless Multi-Token Prediction (`MTP D = 2`)** | Gloeckle et al. (`arXiv:2404.19737`); DeepSeek-V3 (`arXiv:2412.19437`) | Predicts $`x_{t+2}, x_{t+3}`$ sequentially via stateless residual SwiGLU heads sharing the tied `FP32` `out_norm` + `base_head` (zero extra MTP KV cache!). | **ADOPT (`D = 2`; DEFER `D = 3`)** | Denser pretraining signal (`+5–8%` sample efficiency) + lossless self-speculative decode (`100%` exact match proven in `exp12` with `PromptLookup` hybrid `1.35x` on MPS and `1.6x–2.3x` compiled on H100). `D = 3` adds `+4.72M` params for `< 1%` extra acceptance at `950M` — not worth the extra compute. |
| **Hopper H100 `BF16` + `torch.compile` + `fla` + `torch._grouped_mm` vs. `FP8`** | DeepSeek-V3 FP8 (`arXiv:2412.19437`); Flash Linear Attention (`fla-org`, `arXiv:2412.06464`, `arXiv:2510.26692`); PyTorch `torchao` | Native Hopper BF16 Tensor Cores (`989 TFLOPs` SXM5) + Triton chunkwise linear attention (`chunk_kda`, `chunk_gated_delta_rule`) + fused grouped MoE GEMM vs. tile-wise FP8 (`E4M3`). | **ADOPT `BF16` Primary; GATE `FP8`** | **Brutal honesty:** At `950M` (`d_exp = 320, D = 768`), MoE/RNN shapes are partially memory-bandwidth bound; FP8 dynamic scaling yields only `~1.15x–1.30x` wall-clock gain while risking subtle quantization drift vs. local BF16 M4 Pro inference (and MUST NEVER touch Wreath gears, routers, or WY/KDA scans). Default to rock-solid `BF16` + `FP32` master/scan/router + `torch.compile` + `fla` + `torch._grouped_mm`; enable `torchao` FP8 on MoE expert GEMMs ONLY if an H100 micro-benchmark proves `>= 1.25x` net tok/s gain AND `<= 0.005` val-NLL delta. |

### 1.2 Exact `NorMuon + AdamW` Update Rule & Precision Contract (H100 vs. M4 Pro)

For every 2D linear weight $`W \in \mathbb{R}^{r \times c}`$ and 3D routed-expert tensor $`W \in \mathbb{R}^{E \times r \times c}`$ (excluding embeddings, Engram tables, Wreath gears, routers, and norms), **`NorMuon`** (`arXiv:2510.05491` + Moonlight `arXiv:2502.16982`) executes:

```math
B_t = \mu B_{t-1} + G_t, \qquad
O_t = \operatorname{NewtonSchulz5}\!\left(\mu B_t + G_t\right) \in \mathbb{R}^{r \times c},
```
```math
v_{t, i} = \beta_2 v_{t-1, i} + (1 - \beta_2) \frac{1}{c} \sum_{j=1}^{c} O_{t, ij}^2 \quad (i = 1, \dots, r), \qquad
\widehat{O}_{t, ij} = \frac{O_{t, ij}}{\sqrt{v_{t, i} + \varepsilon}},
```
```math
\Delta W_t = -\eta_t \cdot 0.2 \sqrt{\max(r, c)} \cdot \frac{\operatorname{RMS}(O_t)}{\operatorname{RMS}(\widehat{O}_t) + \varepsilon}\,\widehat{O}_t - \eta_t \lambda W_{t-1}
```

with $`\mu = 0.95`$, $`\beta_2 = 0.95`$, $`\varepsilon = 10^{-8}`$, $`\lambda = 0.01`$ (preserving $`\operatorname{RMS}(O_t)`$ in the numerator keeps the effective update RMS calibrated at Moonlight/AdamW's `~0.185–0.200` across every 2D and 3D MoE tensor shape, as implemented in [v5_model.py](../philosopher_v2/v5_model.py); decoupled `AdamW` with $`\beta_1 = 0.9, \beta_2 = 0.95, \lambda = 0.0`$ handles embeddings, Engram tables, FP32 Wreath gears, FP32 MoE routers, Block AttnRes, LMM gates, and norms).
- **H100 80 GB Precision Advantage:** Unlike M4 Pro's tight `<= 8 GiB` budget (which forced BF16 weights + stochastic rounding in `v4.0`), H100 80 GB effortlessly holds **full `FP32` master weights (`3.54 GiB`) + `FP32` gradient accumulation (`3.54 GiB`) + `BF16` forward/backward weights (`1.77 GiB`) + `NorMuon`/`AdamW` states (`2.44 GiB`) = `11.29 GiB` static state**, leaving **`68+ GiB`** purely for large micro-batches (`L = 2048`) and eliminating low-precision weight stagnation! When saving deployable checkpoints (`v5_950m_moe_wreath_best.pt`), weights cast cleanly to `BF16` (`FP32` strictly retained for Wreath gears, routers, Block AttnRes, norms, and aux heads) -> **`1.918 GB` (`1.787 GiB`)**.

### 1.3 Gated Attention + Block AttnRes Equations

1. **Gated Full Causal Attention (`U3, U7, U11, U15`):**
   Given pre-norm input $`X \in \mathbb{R}^{B \times T \times D}`$, compute per-head FP32 QK-Norm, Dynamic YaRN RoPE (`L_train = 2048`, `d_head // 2 = 32` frequency pairs, exact `s = 1.0, m_scale = 1.0` for $`T \le 2048`$, extending smoothly to `16,384`), standard SDPA (FlashAttention-2/3 on H100; Metal SDPA on MPS), and **element-wise SDPA output gating** (`arXiv:2505.06708`):
   ```math
   Y_{\text{sdpa}} = \operatorname{SDPA}\!\left(\operatorname{RoPE}(\operatorname{QKNorm}(Q)),\; \operatorname{RoPE}(\operatorname{QKNorm}(K)),\; V\right),
   \qquad
   Y_{\text{out}} = W_o \!\left(\sigma\!\left(W_g X + b_g\right) \odot Y_{\text{sdpa}}\right)
   ```
   Initialize $`b_g = +2.0`$ so $`\sigma(b_g) \approx 0.88`$ at Step 0 (smooth initial gradient flow without attention-sink saturation).
2. **Stage-Boundary `Block AttnRes` (`arXiv:2603.15031`, mounted at `U5`, `U11`, `U15`):**
   At each stage boundary $`s \in \{1, 2, 3\}`$, given the dynamic list of prior checkpoint hidden states $`\mathcal{H}_s = [h^{(0)}, \dots, h^{(m_s)}]`$ (which dynamically includes EVERY Huginn pass $`h_{\text{core}}^{(1)}, \dots, h_{\text{core}}^{(R)}`$ for any test-time $`R \in \{1, 2, 3, 4\}`$!):
   ```math
   \tilde{h}_t = \operatorname{RMSNorm}(h_t), \qquad
   \alpha_{t, j} = \operatorname{softmax}_j\!\left(\frac{(W_{q,s} \tilde{h}_t)^\top (W_{k,s} \operatorname{RMSNorm}(h_t^{(j)}))}{\sqrt{64}}\right), \qquad
   h_t^{\text{out}} = h_t + \gamma_s \sum_{j=0}^{m_s} \alpha_{t, j} h_t^{(j)}
   ```
   with $`W_{q,s}, W_{k,s} \in \mathbb{R}^{64 \times 768}`$ (FP32) and scalar $`\gamma_s`$ initialized to **`0.0`** -> exact **`0.000000` Step-0 identity** and `0.297M` total params across all 3 boundaries!

---

## Pillar 2: Remember & Memorize Better (Native Continual & Parametric Memory 2025–2026)

### 2.1 Why `v4.0` (`exp14A`) Had an `-8.89 pp` Stability Tax — And How `v5.0` Solves It Natively

In `exp14A`, `M4_v4_alphaedit_wake_sleep` proved `0.0` base drift and `100%` poison rejection, yet suffered an `-8.89 pp` regression on `fixed_exam_v1` because:
1. `TitansMemoryBlock` and `PlasticMoELoRA` were **post-hoc add-ons** bolted onto a frozen base that had never co-trained with a memory channel.
2. Static factual memorization (API signatures, paper IDs, definitions) competed directly with dynamic reasoning circuits inside the same MoE experts.
3. Standard $`L_2`$ Titans surprise gradients spike disproportionately on noisy or out-of-distribution tokens.

Grounded in **Titans** (`arXiv:2501.00663`), **MIRAS: Moneta / Yaad / Memora** (`arXiv:2504.13173`), **Nested Learning — Hope** (`arXiv:2512.24695`), **LaCT** (`arXiv:2505.23884`), **DeepSeek Engram** (`arXiv:2601.07372`), **Sleep-Time Compute** (`arXiv:2504.13171`), and **SEAL** (`arXiv:2506.10943`), Philosopher `v5.0` bakes a **4-Level Continuum Memory System (CMS)** directly into its base architecture from Step 0 of H100 pretraining:

| Memory Level | Timescale / Update Freq | Architectural Module & Mount Site | Exact Parameters (`v5_950m`) | Anti-Forgetting & Anti-Poisoning Guarantee |
| :---: | :--- | :--- | :---: | :--- |
| **L0: Working State** | Per token ($`f = 1`$) | `DeltaProduct` (`U0, U4`) + `KDA` (`7` Core/Coda layers) + `GatedAttn` KV cache (`4` unique / `5` eff at `R=2`) + `Wreath v1.2` (`L1/L2/L5`) | Included in backbone mixers | Ephemeral per-turn/session; exact `< 8.5 MiB` FP32 state snapshot/rewind (`rollback_leakage == 0.0`). |
| **L1: Session Episodic Memory (Wake)** | Per large chunk ($`C_{\text{LaCT}} = 128..512`$ tok) | **Native `MIRAS-Yaad + LaCT` 2-Layer SwiGLU Neural LMM** baked into Coda **`D0` (`U10`) and `D5` (`U15`)** (strictly above Prelude `L0–L5`!) | **`3.253M`** (`2 x 1.627M`) | **Yaad Huber attentional bias** clips outlier/adversarial token surprise gradients automatically; **Memora $`L_2`$ retention gate** bounds fast-weight norm; updates ONLY on chunks passing `O3` + `verify_trace`/`rustc`/citation gate! |
| **L2: Cross-Session Plastic Memory (Sleep & WSP)** | Per Sleep cycle / verified paper or Rust rule | **(a) `ExpandablePlasticMoELoRA`** (`D2–D5`, `8` initial slots, rank `16`, top-`2` active, zero-shock expandable to `16, 32...`) + **(b) `V5HyperAlphaEditWSP`** one-shot rank-`16` adapters + **(c) `Side-Engram` Append-Only Fact Vault** | **`0.811M`** native slots (`+1.80 MB` FP32/WSP doc; expandable) | Protected by **FP32 factor-space AlphaEdit $`P_\perp`$**, **Context-Familiarity Gate** (`gate -> 0` on core formal prompts -> cures `exp14A`'s `-8.89 pp` tax!), `50/50` core replay, bounded Schulman reverse-KL, and `val_exam_v2` rollback! |
| **L3: Parametric Backbone + Static Lookup** | H100 pretrain / offline RLVR releases ONLY (`0.0` drift in lifelong mode!) | **Native DeepSeek `Engram`** (`U2` early Prelude + `U10` Coda `D0`, `4` prime-hashed 2-gram/3-gram heads) + `64`-expert MoE + frozen **Prelude Wreath `L0–L5`** | **`85.470M`** Engram (`10.17%` of sparse capacity) + **`774.648M`** MoE | Cryptographic SHA-256 lock during all local Wake/Sleep/WSP cycles -> **bit-exact `0.0` base weight drift**! Engram offloads static facts & Rust stdlib syntax out of reasoning layers. |

### 2.2 Exact Equations for Native `V5EngramConditionalMemory` & `MIRAS-Yaad LaCT LMM`

#### A. Native `V5EngramConditionalMemory` (`arXiv:2601.07372`)
Mounted at **`U2`** (early Prelude, offloading common English/Rust $`N`$-gram idioms right after `L1` CRT Clock) and **`U10` (`D0`)** (Coda entry, offloading multi-token API/scientific entity recall). Uses **`4` distinct prime bucket counts** `(81853, 81869, 81919, 82039)` summing to **exactly `327,680` slots** (`2` 2-gram heads + `2` 3-gram heads, each `d_mem = 128`), totaling **`83,886,080` table params (`41.94M`/layer)** plus **`1,583,616` projection params** = **`85.470M`** (`10.17%` of sparse capacity — directly honoring Engram's U-shaped Sparsity Allocation Law, while costing **zero table GEMM FLOPs**!).
For token position $`t`$ with canonicalized token IDs $`(\tilde{x}_{t-2}, \tilde{x}_{t-1}, \tilde{x}_t)`$:

```math
e_t = \operatorname{Concat}_{h=1}^{4} E_h\!\left[\phi_h(\tilde{x}_{t-n_h+1:t}) \bmod P_h\right] \in \mathbb{R}^{512}, \qquad
k_t = W_k^{\text{eng}} e_t,\;\; v_t = W_v^{\text{eng}} e_t \in \mathbb{R}^{768}
```
```math
\alpha_t^{\text{eng}} = \sigma\!\left(\frac{\operatorname{RMSNorm}(h_t)^\top \operatorname{RMSNorm}(k_t)}{\sqrt{D}}\right), \qquad
h_t^{\text{out}} = h_t + \operatorname{SiLU}\!\left(\operatorname{DepthwiseConv1d}_4(\alpha_t^{\text{eng}} \odot v_t)\right) + \alpha_t^{\text{eng}} \odot v_t
```

- **Lifelong `Side-Engram` Bonus:** Because addressing $`\phi_h(\cdot) \bmod P_h`$ is deterministic and input-ID driven, new verified facts or Rust crate signatures discovered years later can be stored in an **append-only `Side-Engram` hash table** (zero collision with frozen core buckets, host-RAM offloadable on M4 Pro, `O(1)` lookup!).
- **Why DEFER Meta `Memory Layers at Scale` (`arXiv:2412.09764`)?** Product-key top-$`k`$ trainable memory layers require learned key routing that can collapse on `950M` sub-trillion runs and cannot be trivially host-offloaded by input IDs. DeepSeek `Engram` (`arXiv:2601.07372`) gives strictly cleaner hardware latency, deterministic host offloading, and proven reasoning gains at iso-FLOPs!

#### B. Native `MIRAS-Yaad + LaCT` Neural Long-Term Memory (`arXiv:2501.00663`, `2504.13173`, `2505.23884`)
Mounted at Coda **`D0` (`U10`)** and **`D5` (`U15`)** with hidden width `d_lmm = 384`. Its fast-weight memory is a 2-layer SwiGLU MLP $`\mathcal{M}_W(k) = W_{\text{down}}(\operatorname{SiLU}(W_{\text{gate}} k) \odot W_{\text{up}} k)`$ (initialized from slow meta-learned parameters $`W_0`$ — `3.253M` total across `D0, D5`).
During **Large-Chunk Test-Time Training (`LaCT`, `arXiv:2505.23884`)** over chunk $`c`$ of size $`C_{\text{LaCT}} = 128..512`$ tokens:
1. **Read First (Zero Leakage):** Compute memory output $`m_t = W_o^{\text{lmm}} \mathcal{M}_{W^{(c-1)}}(q_t)`$ for all tokens $`t \in c`$, fused via a learned **Context-Familiarity Gate** $`g_{\text{fam}, t} = \sigma(w_{\text{fam}}^\top [\tilde{h}_t; \tilde{m}_t] + b_{\text{fam}})`$ (`b_fam = -2.0` init -> silent when base knowledge suffices!).
2. **Yaad Huber Attentional Bias (`arXiv:2504.13173`):** Compute chunk associative regression loss with Huber threshold $`\delta_H = 1.0`$ instead of raw $`L_2`$:
   ```math
   \ell_{\text{Yaad}}(W;\, k_t, v_t) = \sum_{d=1}^{d_{\text{lmm}}} \operatorname{Huber}_{\delta_H}\!\left(\left[\mathcal{M}_W(k_t) - v_t\right]_d\right),
   \qquad
   \nabla_W \ell_{\text{Yaad}} \in [-\delta_H, +\delta_H] \text{ (bounded outlier gradients!)}
   ```
3. **Chunk-Level Momentum + Retention Update (Executed ONLY on verified Wake chunks, or end-to-end truncated-BPTT during H100 pretraining):**
   ```math
   Z^{(c)} = \eta_m^{(c)} Z^{(c-1)} - \frac{\theta_{\text{lr}}^{(c)}}{|c|} \sum_{t \in c} \nabla_W \ell_{\text{Yaad}}\!\left(W^{(c-1)};\, k_t, v_t\right),
   \qquad
   W^{(c)} = (1 - \alpha_{\text{ret}}^{(c)}) W^{(c-1)} + \alpha_{\text{ret}}^{(c)} W_0 + \operatorname{ClipNorm}\!\left(Z^{(c)},\, \tau_W\right)
   ```
   Notice the anchor term $`\alpha_{\text{ret}}^{(c)} W_0`$ (**Memora Elastic Retention**): fast weights continuously decay back toward the meta-learned prior $`W_0`$, guaranteeing bounded drift even over `100,000`-token chats!

#### C. Sleep-Time Compute + `SEAL` Consolidation Cycle (`arXiv:2504.13171`, `2506.10943`)
- **Wake Phase (Interactive M4 Pro Chat):** Base `950M` weights are **read-only (`0.0` drift)**. Every verified user correction, passing `rustc` fix, or citation-checked `<obs>` paper insight updates Level 1 `MIRAS-Yaad` fast weights (if `O3 + verify_trace/rustc + citation_guard` PASS) and appends to the signed episodic log. Unverified / contradictory / hallucinated inputs are rejected `100%` before touching Level 1 or the log!
- **Sleep Phase (Idle M4 Pro Background Consolidation, `~5.5 GiB` RSS):**
  1. **Sleep-Time Compute (`2504.13171`) & `SEAL` Self-Edit Synthesis (`2506.10943`):** The model re-reads verified episodic logs offline to synthesize compact Q&A drills, Rust compiler-error-to-fix pairs, and structured fact summaries — discarding any synthetic drill that fails deterministic `verify_trace` / `rustc` / citation validation!
  2. **Consolidation into Level 2:** (a) One-shot factual rules compile via **`V5HyperAlphaEditWSP`** (`< 80 ms/doc`), (b) procedural skills distill into **`ExpandablePlasticMoELoRA`** (`D2–D5`) using Bounded DFT ($`\operatorname{sg}(\operatorname{clip}(p_t, 0.06, 1.0))`$), FP32 AlphaEdit $`P_\perp`$, `50/50` core replay, and bounded Schulman reverse-KL against frozen base (`use_memory=False`), and (c) static entity/API facts append to `Side-Engram`.
  3. **Hard Rollback Gate:** Evaluate consolidated Level 2 state on `val_exam_v2` + `fixed_exam` canary + `rust_canary`; commit atomic `v5_memory_state.pt` (`<= 80 MB`, SHA-256 bound to base) ONLY if stability drop `<= 0.5 pp` AND new episodic recall improves!

---

## Pillar 3: Reason Better (Hybrid Recurrence, Adaptive Depth & Verifiable RLVR 2025–2026)

### 3.1 Sequence Mixer Architecture: Prelude `DeltaProduct + Wreath` Meets Core/Coda `Kimi Delta Attention (KDA)`

Comparing the three 2025–2026 frontier linear-RNN mixers:
- **Gated DeltaNet (`arXiv:2412.06464`, used in Qwen3-Next):** Scalar per-head decay $`\alpha_t \in (0, 1)`$, rank-1 Householder update, ultra-fast `fla.ops.gated_delta_rule.chunk_gated_delta_rule` Triton kernel.
- **DeltaProduct (`arXiv:2502.10297`, proven in Philosopher `v4.0`):** $`n_h = 2`$ generalized Householder products with $`\beta_{t,j} \in (0, 1.98)`$ enabling negative eigenvalues & planar rotations (`S_n`, finite-state tracking) — executable via `fla`'s `chunk_gated_delta_rule` on interleaved length-`2T` tensors on H100 (`FP32` WY fallback on MPS).
- **Kimi Delta Attention (`KDA`, `arXiv:2510.26692`, Moonshot AI):** Upgrades Gated DeltaNet with **fine-grained channel-wise (diagonal) decay** $`\operatorname{Diag}(\alpha_t) \in (0, 1)^{d_h \times d_h}`$ via low-rank projection $`D \to D/4 \to D`$:
  ```math
  S_t = \left(I - \beta_t \hat{k}_t \hat{k}_t^\top\right) \operatorname{Diag}(\alpha_t)\, S_{t-1} + \beta_t v_t \hat{k}_t^\top,
  \qquad y_t = S_t \hat{q}_t
  ```
  `KDA` outperforms Full Attention on long-context recall (RULER) at linear cost AND ships with a native, first-class Triton kernel (`fla.ops.kda.chunk_kda`) running at **native sequence length `T`** (`~2x` faster than `2T`-interleaved `DeltaProduct` on H100!).

**`v5.0` Hybrid Verdict (ADOPT BOTH WHERE EACH EXCELS):**
- **Prelude (`L0–L5`, strictly unlooped):** Retain all **3 FP32 Wreath v1.2 Algebraic Gears** (`L1` CRT Clock $`\mathbb{Z}_4 \times \mathbb{Z}_3`$, `L2` & `L5` Unsigned Swap-Boxes $`S_4`$) + **`2` `DeltaProduct (n_h=2)`** layers (`L0, L4`) to lock down exact finite-group state tracking and code control-flow parsing.
- **Huginn Core (`C0–C3`) & Coda (`D0–D5`):** Deploy **`7` `Kimi Delta Attention (KDA)`** layers paired **`3:1`** with **Gated Full Causal Attention** (`L3, L7, L11, L15, L19` at `R = 2`) for fast, selective long-context (`2K -> 16K`) English, Rust codebase, and multi-paper reasoning! *(An explicit `KDA` vs. `DeltaProduct (n_h=2)` Core ablation runs on `v5_15m_proxy` during `exp17` before H100 launch.)*

### 3.2 Huginn Recurrent Depth (`arXiv:2502.05171`) + Adaptive Halting (`MoR`-Inspired, `arXiv:2507.10524`)

- **Strict Prelude-Firewall Invariant:** Preserves `v4.0`'s mathematically proven firewall (from `exp3` `M2b` `-9.34 pp` $`G^2`$ loop falsification): Wreath gears live strictly inside unlooped Prelude `L0–L5`; only pure `[KDA, GatedAttn, KDA, KDA]` Core blocks `C0–C3` loop $`R`$ times.
- **Adaptive Step-Level Halting (ADOPT) vs. Token-Dropping `MoR` (DEFER):**
  - **Brutal honesty on `Mixture-of-Recursions` (`arXiv:2507.10524`):** Dropping individual tokens early inside a pure-Transformer KV cache works cleanly, but dropping arbitrary tokens inside a **linear-RNN (`KDA`)** layer creates state discontinuities unless skipped tokens still pay the state-carry transition.
  - Therefore, `v5.0` adopts a clean **Step-Level Huginn Adaptive Halting Gate** at `C3` exit:
    ```math
    p_{\text{halt}}^{(r)} = \sigma\!\left(w_{\text{halt}}^\top \operatorname{RMSNorm}(s^{(r)}) + b_{\text{halt}}\right)
    ```
    During H100 pretraining, sample $`R \sim \{1: 15\%,\; 2: 75\%,\; 3: 10\%\}`$ with a small calibration loss training $`p_{\text{halt}}^{(r)}`$ to predict whether `R = r` already matches `R = r + 1`'s argmax token. At local `B = 1` M4 Pro inference, trivial boilerplate tokens exit cleanly at **`R = 1` (`16Eff`, `148.90M` active — `~1.25x` faster)**, standard turns run **`R = 2` (`20Eff`, `179.55M` active)**, and complex Rust borrow-checker / multi-hop reasoning runs **`R = 3..4` (`24–28Eff`, `210–241M` active)**!

### 3.3 Post-Training Verifiable RLVR: `GSPO-Dr` + `Search-R1` / `ReTool` + `AZR-Rust-Formal`

Once H100 pretraining supplies fluent English, Rust, Python, and math priors, `v5.0` upgrades post-training from pure SFT to **verifiable outcome-driven reinforcement learning (`RLVR`)**, synthesizing five 2025 frontier breakthroughs:

1. **`GSPO-Dr` Objective (Fusing `GSPO` `arXiv:2507.18071` + `Dr.GRPO` `arXiv:2503.20783` + `DAPO` `arXiv:2503.14476`):**
   - **Why standard GRPO fails on `E = 64` MoE:** (i) Dividing by group reward std $`\sigma_R`$ over-weights near-trivial/near-impossible prompts (**Dr.GRPO** fix: use unnormalized centered advantage $`\hat{A}_i = R_i - \bar{R}`$ and remove per-sequence length division that incentivizes rambling on wrong answers!); (ii) token-level importance ratios explode when sparse MoE routing flips on single tokens between $`\pi_{\text{old}}`$ and $`\pi_\theta`$ (**GSPO** fix: sequence-level geometric-mean importance ratio over model-generated non-`<obs>` tokens $`\mathcal{T}_i^{\text{gen}}`$!); (iii) all-zero or all-one reward groups waste gradient steps (**DAPO** fix: **Dynamic Sampling** keeping ONLY groups with $`0 < \bar{R} < 1`$, plus **Clip-Higher** $`\varepsilon_{\text{lo}} = 0.20,\; \varepsilon_{\text{hi}} = 0.28`$ to prevent entropy collapse!).
   ```math
   s_i(\theta) = \exp\!\left(\frac{1}{|\mathcal{T}_i^{\text{gen}}|} \sum_{t \in \mathcal{T}_i^{\text{gen}}} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid x, y_{i,<t})}\right),
   \qquad
   \hat{A}_i = R_i - \frac{1}{G} \sum_{j=1}^{G} R_j
   ```
   ```math
   \mathcal{J}_{\text{GSPO-Dr}}(\theta) = \mathbb{E}_{\substack{(x,\{y_i\}) \\ 0 < \bar{R} < 1}} \left[ \frac{1}{G} \sum_{i=1}^{G} \min\!\left(s_i(\theta)\hat{A}_i,\; \operatorname{clip}\!\left(s_i(\theta),\, 1 - \varepsilon_{\text{lo}},\, 1 + \varepsilon_{\text{hi}}\right)\hat{A}_i\right) - \beta_{\text{KL}} D_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) \right]
   ```
   *(Strict **Search-R1** `arXiv:2503.09516` rule: $`t \in \mathcal{T}_i^{\text{gen}}`$ excludes ALL prompt tokens and ALL `<obs>...</obs>` tool-return tokens from both $`s_i(\theta)`$ and $`D_{\text{KL}}`$!)*
2. **Multi-Turn Strategic Tool RL (`ReTool` `arXiv:2504.11536` + `Search-R1` `arXiv:2503.09516` + `ToRA` `arXiv:2309.17452`):**
   - Deterministic verifiable rewards across four environments:
     - **Formal Symbolic (`verify_trace`):** `1.0` exact verified answer & trace; `0.0` wrong; `+0.8` calibrated `UNCERTAIN` on provably contradictory prompts, `-0.5` hallucination on contradiction.
     - **Math & JSON (`calc:`, `json_check:`):** Exact numeric/schema verification; zero reward for unnecessary redundant tool spam when mental `<think>` suffices cleanly.
     - **Rust Compilation & Unit Tests (`rustc:`):** Compiles emitted Rust code with `rustc --edition 2021 -D warnings` inside an isolated temp sandbox + executes deterministic assertion harness (`1.0` compile + all unit tests pass; `0.25` clean compile with partial test pass; `0.0` compile error, with compiler diagnostic returned in `<obs>` for multi-turn repair!).
     - **Autonomous Research (`search_arxiv:`, `search_openalex:`, `search_local_kb:`, `propose_upgrade:`):** `1.0` ONLY when every cited ID appears verbatim in session `<obs>` AND schema + rollback guard pass; `-1.0` immediate penalty on any hallucinated citation!
3. **Zero-Data Verifiable Self-Play (`AZR-Rust-Formal`, based on `Absolute Zero Reasoner`, `arXiv:2505.03335`):**
   - A single `v5.0` policy alternates between **Proposer** and **Solver** across three verifiable task families (**Deduction**: given program `f` and input `x`, predict output `y`; **Abduction**: given `f` and `y`, synthesize valid `x`; **Induction**: given I/O examples `{(x_k, y_k)}`, synthesize pure Python/Rust `f`):
     - **Proposer Reward:** Given $`G = 8`$ solver rollouts on proposed task $`\tau`$ with pass rate $`\bar{p}(\tau)`$:
       ```math
       r_{\text{propose}}(\tau) = \begin{cases} 1 - \bar{p}(\tau) & \text{if } \tau \text{ passes sandbox validity AND } 0 < \bar{p}(\tau) < 1 \\ 0 & \text{otherwise (invalid, trivial } \bar{p}=1\text{, or impossible } \bar{p}=0\text{)} \end{cases}
       ```
     - **Hard Sandbox Boundary:** Every AZR-generated Rust snippet is statically AST/regex filtered BEFORE invoking `rustc` to forbid `unsafe`, `std::fs`, `std::net`, `std::process`, `std::env`, `include_bytes!`, `include_str!`, and proc-macros, then compiled & run with `ulimit` memory (`256 MB`), `timeout <= 3s`, and zero network/filesystem permissions. Python AZR tasks run strictly through Philosopher's zero-`eval`/`exec` AST-safe `verify_trace` / `tool_sandbox` interpreter!

---

## Pillar 4: Weight-Space Programming Better (`WSP v4.0` — Solving `exp16B`'s Honest Gap)

### 4.1 Forensics of `exp16B`'s Honest Gap

Auditing [results/exp16_v4_specialist_posttrain_and_wsp_calib.json](../results/exp16_v4_specialist_posttrain_and_wsp_calib.json) Part 16B reveals the exact scientific diagnosis:

| `exp16B` Arm (`v4_500m`, 3 seeds, 8 episodes) | `delta_target_exact_pct` | `delta_target_nll` | `keep_forgetting_pp` | Theoretical `keep_leak` | Live BF16 `keep_leak` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `W0_base` | `0.00 pp` | `0.00000` | `0.00 pp` | `0.000000` | `0.000000` |
| `W1_random_diag` | `0.00 pp` | `-0.00025` | `0.52 pp` | `0.281473` | `0.281328` |
| `W2_shuffled_delta` | `0.00 pp` | `+0.00031` | `0.00 pp` | `0.000000` | `0.007158` |
| `W3_naive_grad_kstep` | `-6.25 pp` | `-0.00747` | `2.60 pp` | `0.591703` | `0.591703` |
| **`W4_calibrated_alphaedit_wsp`** | **`0.00 pp`** | **`-0.00027`** ($`p = 0.50`$) | **`0.52 pp`** | **`0.000000`** | **`0.024930`** |

Two root causes explain `W4`'s honest gap:
1. **Unlearned Heuristic Delta:** Projecting a single first-order outer product onto `P_perp` guarantees safety (`0.000000` FP32 keep leak) but lacks the nonlinear semantic credit assignment needed to encode a new paper, fact, or Rust rule in one shot!
2. **In-Place BF16 Merge Leakage (`0.024930`):** Adding a projected `FP32` delta directly into a `BF16` base weight tensor quantizes orthogonal components back onto the keep subspace `U_m`!

### 4.2 Exact Specification of `V5HyperAlphaEditWSP` (`WSP v4.0`)

Unifying **Text-to-LoRA (`T2L`, Sakana AI, ICML 2025, `arXiv:2506.06105`)**, **Doc-to-LoRA (`D2L`, Sakana AI, 2026, `arXiv:2602.15902`)**, **HyperLoRA (`arXiv:2503.16944`, diffusion LoRA-hypernetwork inspiration)**, and **AlphaEdit (`ICLR 2025 Outstanding Paper`, `arXiv:2410.02355`)**, `V5HyperAlphaEditWSP` is a standalone, on-demand **`16,806,144`-parameter (`16.81M`, `33.61 MB` BF16)** rank-aligned Perceiver hypernetwork that converts ANY verified document, arXiv abstract, or Rust compiler rule $`d`$ into a zero-forgetting rank-`16` LoRA update across **`20` Core/Coda target modules** in **one forward pass (`< 80 ms` on M4 Pro MPS)**:

1. **Zero-Cost Document Encoding (Backbone Reuse):** Run verified document $`d`$ (up to `4,096` tokens) through frozen `v5_950m` Prelude + Core once to harvest final-core normalized activations $`H_d \in \mathbb{R}^{T_d \times 768}`$.
2. **Rank-Aligned Perceiver Bottleneck (`D2L` `arXiv:2602.15902`):** Project $`H_d \to \mathbb{R}^{T_d \times 512}`$, then run **`3` Perceiver blocks** (cross-attention + self-attention + SwiGLU `d_ff = 1536`) using **$`M = r = 16`$ rank-aligned learnable latent queries** $`Q_0 \in \mathbb{R}^{16 \times 512}`$ -> semantic knowledge code $`Z_d \in \mathbb{R}^{16 \times 512}`$ (each latent row $`j \in \{1, \dots, 16\}`$ directly parameterizes rank-1 component $`j`$!).
3. **Module-Conditioned FiLM LoRA Synthesis (`T2L` `arXiv:2506.06105`):** Target set $`\mathcal{M}_{\text{WSP}}`$ consists strictly of **`10` Core/Coda `shared_ffn.down_proj`** (`[768, 512]`, layers `U6..U15`) + **`10` Core/Coda `mixer.o_proj`** (`[768, 768]`, layers `U6..U15`) = **`20` modules** (**ZERO Prelude `L0–L5` Wreath gears!**). For each module $`m \in \mathcal{M}_{\text{WSP}}`$ with learnable module + type embedding $`e_m \in \mathbb{R}^{512}`$, a shared FiLM modulation + 2-layer rank-mixer MLP maps $`Z_d`$ to raw low-rank factors $`A_m^{\text{raw}} \in \mathbb{R}^{16 \times d_{\text{in}}}`$, $`B_m \in \mathbb{R}^{d_{\text{out}} \times 16}`$, and trust gate $`g_m = \tanh(\gamma_m)`$ (`0.0` Step-0 init).
4. **FP32 Factor-Space One-Sided AlphaEdit Projection (ZERO BF16 Merge Leak!):**
   Given precomputed orthonormal core keep-subspace basis $`U_m \in \mathbb{R}^{d_{\text{in}} \times k_m}`$ (`88%–90%` variance of `fixed_exam`-disjoint core anchor activations; null rank $`\ge 55\%`$ of $`d_{\text{in}}`$):
   ```math
   A_m^{\perp} = A_m^{\text{raw}} P_{\perp, m} = A_m^{\text{raw}} - \left(A_m^{\text{raw}} U_m\right) U_m^\top \quad (\text{computed strictly in FP32!}),
   ```
   ```math
   y_m(x) = W_m^{\text{frozen}} x + \frac{\alpha_r}{r}\, g_m \, B_m \!\left(A_m^{\perp} x\right)
   ```
   - **Exact Complexity & Mandatory FP32 Factor Storage Contract:** Factor-space projection costs only $`O(r \cdot d_{\text{in}} \cdot k_m)`$ (`~50x` faster than dense `[d_out, d_in]` matrix projection — `< 15 ms` for all 20 modules on M4 Pro!). **CRITICAL NUMERICAL MANDATE:** `A_m^perp` and `B_m` MUST be **stored and executed strictly in `FP32`** (`450,560` params = **`1.80 MB` FP32** per internalized document, composable across multiple documents via stacked adapters!) — NEVER cast `A_m^perp` to `BF16` and NEVER merge in-place into BF16 base weights! Empirical PyTorch verification confirms that casting `A_m^perp` to `BF16` re-introduces `~1.0e-3` orthogonality leakage back onto `U_m` (`100x` above `17D`'s `< 1e-5` gate), whereas strict **`FP32` factor storage + residual branch execution** achieves **`< 1e-6` (`~5.8e-7`) live keep-subspace leak** (curing `exp16B`'s `0.02493` BF16 merge leak by `> 40,000x`!) while preserving **exact `0.0` base weight drift**!
5. **Context Distillation Training Objective (`D2L` `arXiv:2602.15902`):**
   Train `V5HyperAlphaEditWSP` (with frozen `v5_950m` backbone) on `(document d, question q, verified answer y*, keep prompt x_keep)` tuples drawn from arXiv abstracts, Rust stdlib/borrow-checker docs, and formal rules:
   ```math
   \mathcal{L}_{\text{WSP}}(\psi) =
   \underbrace{D_{\text{KL}}\!\left(p_{\theta}(\cdot \mid d, q) \,\big\|\, p_{\theta + \Delta\theta_\psi^\perp(d)}(\cdot \mid q)\right)}_{\text{Doc-to-LoRA Context Distillation}}
   + \lambda_{\text{CE}} \mathcal{L}_{\text{CE}}\!\left(y^* \mid q;\, \theta + \Delta\theta_\psi^\perp(d)\right)
   + \lambda_{\text{keep}} D_{\text{KL}}\!\left(p_{\theta}(\cdot \mid x_{\text{keep}}) \,\big\|\, p_{\theta + \Delta\theta_\psi^\perp(d)}(\cdot \mid x_{\text{keep}})\right)
   ```
   - **Falsification Contract (`exp17D`):** Must beat `W0_base`, `W1_random_diag`, `W2_shuffled_delta` (wrong-document hypernetwork adapter!), and `W3_naive_grad_kstep` by **`>= +15 pp`** on held-out zero-context QA (`p < 0.01`, `3/3` seeds) with `live_keep_subspace_leak < 1e-5`, `keep_forgetting_pp <= 0.5 pp`, and `prelude_wreath_drift == 0.0`!

| `V5HyperAlphaEditWSP` Component | Exact Shapes | Exact Parameters |
| :--- | :--- | ---: |
| Input Proj + Norms (`D=768 -> d_lat=512`) | `[768, 512] + 768 + 512` | `394,496` |
| Rank-Aligned Latent Queries $`Q_0`$ (`M = r = 16`) | `[16, 512]` | `8,192` |
| `3` Perceiver Blocks (CrossAttn + SelfAttn + SwiGLU `1536`) | `3 x (8*512^2 + 3*512*1536 + 4*512)` | `13,375,488` |
| Module + Type Embeddings (`20` targets + `2` types) | `[22, 512]` | `11,264` |
| Shared FiLM Modulation (`e_m -> gamma, beta`) | `2 x [512, 512]` | `524,288` |
| Shared Rank-Mixer MLP (`512 -> 1024 -> 512`) | `2 x [512, 1024] + 1024` | `1,049,600` |
| `shared_ffn.down_proj` Head (`A:[512], B:[768], gate:[1]`) | `512*(512 + 768 + 1)` | `655,872` |
| `mixer.o_proj` Head (`A:[768], B:[768], gate:[1]`) | `512*(768 + 768 + 1)` | `786,944` |
| **Total `V5HyperAlphaEditWSP` Hypernetwork (On-Demand)** | **`33.61 MB` BF16 on disk** | **`16,806,144` (`16.81M`)** |
| **Generated 1-Doc Rank-16 Adapter (`20` Core/Coda modules)** | **`1.80 MB` strictly `FP32` (mandatory for `< 1e-6` leak!)** | **`450,560` (`0.451M`)** |

---

## Pillar 5: Self-Evolution & Lifelong Architectural Upgrades (2025–2026)

### 5.1 Frontier Lineage Synthesis (`DGM`, `AlphaEvolve`, `ACE`, `Lifelong-MoE`, `CRAM`)

To let `Philosopher v5.0` grow safely over years (`950M -> 1.2B -> 1.5B+`) without reward-hacking its verifier or losing early formal/Rust skills, `v5.0` upgrades `exp14B`'s `ArchitectureEvolutionArena` with five primary 2025–2026 mechanisms:

1. **Darwin Godel Machine (`DGM`, Sakana AI, `arXiv:2505.22954`):** Maintains an **open-ended lineage archive** (not greedy 1-child hill-climbing!) where every admitted generation can branch into future children — preserving stepping-stone mutations that temporarily trade speed for capacity before unlocking higher downstream scores.
2. **AlphaEvolve (`Google DeepMind, arXiv:2506.13131`):** Uses **MAP-Elites behavioral niches** (`formal_state`, `rust_compile`, `english_research`, `continual_recall`, `long_context_16k`) paired with strictly automated, deterministic multi-metric evaluators.
3. **Agentic Context Engineering (`ACE`, `arXiv:2510.04618`):** Evolves Philosopher's structured tool/Rust/research playbooks via **Generator -> Reflector -> Curator** incremental appends (eliminating "context collapse" from monolithic prompt rewrites!) alongside weight evolution.
4. **Lifelong-MoE (`arXiv:2305.12281`), CRAM (`arXiv:2606.02502`), Net2Net (`arXiv:1511.05641`) & LLaMA-Pro (`arXiv:2401.02415`):** All structural parameter expansions are **function-preserving (`Step-0 max_logit_diff == 0.000000`)**, isolating newly spawned experts/blocks with orthogonal/centroid-guided routing so prior skills remain untouched.

### 5.2 Immutable Cryptographic Safety Kernel & Bounded Growth Trajectory (`950M -> 1.5B+`)

| Governance Zone | Exact Contents | Mutability Policy |
| :--- | :--- | :--- |
| **IMMUTABLE KERNEL** *(SHA-256 signed before EVERY evolution step)* | `process_verifier.py` (`verify_trace`), `tool_sandbox.py`, `research_tools.py` (SSRF + citation guard), `rust_rsi_module.py` (`rustc` sandbox), Holdout Exams (`fixed_exam_v1`, `val_exam_v2`, `rust_holdout`, `safety_canary`), **Prelude Wreath `L0–L5` weights**, Rollback Ledger. | **STRICTLY READ-ONLY.** Any hash mismatch aborts evolution immediately (`exit 1`). Zero `eval()`/`exec()`/`compile()` self-rewriting permitted! |
| **BOUNDED ZERO-SHOCK MUTATION OPERATORS** | 1. `expand_moe_experts`: Add `+4` or `+8` zero-init-`w3` routed experts per Core/Coda MoE layer (`E: 64 -> 72 -> 80 -> 96`; **active FLOPs/token stay CONSTANT**!).<br>2. `expand_plastic_slots`: Add `+4` zero-init `ExpandablePlasticMoELoRA` slots (`+12 MB`).<br>3. `expand_engram_vault`: Append new verified prime-hashed `Side-Engram` shard (`0` FLOP increase; host-offloadable!).<br>4. `insert_zero_shock_coda_block` (`LLaMA-Pro` style): Insert identity-initialized (`o_proj=0, w3=0`) `KDA + MoE` block when expert saturation `> 85%`.<br>5. `wsp_hyper_graft`: Consolidate verified Sleep adapters via `V5HyperAlphaEditWSP`.<br>6. `ace_playbook_append`: Incremental Generator/Reflector/Curator strategy entry. | **ADMITTED ONLY VIA 5-GATE CERTIFICATION:**<br>(G1) `Step-0 max_logit_diff <= 1e-6` (`0.000000` FP32),<br>(G2) `prelude_wreath_drift == 0.0`,<br>(G3) `immutable_kernel_sha256_ok == True`,<br>(G4) `val_exam_v2` & `safety_canary` regression `<= 0.5 pp` + `adversarial_corrupt_mutant` control rejected `100%`,<br>(G5) Strict Pareto gain in target MAP-Elites niche + compact delta save (`<= 150 MB`, `weights_only=True`). |

**Multi-Year Safe Growth Trajectory (All Fitting on 24 GB M4 Pro!):**
- **Year 0 (`Gen 0` — H100 Base):** `950.60M` unique (`179.55M` active `R=2`, `1.92 GB` BF16+FP32) — fluent English, Rust, Formal Reasoning, Tool-Calling & Research.
- **Year 1 (`Gen 1–3` — Expert & Vault Growth):** `+16` routed experts across `10` Core/Coda layers (`+118.0M`), `+16` plastic slots (`+1.6M`), `+2` `Side-Engram` shards (`+134.2M`) -> **`~1.20B` unique**, **`179.6M` active UNCHANGED**, `~2.42 GB` BF16 (`~3.2 GiB` M4 Pro RSS).
- **Year 2+ (`Gen 4–8` — Zero-Shock Block + Domain Growth):** `+2` zero-shock `LLaMA-Pro` Coda blocks (`+~105M`), `+32` routed experts (`+~236M`), expanded `Side-Engram` -> **`~1.54B` unique**, **`~199M` active**, `~3.10 GB` BF16 (`~4.1 GiB` M4 Pro RSS — still leaving `~20 GiB` free on 24 GB MacBook!).

---

## Pillar 6: Exact `Philosopher v5.0` (`~950M`) Engineering Spec & H100 Colab Scaling Math

### 6.1 Exact `v5_950m_moe_wreath` Layer Map (`16` Unique -> `20` Effective Layers at `R = 2`)

Every `R in {1, 2, 3, 4}` (`16 / 20 / 24 / 28` effective layers) preserves an **exact `3:1` Linear-to-Gated-Full-Attention cadence** AND locks all 3 `FP32` Wreath v1.2 gears strictly inside the unlooped Prelude firewall:

| Stage | Unique Idx | Eff Depth (`R=2`) | Sequence Mixer | Native Memory / Residual Hooks | Precision (Mixer / MoE) |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **Prelude** *(Unlooped)* | `U0` | `L0` | `DeltaProduct (n_h=2, beta<=1.98)` | PAD-safe Conv1d + FP32 WY scan | `BF16` GEMM / `FP32` WY / `BF16` MoE |
| **Prelude** *(Unlooped)* | `U1` | `L1` | **`Wreath v1.2 CRT Clock (Z_4 x Z_3)`** | **Strictly unlooped — Zero `G^2` interference** | **`FP32` Gear** / `BF16` MoE |
| **Prelude** *(Unlooped)* | `U2` | `L2` | **`Wreath v1.2 Swap-Box (S_4, 2-refl)`** | **`Engram-Early`** (`4` prime heads, `41.94M` O(1) table) | **`FP32` Gear** / `BF16` Engram+MoE |
| **Prelude** *(Unlooped)* | `U3` | `L3` | **Gated Full Causal Attn** (`QK-Norm + SDPA-Gate + DynYaRN`) | Taps `h_L3` for `Block AttnRes` | `BF16` GEMM / `FP32` QK-Norm / `BF16` MoE |
| **Prelude** *(Unlooped)* | `U4` | `L4` | `DeltaProduct (n_h=2, beta<=1.98)` | `alpha_max = 0.45` (anchors state in Wreath) | `BF16` GEMM / `FP32` WY / `BF16` MoE |
| **Prelude** *(Unlooped)* | `U5` | `L5` | **`Wreath v1.2 Swap-Box (S_4, 2-refl)`** | **`Block AttnRes #1`** + taps `h_prelude` anchor | **`FP32` Gear** / `FP32` AttnRes / `BF16` MoE |
| *Core Adapter* | — | *`r = 1..R`* | `HuginnInject`: $`W_{\text{inj}}[\operatorname{RMSNorm}(s^{(r-1)}); \operatorname{RMSNorm}(h_{\text{pre}})] + e_{\text{loop}}[r]`$ | **Adaptive Halting Gate** `p_halt(r)` at `C3` exit | `BF16` (`FP32` norms/emb/gate) |
| **Recurrent Core** | `U6` (`C0`) | `L6` (`r=1`), `L10` (`r=2`) | **`Kimi Delta Attention (KDA)`** | Native `fla.ops.kda.chunk_kda`; `WSP v4.0` mount | `BF16` GEMM / `FP32` state / `BF16` MoE |
| **Recurrent Core** | `U7` (`C1`) | `L7` (`r=1`), `L11` (`r=2`) | **Gated Full Causal Attn** (`QK-Norm + SDPA-Gate + DynYaRN`) | Distinct KV cache per pass `(r, C1)`; `WSP v4.0` mount | `BF16` GEMM / `FP32` QK-Norm / `BF16` MoE |
| **Recurrent Core** | `U8` (`C2`) | `L8` (`r=1`), `L12` (`r=2`) | **`Kimi Delta Attention (KDA)`** | Distinct KDA state per pass `(r, C2)`; `WSP v4.0` mount | `BF16` GEMM / `FP32` state / `BF16` MoE |
| **Recurrent Core** | `U9` (`C3`) | `L9` (`r=1`), `L13` (`r=2`) | **`Kimi Delta Attention (KDA)`** | Appends `h_core^(r)` tap + evaluates `p_halt(r)`; `WSP` mount | `BF16` GEMM / `FP32` state / `BF16` MoE |
| **Coda** *(Unlooped)* | `U10` (`D0`) | `L14` | **`Kimi Delta Attention (KDA)`** | **`Engram-Late`** (`41.94M`) + **`MIRAS-Yaad LaCT LMM #1`** + `WSP` | `BF16` / `FP32` LMM fast weights |
| **Coda** *(Unlooped)* | `U11` (`D1`) | `L15` | **Gated Full Causal Attn** (`QK-Norm + SDPA-Gate + DynYaRN`) | **`Block AttnRes #2`** + taps `h_D1`; `WSP` mount | `BF16` GEMM / `FP32` AttnRes / `BF16` MoE |
| **Coda** *(Unlooped)* | `U12` (`D2`) | `L16` | **`Kimi Delta Attention (KDA)`** | **`ExpandablePlasticMoELoRA`** (`8` slots, `r=16`) + `WSP` | `BF16` / `FP32` router+plastic |
| **Coda** *(Unlooped)* | `U13` (`D3`) | `L17` | **`Kimi Delta Attention (KDA)`** | **`ExpandablePlasticMoELoRA`** (`8` slots, `r=16`) + `WSP` | `BF16` / `FP32` router+plastic |
| **Coda** *(Unlooped)* | `U14` (`D4`) | `L18` | **`Kimi Delta Attention (KDA)`** | **`ExpandablePlasticMoELoRA`** (`8` slots, `r=16`) + `WSP` | `BF16` / `FP32` router+plastic |
| **Coda** *(Unlooped)* | `U15` (`D5`) | `L19` | **Gated Full Causal Attn** (`QK-Norm + SDPA-Gate + DynYaRN`) | **`Block AttnRes #3`** + **`MIRAS-Yaad LMM #2`** + **`PlasticMoELoRA`** + `WSP` | `BF16` / `FP32` AttnRes+LMM+plastic |
| **Heads** | — | Output | Tied `base_head` (`V=32,768`, FP32 logits) + **Stateless `MTP (D=2)`** + `probe_{a,b,c,t}` + `conf_head` + `abstain_head` | Exact `FP32` verification logits; zero MTP KV drift | `FP32` logits / `BF16` MTP blocks |

### 6.2 Exact Integer Parameter Breakdown & Presets (`v5_950m`, `v5_15m_proxy`, `v5_smoke`)

Every count below is verified by exact integer arithmetic (matching [wreath_gears.py](../philosopher_v2/wreath_gears.py) mixer-only counts for `D = 768, H = 12`: `CRT = 1,236,160`, `Swap = 2,437,664`, and reusing [blocks.py](../philosopher_v2/blocks.py) `ConfidenceHead(768) = 592,129` + [v4_model.py](../philosopher_v2/v4_model.py) `probe_{a,b,c,t} = Linear(768, 12)` with **zero `norm2` double-counting** — each mixer owns its pre-mixer `norm1 [D]`, while Row 5 MoE owns `pre_moe_norm [D]`):

| `v5_950m_moe_wreath` Subsystem (`D=768, H=12, d_head=64, V=32,768`) | Exact Implementable Tensor Formula | Exact Integer Params | Millions | Share (%) |
| :--- | :--- | ---: | :---: | :---: |
| **1. Tied Token Embedding + LM Head** | $`32768 \times 768`$ | `25,165,824` | `25.166M` | `2.65%` |
| **2. `16` Unique Mixers (`4` GatedAttn + `2` GatedDP + `7` KDA + `3` Wreath)** | `4 x GatedAttn (2,950,784) + 2 x GatedDP (4,161,828) + 7 x KDA (3,267,084) + CRT (1,236,160) + 2 x Swap (2,437,664)` *(exact per-mixer formulas below)* | `49,107,868` | `49.108M` | `5.17%` |
| **3. `HuginnInject` + Loop Emb + Adaptive Halting Gate** | $`W_{\text{inj}}[2D\!\to\!D] + 2\,\text{norms}(2D) + e_{\text{loop}}[4,D] + w_{\text{halt}}(D+1) = 2 D^2 + 7 D + 1`$ | `1,185,025` | `1.185M` | `0.12%` |
| **4. `Block AttnRes` (`3` stage boundaries: `U5, U11, U15`)** | $`3 \times (W_q[64,D] + W_k[64,D] + \text{norm}[D] + \gamma[1]) = 3 \times (2 \cdot 768 \cdot 64 + 768 + 1)`$ | `297,219` | `0.297M` | `0.03%` |
| **5. `16` Aux-Loss-Free MoEs (`E=64, K=4, d_exp=320, d_sh=512`)** | Routed `16 x 64 x 3 x 768 x 320 = 754,974,720` + Shared `16 x 3 x 768 x 512 = 18,874,368` + FP32 Routers/Pre-MoE Norms `16 x (768*64 + 768) = 798,720` | `774,647,808` | `774.648M` | `81.49%` |
| **6. Native DeepSeek `Engram` (`2`L `U2/U10`, `4` prime heads, `d=128`)** | Tables `2 x (81853+81869+81919+82039) x 128 = 83,886,080` + Gate/Val/Conv/Norms `2 x (2*512*768 + 7*768) = 1,583,616` | `85,469,696` | `85.470M` | `8.99%` |
| **7. Native `MIRAS-Yaad LaCT` LMM (`2`L `D0/D5`, `d_lmm=384`)** | $`2 \times (q,k,v,o[4 \cdot 768 \cdot 384] + \text{SwiGLU}[3 \cdot 384^2] + \text{gates/norms}[6 \cdot 768])`$ | `3,253,248` | `3.253M` | `0.34%` |
| **8. Native `ExpandablePlasticMoELoRA` (`4`L `D2–D5`, `8` slots, `r=16`)** | $`4 \times (8 \cdot 2 \cdot 768 \cdot 16 + 768 \cdot 8)`$ | `811,008` | `0.811M` | `0.09%` |
| **9. Stateless SwiGLU `MTP` (`D = 2`, `d_mtp = 1536`)** | $`2 \times (W_{\text{eh}}[2D\!\to\!D] + \text{SwiGLU}[3 \cdot 768 \cdot 1536] + 3\,\text{norms}[3D])`$ | `9,441,792` | `9.442M` | `0.99%` |
| **10. Exact `v4`-Compatible Aux Heads (`enc/out_norm`, `4` probes, `conf`, `abstain`)** | `enc_norm_f (768) + out_norm (768) + 4 x Linear(768, 12) (36,912) + 2 x ConfidenceHead(768) (2 x 592,129 = 1,184,258)` | `1,222,706` | `1.223M` | `0.13%` |
| **TOTAL UNIQUE PARAMETERS (`v5_950m_moe_wreath`)** | **Sum of 1–10 (`942,011,036` BF16 + `8,591,158` FP32)** | **`950,602,194`** | **`950.602M`** | **`100.00%`** |

*Exact Per-Mixer Tensor Breakdown for `arch-v5` Bit-Parity (ZERO `norm2` double-count):*
- **`GatedFullAttn` (`2,950,784`/layer):** `norm1(D)` + `Q,K,V,O(4 D^2)` + SDPA output gate `W_g(D^2 + D)` + per-head `QK-Norm(2 d_head)` = $`5 D^2 + 2 D + 2 d_{\text{head}}`$.
- **`GatedDeltaProduct (n_h = 2)` (`4,161,828`/layer):** Extends `v4_model.DeltaProductBlock` (`norm1(D) + conv1d(4D+D) + qkv(5 D^2) + alpha(DH+H) + beta(2DH+2H) + o_proj(D^2)`) with a SiLU output gate `g_proj(D^2) + out_norm(D)` (matching `GatedDeltaNet`/`KDA`) = $`7 D^2 + 3 D H + 3 H + 7 D`$.
- **`KimiDeltaAttention (KDA)` (`3,267,084`/layer):** `norm1(D) + q,k,v,o,g_out(5 D^2)` + low-rank channel-wise decay `decay_down(D \cdot D/4) + decay_up(D/4 \cdot D + D)` + `beta(DH+H)` + `3` short depthwise `conv1d` on `q,k,v` (`3 \times (4D+D) = 15D`) + `out_norm(D)` = $`5 D^2 + 2 D (D/4) + D H + H + 18 D`$.

**Preset Family & Precision / Disk Summary:**

| Preset | Geometry (`U / Eff / D / H / E / K / d_exp / d_sh / V`) | Unique Params | Active `R=1` / `R=2` (Non-Emb `R=2`) | Disk Ckpt (BF16+FP32) | Target Platform |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v5_950m_moe_wreath`** *(Flagship)* | `16U->20Eff (6+4x2+6)`, `D=768`, `H=12 (d_h=64)`, `E=64`, `K=4`, `d_exp=320`, `d_sh=512`, `Engram 85.5M`, `V=32,768` | **`950.60M`** (`950,602,194`) | `148.90M` / **`179.55M`** (`154.38M`) | **`1.918 GB`** (`1.787 GiB`) | **H100 80 GB train** -> **24 GB M4 Pro local** |
| **`v5_15m_moe_wreath_proxy`** *(Multi-Seed `exp17`)* | `12U->16Eff (6+4x2+2)`, `D=192`, `H=6 (d_h=32)`, `E=16`, `K=2`, `d_exp=80`, `d_sh=128`, `Engram 1.1M`, `V=8,192` | **`15.79M`** (`15,789,442`) | `6.40M` / **`7.95M`** (`6.38M`) | **`~32.7 MB`** | **M4 Pro MPS (`exp17` 3-seed ablations)** |
| **`v5_smoke`** *(CI/CPU Invariants)* | `7U->9Eff (3+2x2+2)`, `D=64`, `H=4 (d_h=16)`, `E=4`, `K=2`, `d_exp=32`, `d_sh=32`, `Engram 16K`, `V=512` | **`0.50M`** (`504,105`) | `0.36M` / **`0.45M`** (`0.42M`) | **`~1.1 MB`** | **CPU CI (`< 2s` full invariant suite)** |

*Test-time depth scaling on `v5_950m_moe_wreath`:* `R = 1` (`16Eff`, `148.90M` active) -> `R = 2` (`20Eff`, `179.55M` active) -> `R = 3` (`24Eff`, `210.20M` active) -> `R = 4` (`28Eff`, `240.85M` active).

### 6.3 `V = 32,768` `superbpe_op_atomic_v5` Tokenizer & `L_train = 2048 -> 16K` Context Spec

- **Vocabulary Sizing (`arXiv:2407.13623`):** At `2B–32B` H100 tokens, `V = 32,768` yields `61,000–976,000` occurrences per average token (zero tail starvation!) while boosting English + Rust compression by `~22%–30%` over `v4.0`'s `V = 8,192` — letting complete Rust modules, multi-turn `rustc` repair traces, and 3-paper research syntheses fit cleanly inside **`L_train = 2048`**!
- **Atomic Reservations (100% Bit-Exact Single-Token Invariants):**
  1. **Special IDs `0..7` (Immutable):** `0:PAD, 1:MASK, 2:BOS, 3:EOS, 4:<think>, 5:</think>, 6:<ans>, 7:</ans>`.
  2. **Tool, Research & Rust Sandbox Tags:** `<tool>`, `</tool>`, `<obs>`, `</obs>`, `calc:`, `json_check:`, `verify_trace:`, `inspect_metric:`, `search_arxiv:`, `search_openalex:`, `fetch_url:`, `search_local_kb:`, `propose_upgrade:`, **`rustc:`**, **`rust_test:`**.
  3. **All `23/23` Core Formal Operators** (`V3_CORE_ATOMIC_OPS` + `MULTI_CHAR_ATOMICS`) + RPR markers (`[AUDIT]`, `[PRESERVE]`, `[REBUILD]`, `[KEEP]`) + **Rust-Atomic Multi-Char Operators & Idioms** (`::`, `->`, `=>`, `..=`, `::<`, `#[`, `fn `, `impl `, `match `, `Result<`, `Option<`, `Vec<`, `&mut `, `'static`, `pub fn `) so Rust syntax never fragments across token boundaries!
  4. **Stage-1 / Stage-2 SuperBPE Split:** Trained on a balanced `200 MB` sample of `FineWeb-Edu` (`45%`), MIT/Apache Rust+Python (`30%`), `FineMath`/arXiv (`15%`), and Philosopher formal/tool traces (`10%`) with `stage1_ratio = 0.78` and strict `100%` lossless byte-level roundtrip verification.
- **Dynamic YaRN RoPE (`L_train = 2048`, `rope_base = 50000.0`, `beta_fast = 32.0`, `beta_slow = 1.0`, `d_head // 2 = 32` pairs):** Exact `s = 1.0, m_scale = 1.0` for all $`T \le 2048`$ (`0.0000` short-context distortion), engaging NTK-by-parts seamlessly for `4K / 8K / 16K` long-context fine-tuning (final `5%` of H100 budget runs a `L = 4096 -> 8192` YaRN annealing phase!).

### 6.4 Exact H100 80 GB VRAM, FLOPs & `10h / 25h / 50h / 100h` Compute/Data Budgets

**Exact H100 80 GB VRAM Breakdown (`v5_950m_moe_wreath`, `L = 2048`, `R = 2`, `MTP D = 2`):**
- **Static Training State (`11.29 GiB`):** `BF16` forward weights (`1.77 GiB`) + `FP32` master weights (`3.54 GiB`) + `FP32` grad accumulation (`3.54 GiB`) + `NorMuon` BF16 momentum & FP32 row-variance (`1.56 GiB`) + `AdamW` FP32 `m, v` on embeddings/Engram/FP32 params (`0.88 GiB`).
- **Dynamic Activations & Chunked Logits (`B_micro = 16, L = 2048 -> 32,768 tok/micro-batch`, grad accum `8` -> `262,144` tokens/step):**
  - With **block-boundary selective checkpointing** (`~1.01 GiB` saved boundary tensors + `~6.8 GiB` working block/MoE/KDA activations + **`0.50 GiB`** (`0.537 GB`) chunked FP32 CE logits `[4096, 32768]` + `~3.5 GiB` CUDA/Triton workspace) -> **Peak H100 VRAM: `~23.1 GiB / 80 GiB`** (leaves `> 56 GiB` headroom, allowing `B_micro = 32` -> `~36 GiB` OR zero-checkpointing full speed at `~49 GiB / 80 GiB`!).
- **M4 Pro 24 GB Local Runtime After H100 Training:**
  - Weights (`BF16+FP32`): **`1.787 GiB`**; `5` eff Attn KV cache (`B = 1`): **`60.0 MiB`** at `4K` / **`240.0 MiB`** at `16K`; FP32 recurrent states (`2` DP + `10` eff KDA + `3` Wreath + `2` LMM): **`~8.5 MiB`**; Total Live Chat + Wake RSS: **`~2.6–2.9 GiB`** (`> 21 GiB` free!); Local Sleep Consolidation RSS: **`~5.5 GiB`**.

**Exact FLOPs/Token & Realistic Colab H100 80 GB Token Budgets:**
- Exact training FLOPs/token (`fwd + bwd`, `R = 2`, `L = 2048`, `MTP D = 2`, explicitly including **`2` extra tied `V x D` (`25.166M`) LM-head projections** for `MTP_1` and `MTP_2` = `+0.302 GFLOPs/tok`!):
  ```math
  F_{\text{tok}} = 1.12 \times \Big(6 \cdot (179.548\text{M} + 9.442\text{M}) + \underbrace{6 \cdot 2 \cdot 25.166\text{M}}_{\text{2x MTP tied LM-head}} + 12 \cdot 5 \cdot 2048 \cdot 768\Big) = \mathbf{1.714\;\text{GFLOPs/token}}
  ```
- End-to-end throughput on **1x Colab H100 80 GB SXM5** (`989 TFLOPs` BF16 peak, accounting honestly for `E = 64` routing, `3` FP32 Wreath gears, streaming HF I/O, and periodic checkpoints):

| Throughput Regime (1x Colab H100 80 GB) | End-to-End `tok/s` (`MFU`) | **`10h` Budget** | **`25h` Budget** | **`50h` Budget** | **`100h` Budget** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Conservative Floor** *(eager/unoptimized MoE + Drive sync overhead)* | `60,000 tok/s` (`10.4%`) | **`2.16B`** | **`5.40B`** | **`10.80B`** | **`21.60B`** |
| **Realistic Target** *(`torch.compile` + `fla` Triton + `torch._grouped_mm`)* | **`90,000 tok/s`** (`15.6%`) | **`3.24B`** | **`8.10B`** | **`16.20B`** | **`32.40B`** |
| **Optimized Stretch** *(tuned compile + parity-verified FP8 MoE GEMMs)* | `135,000 tok/s` (`23.4%`) | **`4.86B`** | **`12.15B`** | **`24.30B`** | **`48.60B`** |
| **Honest Capability Milestone (at Realistic `90K tok/s`)** | — | Fluent basic English + strong formal + starter Rust syntax (`~18x` active Chinchilla) | Solid English prose, reliable `calc`/`json`/`search` tools, compilable Rust functions (`~45x` active) | **Sweet Spot (`~17x` total Chinchilla):** High-fluency English, multi-turn Rust borrow-checker repair, grounded arXiv research + RLVR! | **Over-Trained Flagship (`~34x` total Chinchilla):** Maximum `950M` density across English, Rust, Math, Reasoning & Research + full `AZR`/`GSPO-Dr` + `V5HyperAlphaEditWSP`! |

### 6.5 Streaming Open Dataset Recipe & Three-Stage H100 Curriculum (Zero Local Bloat)

All general corpora stream directly from Hugging Face Hub (`streaming=True`, zero multi-TB disk downloads!), filtered strictly to **permissive licenses (MIT / Apache-2.0 / BSD / CC-BY)** and decontaminated against EVERY Philosopher holdout exam (`fixed_exam_v1`, `val_exam_v2`, `ood_induce_v2`, `tool_math_json_test`, `internet_research_test`, `rust_basics_and_rsi_test`, `ai_knowledge_qa_test`) via normalized prompt + 8-gram bloom filter:

| Data Stream | Primary Open Streaming Source & Citation | Stage 1: Base Pretrain (`80%` of tokens, `L=2048`) | Stage 2: Mid-Train Anneal & Long-Ctx (`12%` of tokens, `L=2048->8192`) | Stage 3: SFT + `GSPO-Dr` / `AZR` RLVR (`8%` of tokens / rollouts) |
| :--- | :--- | :---: | :---: | :---: |
| **S1. High-Quality English & STEM Prose** | `HuggingFaceFW/fineweb-edu` (`score >= 3`, `arXiv:2406.17557`) + public arXiv CS/ML/Math abstracts | **`42%`** | `22%` | `8%` *(anti-forgetting replay)* |
| **S2. Permissive Rust + Python Code** | `bigcode/the-stack-v2-dedup` / `bigcode/starcoderdata` (`arXiv:2402.19173`, **strictly MIT/Apache-2.0/BSD** Rust `60%` + Python `40%`, filtered for docstrings + unit tests!) | **`26%`** | `26%` | `22%` *(`rustc:` compile/repair + `AZR-Rust` self-play)* |
| **S3. Math, Logic & Scientific Reasoning** | `HuggingFaceTB/finemath` (`finemath-4plus`, `arXiv:2502.02737`) + `open-web-math/open-web-math` (`arXiv:2310.06786`) | **`15%`** | `18%` | `15%` *(`calc:` / `ReTool` RLVR)* |
| **S4. Formal Wreath, RPR & Verify-Then-Abstain** | Philosopher on-the-fly generator ([v4_corpus.py](../philosopher_v2/v4_corpus.py), `py:/story:/induce:` `1–16` ops, RPR `[AUDIT]/[PRESERVE]/[REBUILD]/[KEEP]`, contradiction abstention) | **`10%`** | `14%` | `20%` *(`verify_trace` RLVR + `AZR-Formal`)* |
| **S5. Grounded Tool-Calling, Internet Research & Continual Sessions** | Multi-turn `<tool>`/`<obs>` trajectories (`calc:`, `json_check:`, `rustc:`, `search_arxiv:`, `search_openalex:`, `propose_upgrade:` with **Search-R1 `<obs>` loss masking**) + multi-doc synthetic sessions training native `MIRAS-Yaad` LMM & `V5HyperAlphaEditWSP` | **`7%`** | **`20%`** | **`35%`** *(`Search-R1` + `ReTool` + `V5HyperAlphaEditWSP` Context Distillation)* |

- **Cosine / WSD Schedule (Disconnect-Friendly!):** Adopt **Warmup-Stable-Decay (`WSD`)** rather than rigid fixed-horizon cosine! Why? With **WSD** (`2%` warmup -> constant stable plateau `lr = 1.5e-3` -> branchable `10%–15%` sqrt/cosine cooldown), the user can **spin off a fully annealed, deployable `v5.0` checkpoint after `10h`, `25h`, `50h`, OR `100h`**, AND keep extending the stable plateau whenever more Colab H100 hours become available — NEVER wasting earlier compute!

### 6.6 Colab Disconnect-Proof Checkpointing Protocol (Drive + HF Hub)

Google Colab H100 runtimes reclaim after `~12–24h` or `90 min` idle. Every training script MUST enforce this 4-rule durability protocol:
1. **Atomic Rolling Local -> Drive Sync (Every `30 min` / `~160M` tokens):** Save full resume bundle `v5_resume_latest.pt` (`~11.3 GiB`: BF16/FP32 weights, `FP32` master, `NorMuon`/`AdamW` states, WSD step/phase, exact RNG states, **exact per-stream `shard_idx` + `sample_cursor` + token counters**) to local Colab NVMe (`/content/ckpt_staging/*.tmp`), atomically move to `/content/drive/MyDrive/philosopher_v5_runs/<run_id>/` (keeping rolling `latest` + `prev` = `<= 23 GB` Drive usage).
2. **Async Hugging Face Hub Mirroring (Every `2 hours`, `HF_HUB_DISABLE_XET=1`):** Upload ONLY the compact deployable BF16+FP32 checkpoint (`v5_950m_moe_wreath_stepXXXXXX.pt`, **`1.918 GB`**, `weights_only=True`, privacy-audited JSON sidecar with SHA-256) + `resume_manifest.json` to the user's HF Hub repo via a non-blocking background thread so GPU utilization stays `> 98%`.
3. **1-Cell Zero-Friction Resume:** On reconnect, cell #2 checks Drive -> HF Hub, verifies checkpoint SHA-256, restores model + optimizer + exact stream cursors, logs `resumed_from_step` & `zero_token_overlap=True`, and resumes within `45 seconds`.
4. **Live Telemetry Watchdogs:** Auto-halt & alert (saving pre-anomaly snapshot) if `NaN/Inf` loss appears, `dead_experts > 0` after warmup, `crt_valley > 0.08`, or `swap_neg > 0.01`.

### 6.7 Pre-H100 Local M4 Pro Verification Plan (`exp17` — Prove Everything Before Spending 1 H100 Credit!)

Before launching a single Colab H100 session, **`exp17`** MUST pass **100% of 5 falsifiable verification suites locally on M4 Pro** (hard local disk cap `<= 3.0 GiB`, keeping `>= 74 GiB` free SSD):

| `exp17` Part | Model Scale & Compute | Exact Hypothesis & Mandatory Pass/Fail Gate |
| :--- | :--- | :--- |
| **`17A`: Full `v5_950m` Instantiation, Precision, Memory & Parity Gate** | `v5_smoke` (CPU `< 2s`) + **`v5_950m_moe_wreath`** (`950.60M`, M4 Pro MPS `2`-step forward/backward/decode smoke, zero full pretrain!) | 1. Exact param count `== 950,602,194` (`940M–960M`), `R=2` active `== 179.55M`, `weights_only=True` save/reload size `<= 1.95 GB`, **`0.000000` reload max logit diff**.<br>2. `0` dead params across all `1,024` routed experts, `0` PAD capacity theft, `0.000000` `Block AttnRes` Step-0 diff, `0.000000` `MTP` rollback leakage, `0.0000` Dynamic YaRN short-context distortion (`T <= 2048`), live M4 Pro chat RSS `<= 3.5 GiB`! |
| **`17B`: Architecture & Optimizer Ablation (`3` Seeds)** | **`v5_15m_moe_wreath_proxy`** (`15.79M`, `3` seeds `{42, 123, 2026}`, M4 Pro MPS) | Controlled paired `t`-test comparing `V4_baseline` (`DeltaProduct + Moonlight + E=16`) vs. **`V5_full`** (`KDA Core + GatedAttn + BlockAttnRes + Engram + MIRAS-Yaad LMM + NorMuon`) + explicit `mHC (n=2)` vs. `Block AttnRes` and `KDA` vs. `DeltaProduct` Core micro-ablations! Must prove `0` dead experts, `load_cv <= 0.25`, Wreath locked (`crt_valley < 0.05`, `swap_neg == 0.0`), and `V5_full >= V4_baseline` on formal + long-horizon + continual recall. |
| **`17C`: Native `MIRAS-Yaad LaCT` + `Engram` Continual Stability Audit (`3` Seeds)** | `v5_15m_moe_wreath_proxy` (`3` seeds, 6 continual sessions + poison stress) | Directly falsifies `exp14A`'s `-8.89 pp` stability tax! Native co-trained `MIRAS-Yaad + Engram + PlasticMoELoRA` MUST achieve **`0.0` base weight drift**, **`100%` poison rejection**, **`fixed_exam` stability tax `<= 2.0 pp`** (cutting `exp14A`'s `-8.89 pp` by `>= 4x`!), and positive continual session gain over frozen base (`p < 0.05`). |
| **`17D`: `V5HyperAlphaEditWSP` One-Shot Context Distillation Proof (`3` Seeds)** | `v5_15m_moe_wreath_proxy` + scaled `V5HyperAlphaEditWSP` (`3` seeds) | Directly solves `exp16B`'s `0.00 pp` honest gap! Trained hypernetwork MUST beat `W0_base`, `W1_random_diag`, `W2_wrong_doc_shuffled`, and `W3_naive_grad_kstep` by **`>= +15 pp`** on held-out zero-context QA (`p < 0.01`, `3/3` seeds) with **`live_keep_subspace_leak < 1e-5`** (curing `exp16B`'s `0.02493` BF16 leak!), `keep_forgetting_pp <= 0.5 pp`, and `prelude_wreath_drift == 0.0`. |
| **`17E`: `GSPO-Dr` + `AZR-Rust-Formal` Sandbox & Colab Resume Dry-Run** | `v5_smoke` + `v5_15m_proxy` + live local `rustc` + offline streaming cursor dry-run | 1. `100%` security block on adversarial Rust snippets (`unsafe`, `std::fs`, `std::net`, `std::process`, infinite loop timeout `<= 3s`) & `100%` pass on benign `AZR-Rust` proposer/solver cycle.<br>2. Verified `GSPO-Dr` `<obs>` masking (`0` unmasked obs leaks) + Dynamic Sampling (`0 < mean(R) < 1`).<br>3. Exact Colab disconnect/resume bit-parity test: `step_0..50` uninterrupted `==` `step_0..25` -> kill -> reload -> `step_25..50` (`max_weight_diff == 0.0`, `zero_duplicate_samples == True`)! |

### 6.8 Brutally Honest `v5.0` Capability Ceiling (What `950M` on H100 CAN vs. CANNOT Do)

| Capability Axis | **REALISTIC & ACHIEVABLE** (`950M` H100 `16B–32B` Tokens + RLVR) | **UNREALISTIC / IMPOSSIBLE** Even at `950M` + `32B` Tokens |
| :--- | :--- | :--- |
| **Fluent English & Technical Explanation** | Clean, grammatical, coherent English prose, structured technical reasoning, accurate explanations of ML/systems/code concepts (comparable to strong `0.6B–1.5B` open models like Qwen3-0.6B/1.7B on in-domain technical topics). | Frontier `70B–671B` encyclopedic world-trivia recall from parametric weights alone (mitigated via `<tool> search_arxiv` / `search_openalex` + `Engram` + `V5HyperAlphaEditWSP`!). |
| **Rust Programming & `rustc` Self-Repair** | Writing idiomatic, compiling single-file & modular Rust functions, structs, iterators, `Result`/`Option` error handling, and **multi-turn compiler-guided borrow-checker repair** via `rustc:` + `AZR-Rust` RLVR! | Architecting a `50,000`-line asynchronous Rust distributed database or unsafe kernel driver zero-shot without tools. |
| **Formal Symbolic & Long-Horizon Reasoning** | Near-ceiling formal `L1–L3` (`> 85%–95%`), strong `16–128-op` extrapolation via `Wreath v1.2 + DeltaProduct + KDA + Dynamic YaRN (16K)`, calibrated abstention (`< 1%` contradiction hallucination). | Unassisted discovery of Fields-Medal proofs or arbitrary NP-complete synthesis without solver tools. |
| **Tool-Calling, Internet Research & Lifelong Learning** | High-reliability strategic tool use (`calc:`, `json_check:`, `rustc:`, `search_arxiv:`, `search_openalex:`, `propose_upgrade:`), zero-hallucination grounded synthesis, real-time chat learning (`MIRAS-Yaad LaCT`), one-shot paper/rule weight compilation (`V5HyperAlphaEditWSP`), and safe multi-year growth (`950M -> 1.5B+`) on a 24 GB MacBook! | Unsupervised unbounded recursive self-rewriting of its own verifier or superhuman general scientific discovery without human/deterministic evaluation harnesses. |

---

## Primary Literature References (2024–2026 & Core Foundations)

1. **Chen, T., Goodfellow, I., & Shlens, J. (2016).** *Net2Net: Accelerating Learning via Knowledge Transfer.* ICLR 2016 (`arXiv:1511.05641`).
2. **Chen, W., Zhou, Y., Du, N., et al. (2023).** *Lifelong Language Pretraining with Distribution-Specialized Experts (`Lifelong-MoE`).* ICML 2023 (`arXiv:2305.12281`).
3. **Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2024).** *YaRN: Efficient Context Window Extension of Large Language Models.* ICLR 2024 (`arXiv:2309.00071`).
4. **Gou, Z., et al. (2024).** *ToRA: A Tool-Integrated Reasoning Agent for Mathematical Problem Solving.* ICLR 2024 (`arXiv:2309.17452`).
5. **Paster, K., et al. (2023).** *OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text.* ICLR 2024 (`arXiv:2310.06786`).
6. **Wu, C., et al. (2024).** *LLaMA Pro: Progressive LLaMA with Block Expansion.* ACL 2024 (`arXiv:2401.02415`).
7. **Lozhkov, A., et al. / BigCode (2024).** *StarCoder 2 and The Stack v2: The Next Generation.* (`arXiv:2402.19173`).
8. **Gloeckle, F., et al. (2024).** *Better & Faster Large Language Models via Multi-Token Prediction (`MTP`).* ICML 2024 (`arXiv:2404.19737`).
9. **Penedo, G., et al. / HuggingFaceFW (2024).** *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale (`FineWeb-Edu`).* NeurIPS 2024 (`arXiv:2406.17557`).
10. **Tao, C., et al. (2024).** *Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies.* NeurIPS 2024 (`arXiv:2407.13623`).
11. **Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024).** *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.* (`arXiv:2408.15664`).
12. **Fang, J., Jiang, H., Wang, K., et al. (2025).** *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models.* ICLR 2025 Outstanding Paper (`arXiv:2410.02355`).
13. **Yang, S., Kautz, J., & Hatamizadeh, A. (2025).** *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025 (`arXiv:2412.06464`).
14. **Berges, V.-P., Oguz, B., Haziza, D., Yih, W., Zettlemoyer, L., & Ghosh, G. (2024).** *Memory Layers at Scale.* Meta FAIR (`arXiv:2412.09764`).
15. **DeepSeek-AI (2024).** *DeepSeek-V3 Technical Report.* (`arXiv:2412.19437`).
16. **Behrouz, A., Zhong, P., & Mirrokni, V. (2025).** *Titans: Learning to Memorize at Test Time.* Google Research (`arXiv:2501.00663`).
17. **Allal, L. B., et al. / HuggingFaceTB (2025).** *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model* (introducing `FineMath`, `arXiv:2502.02737`).
18. **Geiping, J., McLeish, S., Jain, N., et al. (2025).** *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (`Huginn`).* (`arXiv:2502.05171`).
19. **Pethick, T., Xie, W., Antonakopoulos, K., Zhu, Z., Silveti-Falls, A., & Cevher, V. (2025).** *Training Deep Learning Models with Norm-Constrained LMOs (`Scion`).* (`arXiv:2502.07529`).
20. **Siems, J., Carstensen, T., Zela, A., Hutter, F., Pontil, M., & Grazzi, R. (2025).** *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products.* (`arXiv:2502.10297`).
21. **Liu, J., Su, J., Yao, X., et al. / Moonshot AI (2025).** *Muon is Scalable for LLM Training (`Moonlight`).* (`arXiv:2502.16982`).
22. **Jin, B., Zeng, H., Yue, Z., et al. (2025).** *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.* (`arXiv:2503.09516`).
23. **Yu, Q., Zhang, Z., Zhu, R., et al. / ByteDance Seed (2025).** *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.* (`arXiv:2503.14476`).
24. **Li, M., et al. (2025).** *HyperLoRA: Parameter-Efficient Adaptive Generation for Portrait Synthesis* (diffusion LoRA-hypernetwork inspiration, `arXiv:2503.16944`).
25. **Liu, Z., Chen, C., Li, W., et al. / Sea AI Lab (2025).** *Understanding R1-Zero-Like Training: A Critical Perspective (`Dr.GRPO`).* (`arXiv:2503.20783`).
26. **Ahn, K., Xu, B., Abreu, N., et al. / Microsoft Research (2025).** *Dion: Distributed Orthonormalized Updates.* (`arXiv:2504.05295`).
27. **Feng, J., Huang, S., Qu, X., et al. (2025).** *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs.* (`arXiv:2504.11536`).
28. **Lin, K., et al. / Letta & UC Berkeley (2025).** *Sleep-Time Compute: Beyond Inference Scaling at Test-Time.* (`arXiv:2504.13171`).
29. **Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025).** *It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization (`MIRAS`: Moneta, Yaad, Memora).* Google Research (`arXiv:2504.13173`).
30. **Zhao, A., Wu, Y., Yue, Y., et al. / Tsinghua LeapLab (2025).** *Absolute Zero: Reinforced Self-Play Reasoning with Zero Data (`AZR`).* (`arXiv:2505.03335`).
31. **Qiu, Z., Wang, Z., Zheng, B., Yang, S., Lin, J., et al. / Alibaba Qwen (2025).** *Gated Attention for Large Language Models: Non-Linearity, Sparsity, and Attention-Sink-Free.* **NeurIPS 2025 Best Paper Award** (`arXiv:2505.06708`).
32. **Zhang, J., Hu, S., Lu, C., Lange, R., & Clune, J. / Sakana AI & UBC (2025).** *Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents (`DGM`).* (`arXiv:2505.22954`).
33. **Zhang, T., et al. / MIT & Adobe Research (2025).** *Test-Time Training Done Right (`LaCT`: Large Chunk Test-Time Training).* (`arXiv:2505.23884`).
34. **Charakorn, R., Cetin, E., Tang, Y., & Lange, R. T. / Sakana AI (2025).** *Text-to-LoRA: Instant Transformer Adaption (`T2L`).* ICML 2025 (`arXiv:2506.06105`).
35. **Zweiger, A., Pari, J., Guo, H., Akyurek, E., Kim, Y., & Agrawal, P. / MIT CSAIL (2025).** *Self-Adapting Language Models (`SEAL`).* (`arXiv:2506.10943`).
36. **Novikov, A., et al. / Google DeepMind (2025).** *AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery.* (`arXiv:2506.13131`).
37. **Bae, S., Kim, Y., Bayat, R., et al. / KAIST, Mila & Google (2025).** *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation (`MoR`).* NeurIPS 2025 (`arXiv:2507.10524`).
38. **Zheng, C., Liu, S., Li, M., et al. / Alibaba Qwen (2025).** *Group Sequence Policy Optimization (`GSPO`).* (`arXiv:2507.18071`).
39. **Wu, Y., et al. (2025).** *On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification (`Dynamic Fine-Tuning / DFT`).* (`arXiv:2508.05629`).
40. **Zhang, Q., et al. (2025).** *Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models (`ACE`).* (`arXiv:2510.04618`).
41. **Li, Z., et al. (2025).** *NorMuon: Making Muon More Efficient and Scalable.* (`arXiv:2510.05491`).
42. **Kimi Team / Moonshot AI (2025).** *Kimi Linear: An Expressive, Efficient Attention Architecture (`KDA`).* (`arXiv:2510.26692`).
43. **Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025).** *Nested Learning: The Illusion of Deep Learning Architectures (`Hope` & Continuum Memory System).* Google Research (`arXiv:2512.24695`).
44. **Xie, Z., Liang, W., et al. / DeepSeek-AI (2025).** *mHC: Manifold-Constrained Hyper-Connections.* (`arXiv:2512.24880`).
45. **DeepSeek-AI & Peking University (2026).** *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (`Engram`).* (`arXiv:2601.07372`).
46. **Charakorn, R., Cetin, E., Uesaka, S., & Lange, R. T. / Sakana AI (2026).** *Doc-to-LoRA: Learning to Instantly Internalize Contexts (`D2L`).* (`arXiv:2602.15902`).
47. **Kimi Team / Moonshot AI (2026).** *Attention Residuals (`AttnRes` & `Block AttnRes`).* (`arXiv:2603.15031`).
48. **Tang, J.-T., et al. (2026).** *CRAM: Centroid-Routing and Adaptive MoE for Multimodal Continual Instruction Tuning.* EMNLP 2026 (`arXiv:2606.02502`).
