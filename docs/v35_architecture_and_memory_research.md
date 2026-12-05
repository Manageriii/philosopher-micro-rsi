# Philosopher v3.5 Frontier Research Brief: Continual Test-Time Memory (Path A) & Full Architectural Upgrade Audit

> **Scope:** Research & engineering specification for **Philosopher v3.5 (Path A + Beyond)** mounted atop the released `Philosopher v3.0` `500.80M` Sparse-MoE + Wreath flagship (`v3_500m_moe_wreath_latest.pt`, `82.42M` active parameters/token, `5.24 GB` MPS driver VRAM on a 24 GB Apple Silicon laptop).
> **Two Core Questions:**
> 1. **Path A (Continual / Test-Time Memory):** How do we add lightweight, persistent, Apple-MPS-native memory layers onto frozen `v3_500m_moe_wreath` so the model *learns during live use*, *persists knowledge across sessions*, *does not forget core reasoning*, and *cannot self-poison*?
> 2. **Beyond Path A (Full v3.0 Architectural & Feature Audit):** Across sequence mixing, MoE routing, training objectives, latent reasoning, optimization scaling, English warm-start backbones, and local UX/safety tooling, which frontier advances (2023–2026) yield real ROI on 24 GB unified memory—and which are hype or hardware mismatches?
> **Epistemic Standard:** Primary peer-reviewed / arXiv literature only, grounded directly in verified `Philosopher v3.0` source code ([scale_500m.py](../philosopher_v2/scale_500m.py), [wreath_gears.py](../philosopher_v2/wreath_gears.py), [wsp_v2.py](../philosopher_v2/wsp_v2.py), [ontology_module.py](../philosopher_v2/ontology_module.py)) and raw empirical logs ([results/exp9_scale_500m_v3.json](../results/exp9_scale_500m_v3.json), [LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md)). Every proposal includes brutally honest failure modes and Apple Silicon MPS costs.

---

## Executive Verdict (Zero Hype)

1. **Why `v3_500m_moe_wreath` Is the Ideal Host for Path A Continual Memory:**
   - In `exp9`, `v3_500m_moe_wreath` (`500,798,250` unique parameters, `82,416,426` active = `16.46%`) trained in **`5.24 GB` MPS driver VRAM** (`2.06 GB` eval VRAM), locked both Wreath v1.2 algebraic gears (`crt_valley = 0.02019`, `swap_neg = 0.0`, `swap_valley = 0.00195`), and kept `0/256` dead experts (`load_cv = 0.1972`, `routing_entropy = 0.9918`).
   - Crucially, **`95.5%` of its capacity (`478.28M` params) sits in sparse MoE experts trained at only `0.012 tok/total_param` (`6.00M` tokens)**, leaving enormous headroom for modular, non-destructive continual plasticity while keeping all `500.80M` base weights bit-for-bit frozen (`0.0` drift during live Wake use).
2. **Immediate Free `+6.66 pp` / `+27.77 pp` Inference Fix Uncovered Before Adding Any New Parameters *(Verified in `exp11`)*:**
   - Direct audit of `SparseSwiGLUMoE.forward_with_aux` ([scale_500m.py](../philosopher_v2/scale_500m.py#L1289-L1340)) explains QA's `#268` finding (`L1 = 73.33%` at `bs <= 8`, `66.67%` at `bs = 32`, **`45.56%` at `bs = 16`**): during cached 1-token decode (`N = B`), `N > 8` exits the zero-drop gathered top-`k` path and enters fixed-capacity dispatch with `cap = 4` at `bs = 16` (`25%` of batch) and `cap = 16` at `bs = 32` (`50%` of batch), silently dropping synchronized `<think>` tokens. Replacing eval dispatch with static-shape zero-drop micro-chunking (`<= 8` tokens/chunk, `~20 MB` gather buffer) eliminates token drops across **all** batch sizes with zero edits to `scale_500m.py`—now empirically confirmed in `exp11` (`bs = 16`: `45.56% → 73.33%` [`+27.77 pp`]; `bs = 32`: `66.67% → 73.33%` [`+6.66 pp`]; exact `0.0000 pp` batch difference).
3. **Recommended Path A Hybrid Architecture (`Titans LMM + Plastic MoE/O-LoRA + Verified Wake–Sleep`) *(Completed & Verified in `exp11`)*:**
   - **No single continual-learning primitive solves all four axes** (fast online adaptation, multi-session retention across `S1 -> S4`, `~0 pp` core forgetting, and anti-self-poisoning).
   - Combining **(A) Surprise-Gated Neural Long-Term Memory** (`Titans` + MIRAS/Yaad Huber loss + LaCT chunk updates, mounted above `L0–L5` Wreath gears), **(B) Frozen Base Experts + Key-Gated Plastic Experts / O-LoRA Orthogonal Subspace Bank** (`0.0` base drift), and **(C) Verifier + `O3`-Gated Wake–Sleep Consolidation** (50/50 Gerstgrasser data accumulation + bounded reverse-KL + `val_exam_v2` rollback) solves these axes inside **`~10–45 MB` persistent `memory_state.pt` files** (`weights_only=True`) and **`< 6.5 GB` MPS VRAM**.
   - **Empirical `exp11` Realization ([LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md) Section 14, [results/exp11_path_a_moe_continual_memory.json](../results/exp11_path_a_moe_continual_memory.json), [fig13](../figures/fig13_exp11_path_a_continual_memory.svg)):** Implemented in [philosopher_v2/continual_memory.py](../philosopher_v2/continual_memory.py) with refined **Plastic-below-Titans** placement (`PlasticMoELoRAMemory` at `L7, 9, 11, 13` [`6.58M`] strictly below `TitansMemoryBlock` at `L13, 14, 15` [`2.37M`] → **`8.95M` / `1.787%`** total add-on, **`43.28 MB`** `memory_state.pt`, **`2.26 GB`** peak MPS VRAM, **`0.0` base drift**, `9/9` live MPS reloads at `0.0000 pp`). Across 3 seeds (`42, 123, 2026`), `M4` achieved `#1 S_imm = 38.37 ± 3.66%` and `#1 S_final = 32.12 ± 2.87%` (beating `M0/M2/M3/M5` at $`p \le 0.0244`$, beating `M1` by `+52.08 pp` on `S1_facts` [$`p = 0.00160`$] & `+2.22 pp` on `16-op` [$`p = 0.01554`$], blocking `100.0%` [`72/72`] poison vs. `M5`'s `-17.16 pp` collapse, at an honest `-3.45 pp` `L1–L3` cost vs. zero-drop `M0` [`52.47%` vs. `55.92%`, still `+1.73 pp > exp9`]).
4. **Highest-ROI Upgrades Beyond Path A (v4.0 Priorities):**
   - **Highest ROI on M4 Pro:** (1) **Zero-Drop MoE Eval + Auxiliary-Loss-Free Balancing** (DeepSeek-V3 bias updates + wider `d_shared = 384–512`), (2) **Multi-Token Prediction (MTP)** (`2×–4×` denser training signal + `1.8×–2.8×` native self-speculative decode on bandwidth-bound `B=1` MPS), (3) **DeltaProduct (rank-$`n_h`$ Householder)** + **YaRN RoPE** for `64–256-op` extrapolation, (4) **QK-Norm + Moonlight RMS-Matched Muon / `µP`**, (5) **Unified `O3 + Native + U2 + Conditional-U3` Abstention Router** + **AST-Safe Tool Hooks**, and (6) **MOHAWK / LoLCATs Warm-Start Linearization** of a small Apache-2.0 English backbone (the *only* physically realistic laptop path to solve Unsolved #4 `curated_verifiable_strict = 0.00%`, since from-scratch Chinchilla English pretraining at `516 tok/s` would take `~224` laptop-days).
   - **Explicit Deferrals / Honest Negatives:** **Native Sparse Attention (NSA)** does not pay off at `T <= 1024` on Apple MPS without custom Metal block-sparse kernels; **naive Wreath weight-looping** is already empirically falsified (`exp3` `M2b`: `-9.34 pp`, $`p = 0.0341`$) and recurrent depth (Huginn/Coconut) MUST keep `L0–L5` Wreath gears strictly unlooped.

---

## Part 1: Deep Research on Continual & Test-Time Memory ("Learn While Used & Persist Across Sessions")

### 1.1 Primary Literature Landscape (2021–2026)

Modern continual memory splits along two biological axes formalized by **Complementary Learning Systems (CLS)** theory (**McClelland, McNaughton, & O'Reilly, 1995**; **Kumaran, Hassabis, & McClelland, 2016**): *fast, episodic hippocampal plasticity* (rapidly capturing novel bindings within seconds without overwriting old circuits) and *slow, neocortical consolidation* (gradually integrating interleaved experiences into structured parameters). Recent 2021–2026 LLM papers operationalize this split across eight concrete families:

| Research Family | Primary Papers | Core Mechanism | Strengths for Philosopher | Brutally Honest Caveats & MPS Cost |
| :--- | :--- | :--- | :--- | :--- |
| **Fast-Weight Programmers (FWPs)** | **Schmidhuber (1992)**; **Schlag, Irie, & Schmidhuber (ICML 2021, `arXiv:2102.11174`)** | Slow network programs fast associative matrix $`W_t`$ via delta-rule outer products $`W_t = W_{t-1} + \beta_t (v_t - W_{t-1} k_t) k_t^\top`$. | Directly unifies Philosopher's existing `V3DeltaNetBlock` with test-time memory; exact $`O(T)`$ recurrent state. | Linear matrix capacity saturates at $`d_k`$ orthogonal keys (`d_head = 32` in `v3_500m_moe_wreath`); ephemeral unless serialized. |
| **Test-Time Training (TTT) & Large-Chunk TTT (LaCT)** | **Sun et al. (`arXiv:2407.04620`, TTT-Linear / TTT-MLP)**; **Zhang et al. (`arXiv:2505.23884`, LaCT)** | Hidden state is an ML model $`f(\cdot; W_t)`$ updated by inner self-supervised gradient descent $`W_t = W_{t-1} - \eta_t \nabla \ell(W_{t-1}; x_t)`$. **LaCT** uses large chunks (`2K–1M` tokens) for hardware efficiency. | Non-linear 2-layer MLP state vastly exceeds linear matrix capacity; **LaCT proves chunk-level updates run at high GPU utilization** without per-token Python backprop loops. | Per-token inner autograd in PyTorch MPS is `50×–200×` too slow and triggers `MPSGraph` shape thrashing; MUST use **chunk/episode-level vectorized grads** (LaCT style). |
| **Titans (Neural Long-Term Memory)** | **Behrouz, Zhong, & Mirrokni (`arXiv:2501.00663`)** | Deep MLP memory $`M_t`$ updated via **surprise gradient** + **past-surprise momentum** $`S_t`$ + **adaptive weight-decay forgetting** $`\alpha_t`$; integrated via **MAC** (Memory as Context), **MAG** (Memory as Gate), or **MAL** (Memory as Layer). | Surprise momentum smooths updates across multi-token facts; adaptive weight decay prevents unbounded norm drift; persistent weights serialize cleanly to disk. | MAC prepends memory tokens (shifts RoPE positions & breaks frozen base attention calibration!); MAG/residual zero-init gate is strictly safer atop a frozen pretrained backbone. |
| **MIRAS & Nested Learning / Hope** | **Behrouz et al. (`arXiv:2504.13173`, MIRAS)**; **Behrouz et al. (`arXiv:2512.24695`, Nested Learning / Hope)** | **MIRAS** unifies sequence models via 4 axes (architecture, attentional bias, retention gate, update rule), yielding **Moneta** ($`p`$-norm), **Yaad** (**Huber loss** outlier resistance), and **Memora** (**KL retention**). **Nested Learning / Hope** stacks multi-frequency nested optimizers (*Continuum Memory System*). | **Yaad's Huber loss** directly shields fast memory from outlier/noisy tokens during live chat; multi-timescale update frequencies (fast Titans + slower Plastic MoE + Sleep consolidation) formalize Path A! | Full Hope end-to-end self-modifying meta-training requires training from scratch with nested second-order loops—infeasible on frozen 500M MPS; adopt **Yaad Huber objective + 3-timescale update separation** instead. |
| **Orthogonal Subspace & Null-Space Continual Adapters** | **Wang et al. (`arXiv:2310.14152`, O-LoRA)**; **Liang & Li (`arXiv:2404.00228`, InfLoRA)**; **Fang et al. (ICLR 2025 Outstanding Paper, `arXiv:2410.02355`, AlphaEdit)** | Constrains sequential task updates $`\Delta W^{(t)}`$ to subspaces orthogonal to prior tasks (**O-LoRA**: $`\langle A_i, A_j \rangle = 0`$) or projects updates into the **null space** of preserved base activations (**InfLoRA / AlphaEdit**: $`\Delta W^{(t)} K_{\text{old}} = 0`$). | Mathematically guarantees near-zero interference with frozen base knowledge AND prevents session `S4` from overwriting session `S1`—completely replay-free during Wake! | Null-space capacity shrinks if too many dense tasks consume all `D = 512` singular directions; pairing low-rank (`r = 8..16`) O-LoRA with sparse keyed slots preserves abundant null space. |
| **Plastic / Expandable MoE & Sparse Memory Layers** | **Chen et al. (ICML 2023, `arXiv:2305.12281`, Lifelong-MoE)**; **Dou et al. (`arXiv:2312.09979`, LoRAMoE)**; **Li et al. (2024/2025, ACE)**; **LEMoE (EMNLP 2024)**; **Berges et al. (ICML 2025, `arXiv:2412.09764`, Memory Layers at Scale)** | Keeps old experts frozen (**LoRAMoE** / **Lifelong-MoE**) or low-LR "chilled" (**ACE**), adding plastic experts or sparse key-value memory slots routed by a dedicated plugin/anchor router. | Naturally fits `v3_500m_moe_wreath`'s `16`-expert topology: freezing all `16` base experts yields exact **`0.0` base drift** while `+4` compact plastic experts absorb new facts & OOD rules cleanly. | Naive joint routing can steal tokens from frozen base experts on `fixed_exam`! Fix via a **separate residual plastic gate** (key-prototype similarity / zero-init output) rather than modifying the frozen base router. |
| **Wake–Sleep Consolidation & Self-Adapting Models** | **Ellis et al. (PLDI 2021, DreamCoder)**; **Lin et al. (`arXiv:2504.13171`, Sleep-Time Compute)**; **Zweiger et al. (`arXiv:2506.10943`, SEAL)** | Separates reactive test-time inference from offline **sleep-time compute** that reorganizes/distills episodic memories into persistent context or self-edits (**SEAL**). | Matches Philosopher's local-laptop workflow (interactive daytime use + idle offline Sleep consolidation with bounded reverse-KL & validation rollback). | Unconstrained SEAL self-edits on a small `500M` model risk reward hacking or drift without deterministic verification (see `exp4`/`exp8` lessons!). |
| **Self-Poisoning & Model Collapse Safeguards** | **Shumailov et al. (*Nature* 2024)**; **Gerstgrasser et al. (`arXiv:2404.01413`)** | **Shumailov et al.** proved recursive training by *replacing* data with unverified model outputs causes irreversible tail collapse. **Gerstgrasser et al.** proved **accumulating** verified real/anchor data alongside new data keeps test error strictly bounded! | Provides the exact mathematical rationale for Philosopher's **3-tier Wake verification gate** + **50/50 Sleep data accumulation** (`M4` vs. `M5_unverified_poison_control`). | Even verified updates can cause narrow-domain drift if core anchors are omitted—exactly what happened in `exp9` `part_posttrain` (`-17.77 pp` when `L1..L3` replay was omitted!). |

---

### 1.2 Forensic Anatomy Audit of `v3_500m_moe_wreath_latest.pt` (Host Model)

Before designing Path A layers, direct inspection of [philosopher_v2/scale_500m.py](../philosopher_v2/scale_500m.py#L1764-L2043) and [results/exp9_scale_500m_v3.json](../results/exp9_scale_500m_v3.json) fixes the exact geometric constraints on the host checkpoint:

| Architectural Component | Exact Specification in `v3_500m_moe_wreath` | Parameter Count | Share of Total | Dtype | Path A Continual-Memory Constraint |
| :--- | :--- | ---: | :---: | :---: | :--- |
| **Tied Token Embedding & LM Head** | `V = 4096` (`superbpe_op_atomic_v3`), `D = 512` | `2,097,152` | `0.42%` | `FP32` | **Freeze (`0.0` drift).** Preserves `23/23` atomic operators & logit calibration. |
| **Lower Sequence Mixers (`L0–L5`)** | `L0` DeltaNet, **`L1` Wreath CRT Clock (`ℤ₄ × ℤ₃`)**, **`L2` Wreath Swap-Box (`S₄`)**, `L3` Full Attn, `L4` DeltaNet, **`L5` Wreath Swap-Box (`S₄`)** | `~6.8M` *(part of `16.72M`)* | `1.36%` | `FP32` (Wreath) / `BF16` | **PROTECTED ZONE — DO NOT INJECT WAKE MEMORY HERE!** Both gears are tightly locked (`crt_valley = 0.02019`, `swap_neg = 0.0`, `swap_valley = 0.00195`). Perturbing hidden states entering `L1/L2/L5` risks knocking gates out of their `5%` dead-zones. |
| **Upper Sequence Mixers (`L6–L15`)** | `L6, L8–L10, L12–L14` Chunkwise WY DeltaNet; **`L7, L11, L15` Full Causal RoPE Attention** (`attn_window = None`, `16` heads, `d_head = 32`) | `~9.9M` *(part of `16.72M`)* | `1.98%` | `BF16` | **PRIMARY ATTACHMENT ZONE.** Full-attention outputs at **`L7, L11, L15`** aggregate complete prompt + `<think>` context without breaking Wreath algebraic coordinates! |
| **Routed Sparse SwiGLU MoE (`L0–L15`)** | `16` routed experts/layer, `top-2`, `d_exp = 1216`, FP32 router (`256` total experts, `0` dead, `load_cv = 0.1972`) | `478,281,728` | **`95.50%`** | `BF16` (`FP32` router) | **Freeze all `16` base experts (`0.0` Wake drift).** Fix eval congestion via zero-drop micro-chunking (Section 1.3.0); add `+4` compact plastic experts / orthogonal LoRA bank in parallel on upper layers (`L8..L15`). |
| **Always-On Shared SwiGLU FFN (`L0–L15`)** | `d_shared = 128` (`shared_w12` + `BF16FastWeightLinear` `shared_down`) | `3,145,728` | `0.63%` | `BF16` | **Freeze base weights.** Note `shared_down` already exposes a WSP-compatible `mlp_down_delta` hook (`editable_modules()` L2054–2055) usable for non-mutating LoRA injection! |
| **Auxiliary Heads (`probe_*`, `conf_head`, `abstain_head`)** | `4` state probes + `ConfidenceHead` + `abstain_head` | `551,986` | `0.11%` | `FP32` | Freeze base; `conf_head` + `O3` axioms power the Wake write-safety gate. |
| **Totals** | `16` layers, `D = 512`, `H = 16`, `d_head = 32` | **`500,798,250`** (`82,416,426` active) | `100.0%` | `98.8%` `BF16` | Disk base: `966.5 MB` (`.pt`). Eval MPS VRAM: **`2.06 GB` drv** (`0.94 GB` active). Leaves **`~14+ GB`** unified memory headroom on 24 GB M4 Pro! |

---

### 1.3 Concrete PyTorch-on-Apple-Silicon-MPS Blueprint for Path A (`philosopher_v2/continual_memory.py`)

#### 1.3.0 Fix 0 (Prerequisite): Zero-Drop Micro-Chunked MoE Inference Dispatch (Solving QA `#268`)

In [scale_500m.py](../philosopher_v2/scale_500m.py#L1289-L1340), `SparseSwiGLUMoE.forward_with_aux` branches at `N = B * T <= 8`:
- **`N <= 8` (eval):** Gathers only the `N * K` active expert slices via `index_select` + `torch.bmm` → **exact `0.0` drop rate**.
- **`N > 8`:** Uses fixed capacity `cap = min(N, max(align, ceil(2.0 * K * N / E)))` with `align = 4` (`N < 32`) or `16` (`N >= 32`). During cached 1-token AR decode (`T = 1`, `N = B`), at `bs = 16` this yields `cap = 4` (`25%` of batch), and at `bs = 32` `cap = 16` (`50%` of batch). Because batched reasoning prompts synchronize on structural tokens (`<think>`, `clk=`, `even`, `</think>`, `<ans>`), `> 4` items routinely route to the same expert, dropping up to `75%` of tokens and slashing `L1` from **`73.33%` (`bs <= 8`) → `66.67%` (`bs = 32`) → `45.56%` (`bs = 16`)**.

**Zero-Drop Apple-MPS Wrapper Solution (zero mutations to `scale_500m.py`):**
For eval/decode (`not training`), execute the routed experts in fixed-size **micro-chunks of `M = 8` tokens** (padding the last partial chunk with masked dummy tokens to fixed `M = 8` so `MPSGraph` compiles exactly **one** static kernel shape with zero memory leaks!):

```math
\text{For chunk } c \in \{0, \dots, \lceil N / 8 \rceil - 1\}: \quad
Y_c = \sum_{j=1}^{K} \tilde{w}_{c,j} \, \text{SwiGLU}\!\left(X_c;\, W^{(e_{c,j})}_{12},\, W^{(e_{c,j})}_{3}\right), \quad \text{drop\_rate} \equiv 0.0000
```

- **Exact MPS memory cost:** Each chunk gathers `8 * 2 = 16` expert slices of `[512, 2432]` (`BF16`), consuming only **`39.8 MB`** peak transient memory (vs. `> 600 MB` unchunked at `bs = 128`), guaranteeing exact **`73.33%` `L1` parity across `bs = 1, 4, 8, 16, 32, 64`** without changing a single base weight!

#### 1.3.1 Component A: Surprise-Gated Neural Long-Term Memory (`TitansMemoryBlock`)

Attached residually after the three upper Full-Attention blocks **`L7, L11, L15`** (`D = 512`), keeping `L0–L5` Wreath gears completely isolated:

1. **Read Forward Pass (Exact Step-0 Preservation Without Dead Step-1 Gradients):**
   Each block holds an **FP32** fast-weight 2-layer SwiGLU associative memory $`\mathcal{M}_t(k) = W_2^{(t)} \big(\text{SiLU}(W_{1a}^{(t)} k) \odot (W_{1b}^{(t)} k)\big)`$ (`d_k = d_v = 128`, `d_m = 256` → only `98,304` fast-weight floats/layer = `295K` across 3 layers = **`1.18 MB` FP32**, avoiding `BF16` momentum underflow!).

   ```math
   q_t = \frac{W_q \operatorname{RMSNorm}(h_t)}{\|W_q \operatorname{RMSNorm}(h_t)\|_2 + \varepsilon}, \qquad
   h_{\text{out}} = h_t + \tanh(\gamma_\ell) \cdot W_{\text{out}} \, \mathcal{M}_t(q_t)
   ```

   > **Critical Initialization Trap (Flagged for Implementation):** Never zero-initialize *both* $`\gamma_\ell`$ and $`W_{\text{out}}`$ (or $`W_2^{(0)}`$): if both are zero, $`\partial \mathcal{L} / \partial \mathcal{M} = 0`$ AND $`\partial \mathcal{L} / \partial W_{\text{out}} = 0`$ on step 1! Instead, set $`\gamma_\ell = \operatorname{atanh}(0.25)`$ (non-zero), initialize $`W_{1a}^{(0)}, W_{1b}^{(0)}`$ Kaiming-normal, and initialize **only** $`W_2^{(0)} = 0`$ (or $`W_{\text{out}} = 0`$ while $`\mathcal{M}_0 \neq 0`$). This simultaneously guarantees:
   > - **Bit-exact `0.0000 pp` Step-0 parity** with `v3_500m_moe_wreath_latest.pt`, AND
   > - **Immediate non-zero Step-1 gradients** into $`W_2`$ (identical to LoRA's $`B = 0, A \sim \mathcal{N}`$ proof!).

2. **Chunk-Level Surprise-Momentum + Adaptive Forgetting Wake Update (Titans + MIRAS/Yaad + LaCT):**
   Following **LaCT (`arXiv:2505.23884`)**, NEVER run per-token `autograd.grad` loops over `T` tokens on MPS. On each verified interaction chunk $`X_{\text{ep}}`$ (`prompt + <think> + <ans>`), compute a single vectorized chunk gradient using a hybrid **MIRAS/Yaad outlier-robust Huber associative loss** plus **verified next-token surprise loss** (weighted $`\lambda_{\text{LM}}`$):

   ```math
   \ell_{\text{Yaad}}(M_{t-1}; X_{\text{ep}}) = \frac{1}{|X_{\text{ep}}|} \sum_{i \in X_{\text{ep}}} \operatorname{Huber}_\delta\!\left(\mathcal{M}_{t-1}(k_i) - v_i\right) + \lambda_{\text{LM}} \, \mathcal{L}_{\text{CE}}(\text{resp} \mid \text{prompt}; M_{t-1})
   ```

   Clip the gradient Frobenius norm $`\tilde{g}_t = g_t \cdot \min(1, g_{\max} / (\|g_t\|_F + \varepsilon))`$ and apply the **anchored Titans momentum + adaptive decay update**:

   ```math
   S_t = \eta_t S_{t-1} - \theta_t \tilde{g}_t, \qquad
   M_t = (1 - \alpha_t)\big(M_{t-1} - M_0\big) + M_0 + S_t
   ```

   with bounded data-dependent scalar gates computed from pooled normalized hidden state $`\bar{h}_t`$:
   - **Surprise step size:** $`\theta_t = \theta_{\max} \, \sigma(w_\theta^\top \bar{h}_t + b_\theta) \in (0, 0.05]`$ (set strictly $`\theta_t \equiv 0`$ during read-only inference or failed verification!).
   - **Momentum retention:** $`\eta_t = 0.5 + 0.45 \, \sigma(w_\eta^\top \bar{h}_t + b_\eta) \in [0.50, 0.95]`$.
   - **Adaptive forgetting (tightly capped!):** $`\alpha_t = \alpha_{\max} \, \sigma(w_\alpha^\top \bar{h}_t + b_\alpha) \in [0, 0.02]`$. **Why cap $`\alpha_{\max} \le 0.02`$?** In standard long-context Titans (single stream of `2M` tokens), $`\alpha_t \approx 0.1`$ is fine; across `4` discrete continual sessions `S1 -> S4` (`~40–100` updates), $`\alpha = 0.1`$ decays `S1` by $`0.9^{40} = 1.5\%`$, erasing early sessions! Capping $`\alpha_{\max} \le 0.01\text{--}0.02`$ (and anchoring decay toward $`M_0`$) keeps `S1` alive through `S4` while still preventing unbounded weight growth.

#### 1.3.2 Component B: Frozen Base Experts + Key-Gated Plastic MoE / Orthogonal LoRA Bank (`PlasticMoELoRAMemory`)

While `TitansMemoryBlock` provides rapid episodic fast weights, single shared fast-weight MLPs still suffer cross-session interference when `S1` (facts), `S2` (unseen `induce:` rules), `S3` (idioms/paraphrases), and `S4` (multi-hop corrections) arrive sequentially. Component B exploits `v3_500m_moe_wreath`'s MoE structure by keeping all `16` base experts (`478.28M` params) **bit-for-bit frozen (`0.0` drift)** and attaching a modular plastic bank on upper layers **`L8..L15`** (`8` layers):

1. **Plastic Residual Experts (`+4` SwiGLU Experts) + Key-Prototype Novelty Gate:**
   - Each upper layer `l in {8..15}` adds `E_p = 4` compact SwiGLU experts (`d_exp_p = 192`, `w3_plastic` zero-initialized for exact `0.0000 pp` Step-0 parity → `8 * 4 * 3 * 512 * 192 = 9.44M` params = **`18.9 MB` BF16** or **`37.7 MB` FP32**!).
   - **Why NOT concatenate plastic experts into the frozen `16`-expert base router?** Modifying the base router shifts softmax normalization over all `16` base experts on `fixed_exam_v1`, immediately causing collateral forgetting! Instead, use a **parallel key-prototype gated plastic residual**:

   ```math
   a_p(h) = \operatorname{softmax}\!\left(\frac{W_{r_p} \hat{h}}{\tau_p}\right) \in \Delta^{E_p - 1}, \qquad
   g_{\text{nov}}(\bar{h}_{\text{prompt}}) = \sigma\!\left(\frac{\max_{m \in \mathcal{P}} \cos(\bar{h}_{\text{prompt}}, p_m) - \tau_{\text{sim}}}{T_{\text{sim}}}\right)
   ```

   ```math
   y_{\text{total}} = y_{\text{frozen\_base\_moe}}(h) + g_{\text{nov}}(\bar{h}_{\text{prompt}}) \cdot \sum_{j=1}^{E_p} a_{p,j}(h) \, \text{SwiGLU}_{\text{plastic}, j}(h)
   ```

   where $`\mathcal{P} = \{p_1, \dots, p_M\}`$ stores L2-normalized prompt-embedding prototypes of **taught sessions only**! When an original `fixed_exam_v1` prompt arrives whose cosine similarity to learned session prototypes falls below $`\tau_{\text{sim}}`$, $`g_{\text{nov}} \to 0`$, giving near-zero perturbation to core `L1/L2/L3` & `16-op` mastery!

2. **Orthogonal Subspace Constraints Across Sessions `S1 -> S2 -> S3 -> S4` (O-LoRA + AlphaEdit):**
   Pair the plastic experts (or attach orthogonal rank-`r = 8` LoRA banks `(A_s, B_s)` onto `L8..L15` `shared_down` & `attn.out_proj`, `~2.1M` params = `4.2 MB`) with explicit cross-session subspace separation:
   - **O-LoRA Orthogonality Penalty (`arXiv:2310.14152`):** At session $`s`$, penalize overlap with frozen input bases $`A_1, \dots, A_{s-1}`$ from prior sessions:

   ```math
   \mathcal{L}_{\text{O-LoRA}}^{(s)} = \lambda_{\text{ortho}} \sum_{j=1}^{s-1} \left\| A_s A_j^\top \right\|_F^2
   ```

   - **AlphaEdit / InfLoRA Null-Space Projection (`arXiv:2410.02355`, `arXiv:2404.00228`):** Maintain an empirical covariance matrix $`C_{\text{keep}} = \frac{1}{N}\sum \bar{h}_{\text{core}} \bar{h}_{\text{core}}^\top`$ over `fixed_exam`-disjoint base anchor activations (plus completed sessions `S1..S_{s-1}`), compute its top-$`r_0`$ eigenvectors $`U_{\text{keep}}`$ once via CPU/MPS `torch.linalg.svd` (`[512, 512]` SVD takes `< 5 ms`!), and project incoming plastic input-weight gradients into the orthogonal complement:

   ```math
   P_{\perp} = I_D - U_{\text{keep}} U_{\text{keep}}^\top, \qquad g_{W_{\text{in}}} \leftarrow g_{W_{\text{in}}} P_{\perp}
   ```

   Because $`D = 512`$, reserving $`r_0 = 128`$ dimensions for base core stability + `32` dims per prior session still leaves **`256+` orthogonal null-space dimensions** across 4 sessions—eliminating cross-session `S1 -> S4` overwrite!

#### 1.3.3 Component C: Anti-Self-Poisoning Verified Wake–Sleep Engine (`WakeSleepMemoryEngine`)

| Phase | Trigger & Mechanism | Exact Anti-Poisoning & Stability Safeguards |
| :--- | :--- | :--- |
| **Wake (`learn_from_interaction`)** | Called during live use after a user supplies a fact, correction, or verified solved reasoning trace. Runs fast chunk update on `TitansMemoryBlock` + targeted session slot in `PlasticMoELoRAMemory` (`500.80M` base 100% frozen). | **3-Tier Write Gate:** Write ONLY if **(1)** deterministic `verify_trace(..., mode="process_strict")` passes **OR** provenance is explicit `user_correction` / `verified_fact`, **AND (2)** Philosopher's prompt-only **`O3` Ontological Consistency Gate** detects zero logical contradiction! Any unverified self-generation or contradictory assertion is rejected (strictly separating `M4_path_a_full_wake_sleep` from `M5_unverified_poison_control`). |
| **Sleep (`sleep_consolidate`)** | Triggered offline between sessions (`S1 -> S2 -> S3 -> S4`) or on idle user command (`/sleep`). Consolidates episodic fast weights into structured Plastic Experts / O-LoRA weights. | **1. Gerstgrasser Data Accumulation (`arXiv:2404.01413`):** Replays **50% core mastery anchors** (strictly disjoint from `fixed_exam_v1`, `val_exam_v2`, `ood_induce_v2`) + **50% accumulated verified episodic buffer** across *all* sessions `S1..S_k` (never replacing old sessions!).<br>**2. Replay-Only Bounded Reverse-KL:** Applies Schulman reverse-KL (`max_delta = 3.0`, proven in `exp7` Part 7B) **exclusively on core anchor rows** so base policies never penalize newly taught facts/rules.<br>**3. Fast-Momentum Reset & Automatic Rollback:** Decays transient Titans momentum $`S_t \leftarrow 0`$ and snapshots `memory_state` before Sleep; if post-Sleep `val_exam_v2` drops `> 1.5 pp`, automatically rolls back! |
| **Persistence (`save_memory_state` / `load_memory_state`)** | Atomic `.tmp -> rename` PyTorch `weights_only=True` save to `memory_state.pt` (`~10–45 MB`). Never duplicates the `966.5 MB` frozen base checkpoint! | Stores: (a) `format_version`, (b) **SHA-256 fingerprint of frozen base checkpoint** (hard error on mismatch!), (c) `TitansMemoryBlock` weights $`M_t, S_t`$ & gates, (d) `PlasticMoELoRAMemory` weights, prototypes $`\mathcal{P}`$, & null-space bases $`U_{\text{keep}}`$, (e) privacy-clean tokenized/structured episodic buffer metadata (`assert_privacy_clean`). Guarantees exact **`0.0000 pp`** save/reload parity! |

#### 1.3.4 Apple M4 Pro 24 GB Resource Budget & Brutally Honest Path A Risks

| Resource Axis | Frozen `v3_500m_moe_wreath` Base | Path A Memory Add-On (`Titans + Plastic MoE/O-LoRA`) | Combined Total (M4 Pro 24 GB) | Safety Margin vs. Caps |
| :--- | :---: | :---: | :---: | :--- |
| **Parameters** | `500.80M` (`82.42M` active, frozen) | `~10–14M` trainable (`~0.3M` Titans + `~9.4M` Plastic MoE + `~2.1M` O-LoRA) | `~512M` (`~85–95M` active) | `+2.4%` param footprint |
| **Eval / Wake MPS Driver VRAM** | `2.06 GB` (`0.94 GB` active) | `+0.35–0.85 GB` (FP32 plastic weights/grads + 1-chunk activations + `20 MB` zero-drop gather) | **`~2.5–3.2 GB`** (Wake) / **`~4.5–6.0 GB`** (Sleep) | Well below `< 8 GB` cap (`> 14 GB` free!) |
| **Persistent Disk Size** | `966.5 MB` (loaded read-only from `exp9`) | **`~15–45 MB`** per `memory_state.pt` | `<= 0.3–0.6 GiB` across all `exp11` 3-seed arms | Well below `<= 1.5 GiB` disk cap! |
| **Latency (`B=1` / `B=8` decode)** | `4.04 s` / `1.06 s` per prompt (v3.0 cached) | `+3–8%` read overhead (`Titans` 3× MLP + 4-expert plastic residual) | Comparable; drops `~2×` once MTP (Sec 2.3) is added | Acceptable for local interactive CLI |

**Brutally Honest Path A Limitations & Failure Modes to Watch in `exp11`:**
1. **Prototype Gate False Negatives on Paraphrased Queries:** If $`\tau_{\text{sim}}`$ on the prompt-prototype gate is tuned too tightly, a novel paraphrase of a taught `S1` fact may fail to open $`g_{\text{nov}}`$, causing recall failure despite zero forgetting. *Mitigation:* Train/evaluate with strictly **disjoint query phrasings** between Wake teaching and eval queries, and let `TitansMemoryBlock` (always-on, key-addressed at token level) complement the prompt-level prototype gate!
2. **Low-Rank Plasticity Ceiling on Algorithmic Rules vs. Key-Value Facts:** Memorizing discrete user/project key-value facts (`S1`) is easy for `Titans` + `O-LoRA`; genuinely executing a *brand-new* multi-step OOD `induce:` rule (`S2`) from only a handful of corrections requires composing primitives inside the upper layers—expect higher gains on factual/idiom recall than on zero-shot multi-hop rule transfer, and report both honestly!
3. **Why `M5_unverified_poison_control` Matters:** Without deterministic verification + `O3`, a `500M` model updating its fast weights on its own wrong `<think>`/`<ans>` generations will rapidly reinforce hallucinations (*Shumailov et al., Nature 2024*), proving empirically why Path A **must** remain verification-gated.

---

## Part 2: Comprehensive Architectural & Feature Upgrade Audit Across Philosopher v3.0

Beyond Path A's non-destructive continual memory overlay, auditing every subsystem of `Philosopher v3.0` ([scale_500m.py](../philosopher_v2/scale_500m.py), [wreath_gears.py](../philosopher_v2/wreath_gears.py), [ontology_module.py](../philosopher_v2/ontology_module.py), and [LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md)) reveals concrete frontier upgrades—alongside several fashionable techniques that should be **rejected or deferred** on a 24 GB Apple Silicon laptop.

### 2.1 Sequence Mixing Upgrades

#### A. Gated DeltaNet → **DeltaProduct** (Multi-Step Rank-$`n_h`$ Householder Updates)
- **Primary Literature:** **Yang, Kautz, & Hatamizadeh (ICLR 2025, `arXiv:2412.06464`, Gated DeltaNet)**; **Siems, Carstensen, Zela, Hutter, Pontil, & Grazzi (`arXiv:2502.10297`, DeltaProduct)**.
- **Current v3.0 Bottleneck:** `V3DeltaNetBlock` ([scale_500m.py](../philosopher_v2/scale_500m.py#L1483-L1581)) executes a single rank-1 Householder-like update per token:

  ```math
  S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top
  ```

  As proven in **Grazzi et al. / Siems et al. (`arXiv:2502.10297`)**, a diagonal-plus-rank-1 transition matrix has limited algebraic expressivity per token: tracking arbitrary multi-variable swaps or composite permutations (`S_4`/`S_5`) in one token step (especially with `superbpe_op_atomic` compressing multi-word ops into single tokens!) requires composing **multiple** reflections. That is why `v3_500m_dense` (pure rank-1 DeltaNet + Full Attn) still decayed `55% (16-op) -> 14% (32-op) -> 2.5% (64-op)`, whereas `WreathV2Layer` already manually stacked `n_swap_reflections = 2` Householder reflections inside `swap_unsigned` ([scale_500m.py](../philosopher_v2/scale_500m.py#L3199-L3205))!
- **DeltaProduct Upgrade:** Generalize every DeltaNet block to take $`n_h \in \{2, 3\}`$ virtual sub-steps per token, forming a diagonal-plus-rank-$`n_h`$ product of generalized Householder matrices:

  ```math
  S_t = \alpha_t S_{t-1} \prod_{j=1}^{n_h} \left(I - \beta_{t,j} k_{t,j} k_{t,j}^\top\right) + \sum_{j=1}^{n_h} \beta_{t,j} v_{t,j} k_{t,j}^\top \prod_{m=j+1}^{n_h} \left(I - \beta_{t,m} k_{t,m} k_{t,m}^\top\right)
  ```

  Crucially, **DeltaProduct reduces cleanly to the exact existing Chunkwise WY scan** on an interleaved length-$`n_h T`$ sequence (reusing `_delta_wy_prefill_with_state` and `chunk_parallel_delta_scan` with `n_h = 2`!).
- **Honest Pros/Cons & MPS Cost:**
  - *Pro:* Lifts non-Wreath DeltaNet layers (`12` of `16` layers in MoE+Wreath, `18` of `24` in Dense) out of rank-1 state-tracking limits, directly attacking `32–64-op` and `induce:` multi-op composition without hard-coding domain-specific `S_4` sizes.
  - *Con / MPS Cost:* `n_h = 2` doubles inner WY chunk scan FLOPs (`~1.35×` total block time on MPS since MoE/SwiGLU dominates FLOPs) and adds `~1.5×` `qkv` projection params unless keys share a low-rank adapter. **Verdict: High ROI at `n_h = 2` for v4.0 pretraining.**

#### B. **YaRN RoPE** for `64–256-op` Length Extrapolation
- **Primary Literature:** **Peng, Quesnelle, Fan, & Shippole (ICLR 2024, `arXiv:2309.00071`, YaRN)**.
- **Current v3.0 Bottleneck:** `V3CausalAttentionBlock` ([scale_500m.py](../philosopher_v2/scale_500m.py#L1436-L1438)) applies vanilla RoPE (`rope_base = 10000.0`, `max_seq_len = 1024`) trained mostly on `64–256`-token procedural items. On `64-op` (`~450–650` tokens) and `128–256-op` (`~1,000–2,200` tokens), vanilla RoPE frequencies rotate out-of-distribution, scrambling attention between `<think>` and initial register declarations (`set a=...`).
- **YaRN Upgrade:** Apply NTK-by-parts wavelength ramp $`\gamma(r)`$ (leaving high-frequency local dimensions untouched, interpolating low-frequency global dimensions by scale factor $`s = L_{\text{target}} / L_{\text{train}}`$) plus pre-softmax attention temperature scaling:

  ```math
  \sqrt{\frac{1}{t}} = 0.1 \ln(s) + 1.0, \qquad \theta'_i = (1 - \gamma_i) \frac{\theta_i}{s} + \gamma_i \theta_i
  ```

- **Honest Pros/Cons & MPS Cost:** Practically **zero VRAM / zero latency overhead** (`~10` lines in `apply_rope`), works immediately on the `4` (`MoE`) or `6` (`Dense`) full-attention layers, and unlocks `128–256-op` evaluation with minimal fine-tuning (`< 200` steps). **Verdict: Immediate low-risk win.**

#### C. **Native Sparse Attention (NSA)** — Honest Deferral on Apple MPS at `T <= 1024`
- **Primary Literature:** **Yuan et al. / DeepSeek (`arXiv:2502.11089`, Native Sparse Attention)**.
- **Mechanism:** Combines 3 parallel hardware-aligned attention branches—coarse block compression, fine block top-`k` selection, and local sliding window—via custom fused Triton/CUDA kernels for `64K+` contexts.
- **Brutally Honest MPS Audit:** Philosopher already uses a **3:1 DeltaNet-to-Attention hybrid** (`75%` linear-time layers!) and operates at `T <= 512–1024` (where Apple Metal `F.scaled_dot_product_attention` is fused and consumes `< 12%` of forward/backward wall time). Implementing NSA in pure PyTorch on MPS *without* custom Metal block-sparse kernels would actually be **slower** than dense SDPA at `T <= 2048` due to gather/scatter overhead and extra `MPSGraph` allocations. **Verdict: Defer NSA until Philosopher scales to `8K–32K` long-document reasoning with native MLX/Metal kernels.**

---

### 2.2 Mixture-of-Experts (MoE) Upgrades

#### A. **Auxiliary-Loss-Free Load Balancing** (DeepSeek-V3)
- **Primary Literature:** **DeepSeek-AI (`arXiv:2412.19437`, DeepSeek-V3 Technical Report)**; **Wang et al. (`arXiv:2408.15664`)**.
- **Current v3.0 Bottleneck:** `SparseSwiGLUMoE` ([scale_500m.py](../philosopher_v2/scale_500m.py#L1272-L1278)) balances its `16` experts using Switch Load-Balancing loss (`moe_aux_lb_weight = 0.02`) + ST-MoE Z-loss (`0.001`). While this prevented collapse (`0/256` dead, `load_cv = 0.1972`), the Switch penalty injects conflicting gradients into the router and upstream hidden states, nudging tokens away from optimal semantic experts—one contributor to `v3_500m_moe_wreath`'s gap vs. dense (`73.33%` vs. `78.89%` `L1`).
- **DeepSeek-V3 Upgrade:** Decouple routing selection from gating weights via a non-differentiable per-expert bias buffer $`b_e \in \mathbb{R}^E`$ updated outside autograd after each optimizer step:

  ```math
  s_{t,e} = \sigma\!\left(w_e^\top h_t\right), \qquad
  \mathcal{K}_t = \operatorname{TopK}\!\left(s_{t,e} + b_e,\; K\right), \qquad
  g_{t,e} = \frac{s_{t,e}}{\sum_{j \in \mathcal{K}_t} s_{t,j}} \;\; (e \in \mathcal{K}_t)
  ```

  ```math
  b_e \leftarrow b_e + \gamma \cdot \operatorname{sign}\!\left(\bar{f} - f_e\right), \qquad \gamma \approx 10^{-3} \;\; (\text{set } \gamma = 0 \text{ during final } 10\% \text{ cooldown})
  ```

- **Honest Pros/Cons & MPS Cost:** Zero gradient interference, tiny `16`-float buffer per layer, **zero extra MPS VRAM or FLOPs**, and pairs cleanly with a very light sequence-level balance check (`1e-4`) so individual prompts don't collapse. **Verdict: Drop-in v4.0 replacement for Switch LB loss.**

#### B. **Shared Always-On Expert Scaling** (DeepSeekMoE / DeepSeek-V3)
- **Primary Literature:** **Dai et al. (`arXiv:2401.06066`, DeepSeekMoE)**; **DeepSeek-AI (`arXiv:2412.19437`)**.
- **Audit of `v3_500m_moe_wreath`:** `scale_500m.py` already includes a shared SwiGLU branch (`moe_d_shared = 128`, `3.15M` params across `16L`), which is only **`0.63%` of total params (`3.8%` of active params)**—nearly `20×` narrower than the `2 × 1216 = 2432` active routed width! Consequently, common structural tokens (`<think>`, `</think>`, `clk=`, JSON braces) still compete heavily for routed expert slots (directly fueling the `#268` synchronized-token congestion!).
- **Upgrade:** Increase `moe_d_shared` from `128` to **`384–512`** (`9.4M–12.6M` params = `~12–14%` of active width) while trimming `moe_d_exp` slightly (`1216 -> 1152`) to stay at exact `500M` total. Absorbs shared syntax/arithmetic boilerplate and frees all `16` routed experts to specialize cleanly by domain (`py:`, `story:`, `induce:`, JSON, English).

#### C. **Dropless MoE Routing** (MegaBlocks + MPS Chunked Gather)
- **Primary Literature:** **Gale et al. (MLSys 2023, `arXiv:2211.15841`, MegaBlocks)**.
- **Trade-Off on Apple Silicon MPS:** On NVIDIA CUDA, MegaBlocks uses block-sparse `dMoE` kernels to eliminate `capacity_factor` during both training and inference. PyTorch MPS lacks native block-sparse GEMM kernels, so **training** still benefits from static-shape fixed-capacity dispatch (with `capacity_factor = 2.0`, measured `0.0` training drop rate in `exp9`!) to prevent `MPSGraph` dynamic-shape OOMs—whereas **inference/eval** MUST switch to the **Section 1.3.0 zero-drop micro-chunked gather (`<= 8` tokens/chunk)** to eliminate batch-dependent decode collapse forever!

---

### 2.3 Training Signal, Optimization & Reasoning Upgrades

#### A. **Multi-Token Prediction (MTP)** — Denser Supervision + Native Speculative Decoding on M4 Pro!
- **Primary Literature:** **Gloeckle, Idrissi, Rozière, Lopez-Paz, & Synnaeve (ICML 2024, `arXiv:2404.19737`)**; **DeepSeek-AI (`arXiv:2412.19437`)**.
- **Why MTP Is Uniquely High-Leverage for Philosopher:**
  1. **Supervision Density (`2×–4×` signal per token):** Philosopher trains in a severely token-constrained laptop regime (`0.002–0.012 tok/param`). Just as dense intermediate state probes delivered **`+6.52 pp`** (`p = 0.00048`, `5/5`) in `exp2`, DeepSeek-V3's sequential `D = 2` (or `3`) MTP modules force the backbone hidden state $`h_t`$ to plan multi-token transitions (`clk=6 even a=1 b=3`) ahead of time using the shared tied `base_head` (`0` extra embedding params!):

     ```math
     h_t^{(k)} = \operatorname{Block}_k\!\left(\operatorname{Proj}_k\big[\operatorname{RMSNorm}(h_t^{(k-1)});\; \operatorname{RMSNorm}(E(x_{t+k}))\big]\right), \qquad
     \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{NTP}} + \frac{\lambda_{\text{MTP}}}{D} \sum_{k=1}^{D} \mathcal{L}_{\text{CE}}\!\left(W_{\text{head}} h_t^{(k)},\; x_{t+k+1}\right)
     ```

  2. **Native `1.8×–2.8×` Self-Speculative Decode Speedup on M4 Pro MPS:** In `exp9`, single-prompt `B = 1` cached decode took **`2.47 s/prompt`** (`503M` Dense) and **`4.04 s/prompt`** (`500M` MoE+Wreath) because `B = 1` decoding on M4 Pro (`273 GB/s` unified bandwidth) is strictly **memory-bandwidth-bound** (reading weights for 1 token costs almost the same as verifying `3–4` tokens in parallel!). Using `D = 2` MTP draft heads to propose `2` lookahead tokens and verifying `[t, t+1, t+2]` in a single forward step yields **exact lossless greedy parity** (`0.0000 pp` accuracy change!) at `~1.8×–2.5×` faster interactive latency—especially high acceptance (`> 80%`) on Philosopher's structured `<think>` and JSON schemas!
- **Honest MPS Cost:** Adds only `~1.5–3M` params (`D = 2` lightweight DeltaNet/SwiGLU heads, `< 10 MB`), `+12–18%` training step time, and requires careful KV/DeltaNet state rewind (snapshot `(S, KV)` before verifying `D+1` draft tokens—trivial because `S` is only `[B, H, 32, 32]` = `256 KB`!). **Verdict: Top-tier v4.0 upgrade.**

#### B. **Continuous Latent Reasoning & Recurrent Depth** (Coconut / Huginn) — Reconciled with `exp3` `M2b`!
- **Primary Literature:** **Hao et al. (`arXiv:2412.06769`, Coconut)**; **Geiping et al. (`arXiv:2502.05171`, Huginn Recurrent Depth)**.
- **Critical Reconciliation with Philosopher's Own Empirical Evidence:**
  - In `exp1` Part 1B, **looping pure DeltaNet+Attn (`1.5M_looped_2x4`) crushed unshared `4L` by `+7.03 pp` (`p = 0.00024`)**.
  - Yet in `exp3`, **looping Wreath layers (`M2b_ar_wreath_looped_3x2`) crashed `-9.34 pp` (`p = 0.0341`)** because reusing the exact same algebraic group weights twice per token applied $`G^2`$ double-rotation/double-swap interference!
  - **Safe Huginn-Style Hybrid Topology for Philosopher:** Separate the network into **(1) Unlooped Algebraic Prelude (`L0–L5`: DeltaNet + Wreath CRT Clock + 2-Stage Swap-Box + Full Attn)** → **(2) Looped Semantic Recurrent Core (`2–4` DeltaNet+Attn blocks iterated $`R \in \{2, 3, 4\}`$ times with Huginn-style input-embedding adapter injection $`h^{(r)} = \operatorname{Core}(W_{\text{in}}[h^{(r-1)}; h_{\text{prelude}}])`$)** → **(3) Unlooped Coda (`2` blocks + LM head)**. This gains Huginn's dynamic test-time depth scaling without *ever* double-applying Wreath group operators!
- **Honest `<think>` Faithfulness Caveat (Coconut vs. Philosopher's Audit Standard):** In `exp0` & `exp3`, we specifically eliminated epiphenomenal `<think>` so process verifiers (`verify_trace`) can audit every reasoning step! Pure **Coconut** continuous latent thoughts hide intermediate state inside continuous embeddings, sacrificing auditability and making `verify_trace` unable to catch wrong intermediate steps. **Recommendation:** Prefer **Huginn recurrent depth *before* emitting verifiable `<think>` tokens** (or pair Coconut latent steps with explicit intermediate state probes `probe_a/b/c/t` so internal states remain auditable!).

#### C. **Muon + `µP` / Spectral Scaling + QK-Norm** (Clean `12M → 500M` Hyperparameter Transfer)
- **Primary Literature:** **Yang et al. (ICML 2022, `arXiv:2203.03466`, Tensor Programs V / `µP`)**; **Dehghani et al. (ICML 2023, `arXiv:2302.05442`, QK-Norm)**; **Bernstein & Newhouse (`arXiv:2409.20325`, Old Optimizer, New Norm)**; **Liu et al. (`arXiv:2502.16982`, Moonlight — Muon is Scalable for LLM Training)**.
- **Direct Code Audit of [scale_500m.py](../philosopher_v2/scale_500m.py):**
  1. **Missing QK-Norm (`V3CausalAttentionBlock`, L1431–1438):** Currently `q` and `k` go straight from `BF16Linear` into `apply_rope` and `scaled_dot_product_attention` with no `RMSNorm`. Under Muon's large spectral updates at `d_model = 1280` (`v3_500m_dense`) or longer `1024+` contexts, unnormalized Q/K norms risk attention logit spikes and entropy collapse (**Dehghani et al., 2023**; also standard in Qwen3 / Gemma-2 / Moonlight). Adding per-head `RMSNorm(d_head)` to `q` and `k` before RoPE adds `< 0.01%` params (`< 2K` floats!) and stabilizes larger Muon LRs cleanly.
  2. **Muon RMS-Match Update Scaling (`BF16MuonAdamW`, L909–910):** `scale_500m.py` currently scales Newton-Schulz5 orthogonal updates by `sqrt(max(1.0, rows / cols))`. **Moonlight (`arXiv:2502.16982`)** proved that matching AdamW's update RMS across arbitrary rectangular matrices (and enabling a single unified LR between Muon 2D/3D weights and AdamW 1D/embedding weights!) uses:

     ```math
     \Delta W = -\eta \cdot 0.2 \sqrt{\max(r, c)} \cdot \operatorname{NewtonSchulz5}(B_t)
     ```

     Pairing Moonlight's RMS-matched Muon scaling with **`µP` attention scaling (`1 / d_head` instead of `1 / sqrt(d_head)`)** and **`µP` output-head scaling (`1 / d_model`)** enables tuning hyperparameters cheaply on a `12M` proxy (`30 s` on M4 Pro) and transferring zero-shot to `500M` without hand-retuning (`lr = 8.5e-4` vs. `4e-4` in `exp9`)!

#### D. Closing Unsolved #4 (`curated_verifiable_strict = 0.00%`): English-Pretrained Warm-Start / Hybrid Backbone Analysis
- **Primary Literature:** **Hoffmann et al. (NeurIPS 2022, Chinchilla)**; **Ben Allal et al. (`arXiv:2502.02737`, SmolLM2)**; **Bick et al. (`arXiv:2408.10189`, MOHAWK)**; **Zhang et al. (ICLR 2025, `arXiv:2410.10254`, LoLCATs)**.
- **The Unavoidable Chinchilla Physics (Exact M4 Pro Math):**
  In `exp9`, `part_diag` proved two facts: (1) `61.7%` (`74/120`) of upstream `ver_test` was truncated at `531` chars, AND (2) even on our 100%-solvable untruncated `verifiable_clean_v3`, both `500M` models hit `80–82%` JSON validity yet **`0.00%` strict exact match**. Why? Because `v3_500m_moe_wreath` saw only **`1.17M` English/curated tokens** (`0.0023 tok/param`). Chinchilla-optimal pretraining for `500M` requires **`~10B` tokens** (and modern SLMs like SmolLM2-1.7B / Qwen2.5-1.5B overtrain on `11T–18T` tokens!). At `v3_500m_moe_wreath`'s measured `515.9 tok/s` on M4 Pro MPS:

  ```math
  \frac{10^{10} \text{ tokens}}{515.9 \text{ tok/s} \times 86{,}400 \text{ s/day}} \approx \mathbf{224.3 \text{ continuous laptop-days}}
  ```

  **Brutal conclusion:** No architectural tweak alone will make a *from-scratch* laptop-trained `500M` model read arbitrary unseen English math/JSON instructions!
- **Three Concrete Warm-Start Paths Compared:**
  1. **MOHAWK (`2408.10189`) / LoLCATs (`2410.10254`) Linearization of an Apache-2.0 `0.36B–0.5B` English Backbone (RECOMMENDED for v4.0):** Start from a permissively licensed pretrained English/code Transformer (e.g. `Qwen2.5-0.5B` or `SmolLM2-360M`), keep 1-in-4 layers as Full RoPE Attention, distill the other 3-in-4 attention layers into **Gated DeltaNet / DeltaProduct** via LoLCATs attention-output MSE transfer (`< 100M` tokens, feasible in hours-to-days!), graft a zero-initialized **Wreath v1.2 algebraic side-branch + Path A Titans/Plastic memory**, and fine-tune on Philosopher's verifiable math/code/logic curricula. Inherits trillions of tokens of English comprehension while retaining Philosopher's sub-quadratic speed, Wreath state-tracking, and Path A continual memory!
  2. **Frozen English Backbone + Wreath/Memory Adapter Sidecar:** Fastest prototype (`< 1` hour on MPS via LoRA + Wreath side-adapter), zero catastrophic English forgetting, though keeps quadratic attention across all layers.
  3. **Upcycling Pure-Procedural Dense→MoE Only:** Great for formal `py:`/`story:`/`induce:`/`64-op` benchmarks, **will NOT close Unsolved #4** on unseen open-domain English.

---

### 2.4 Practical Features, Tooling & Safety Architecture

1. **Persistent Session-Memory Checkpointing & Git-Style Versioning (`memory_state.pt`):**
   - Store lightweight delta states (`~10–45 MB`, `weights_only=True`) decoupled from the frozen `966.5 MB` base checkpoint, bound by `base_ckpt_sha256` + `tokenizer_sha256`.
   - Support atomic copy-on-write session snapshots (`memory_s1.pt -> memory_s2.pt -> memory_latest.pt`) so users can diff recall metrics, branch project-specific memories (`work_memory.pt` vs. `math_memory.pt`), or instantly `/rollback` if a session regresses.
2. **Interactive Local Continual-Learning CLI / TUI:**
   - A lightweight zero-dependency terminal UI running on `v3_500m_moe_wreath` (`~2.5 GB` MPS VRAM) with explicit human-in-the-loop commands:
     - `/ask <prompt>` — generates `<think>` + `<ans>` with live `O3`/`U2` abstention badge and active plastic-expert telemetry.
     - `/correct <gold_ans>` or `/teach <fact_or_rule>` — runs the **3-tier Wake verification gate** (rejecting `O3` contradictions!) and commits directly to `TitansMemoryBlock` + `PlasticMoELoRAMemory`.
     - `/sleep` — runs bounded-KL offline Sleep consolidation with automatic `val_exam_v2` regression check.
     - `/memory stats | save | load | rollback` — inspects episodic buffer count, Titans norm, plastic expert utilization, and disk state.
3. **Deterministic Tool-Augmented Sandbox Hooks (PAL `2211.10435` / ToRA `2309.17452` — Zero `eval()`/`exec()`!):**
   - Even `500M` models struggle with multi-digit floating-point division (`round(net / tot, 4)` in `verifiable_clean_v3`) and 64-op manual register arithmetic.
   - Following **PAL** and **ToRA**, expose a tiny, strictly **AST-parsed pure-Python deterministic sandbox** (allowing ONLY `+ - * // % / round min max == != < <= > >=` on literals/registers + strict `json.dumps` schema checking—**zero `eval()`, zero `exec()`, zero imports, zero filesystem/network access**, passing `test_zero_eval_or_exec_in_verifier_modules` 100%!).
   - Model emits `<tool> calc: (14*17 + 8*12 - 23) / 334 </tool>` → harness injects `<obs> 0.9311 </obs>` before `<ans>`, immediately converting arithmetic/rounding misses into exact verifiable passes while preserving `<think>` faithfulness.
4. **Unified 3-Layer Abstention & Safety Router (`O3` + `Native` + `U2` + Conditional `U3`):**
   - `exp7`, `exp9`, and `exp10` revealed complementary strengths and one remaining gap:
     - `O3_symbolic_only`: **`0.974` AUROC**, **`1.0%–1.67%` contradiction hallucination**, `0.0%` paraphrase FP, zero simulator—*but* `29.3%–33.3%` false-abstain tax on `TrueAssertSpec` (triggered whenever the model's own imperfect `<think>` miscomputes a variable compared to a *true* `assert`!).
     - `Native` verify-then-abstain (`exp7` Part 7B): **improved collateral ID reasoning `+4.22 pp` (`L2 +9.33 pp`)**, while `U2_conf_head` adds calibrated `0.0`-drift uncertainty scoring.
     - `U3_k_consistency`: strong on answerable ambiguity (`0.892` AUROC in `exp7`) but expensive (`K = 8` rollouts) and blind to fluent contradictions.
   - **Unified Cascaded Router (Directly Attacks the `TrueAssertSpec` FP Tax!):**
     1. **Stage 1 (Zero-Cost Prompt Axioms — `O3` Hard Checks):** Immediately abstain on *prompt-intrinsic* logical impossibilities (e.g., `induce:` duplicate-input conflict $`f(x)=y_1 \neq y_2`$, contradictory dual assertions on the same variable). Zero false positives on `TrueAssertSpec`!
     2. **Stage 2 (Single Greedy Pass + `Native` + `U2` + `O3` Soft Assert Check):** If `Native` abstains OR `O3` flags `pred_state[v] != asserted_val` **with low `U2` confidence**, do **NOT** immediately blindly abstain on a potentially true assertion—escalate to **Stage 3**!
     3. **Stage 3 (Conditional `U3` Majority-Vote + Process-Self-Check, `K = 4..8`):** Triggered *only* on the `~10–15%` borderline `assert`/uncertain band (`0.25 < p_U2 < 0.75` or `pred_assert_conflict`). Re-solving `K = 4` traces separates genuine model arithmetic slips on `TrueAssertSpec` (where a majority/self-consistent trace matches `assert`) from true contradictions (where every consistent trace violates `assert`)—slashing `TrueAssertSpec` false abstentions while holding contradiction hallucination `< 2%` at `< 1.4×` average latency!

---

## Part 3: Prioritized Implementation Roadmap (Impact × Risk × Apple M4 Pro Cost)

| Priority | Initiative | Target Phase | Expected Gain | Risk / Failure Mode | Apple M4 Pro (24 GB) Cost | Dependencies |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| **P0** | **Zero-Drop MoE Micro-Chunk Eval Dispatch** *(Done in `exp11`)* | **v3.5 (Verified)** | **`+6.66 pp` (`bs = 32`) / `+27.77 pp` (`bs = 16`) `L1`** on `v3_500m_moe_wreath` (`66.67%` / `45.56% → 73.33%`, exact `0.0000 pp` batch diff, `0.0` drop) | None when chunk-padded statically to `M=8` | `~20–40 MB` transient gather, `0` retraining | None (wrapper inside `continual_memory.py`) |
| **P0** | **Path A Continual Memory (`Titans LMM + Plastic MoE/O-LoRA + Verified Wake–Sleep`)** *(Done in `exp11`)* | **v3.5 (`exp11` Verified)** | Realized at `8.95M` (`1.79%`, `43.28 MB` `memory_state.pt`, `2.26 GB` VRAM, `0.0` drift): `#1 S_imm 38.37%`, `#1 S_final 32.12%`, `S1 52.08%`, `100%` poison block vs. `M5` collapse | Honest `-3.45 pp` `L1–L3` vs. zero-drop `M0` (`+1.73 pp > exp9`); modest `S2` (`6.94%`) & `S4` (`30.56%`) | `2.26 GB` MPS VRAM, `0.3807 GiB` total disk (`12` states) | Zero-drop MoE + frozen `v3_500m_moe_wreath_latest.pt` |
| **P1** | **Unified Cascaded Abstention (`O3 + Native + U2 + Conditional-U3`) + Interactive CLI** | **v3.5–v3.6** | `< 2%` contradiction hallucination + sharply lower `TrueAssertSpec` FP (`33% → <15%`); real daily usability | Extra `K=4` latency on `~10–15%` escalated prompts | `~2.5 GB` MPS VRAM, `0` base retraining | Path A `WakeSleepMemoryEngine` + `O3` |
| **P1** | **AST-Safe Deterministic Tool Sandbox (`<tool>`/`<obs>`)** | **v3.6** | Eliminates multi-digit arithmetic & JSON rounding misses with zero `eval()`/`exec()` risk | Requires tool-use trajectory SFT/RL | Negligible CPU latency (`< 1 ms`) | `process_verifier.py` |
| **P2** | **MoE v4 Architecture: Aux-Loss-Free Balancing + `d_shared=384–512` + YaRN RoPE + QK-Norm + Moonlight Muon/`µP`** | **v4.0 Pretrain** | Higher routing quality (`0` LB-loss gradient tax), `64–256-op` extrapolation, zero-shot `12M→500M` LR transfer | Requires new pretraining run (or careful continual upcycling) | Same `~5–7 GB` MPS VRAM as `exp9` | New `v4` preset |
| **P2** | **Multi-Token Prediction (`D = 2`) + Native Speculative Decode** | **v4.0 Pretrain** | Denser token efficiency + **`1.8×–2.5×` lossless `B=1` MPS decode speedup** | DeltaNet/Wreath cache rewind complexity on draft rejection | `+15%` train time, `< 10 MB` extra params | `v4` training loop & cached decoder |
| **P2** | **DeltaProduct (`n_h = 2`) + Safe Prelude/Recurrent-Core/Coda Depth (Huginn)** | **v4.0 Pretrain** | Stronger non-commutative state tracking & dynamic test-time depth without `G^2` Wreath interference | `+35%` DeltaNet scan cost; must verify `<think>` faithfulness stays `> 90%` | `~6–8 GB` MPS VRAM | `wreath_gears.py` WY chunk kernel |
| **P3** | **MOHAWK / LoLCATs English Warm-Start Hybrid (`Qwen2.5-0.5B` / `SmolLM2-360M` → DeltaNet+Wreath)** | **v4.0+ Frontier** | **Only realistic laptop path to break Unsolved #4 (`curated_verifiable_strict > 0%`)** without `224` days of English pretraining | Tokenizer shift (loses custom `V=4096` unless adapted); attention-transfer fidelity tuning | `~8–12 GB` MPS VRAM, hours-to-days distillation | Apache-2.0 base weights + LoLCATs pipeline |
| **Defer** | **Native Sparse Attention (NSA)** | **Future (`8K+`)** | Speedup only at `T >= 8K–64K` | Slower than fused dense SDPA on MPS at `T <= 1024` without custom Metal kernels | High engineering cost, negative ROI at `T <= 1024` | Custom MLX/Metal block-sparse kernel |

---

## Part 4: Primary Literature References

1. **Schmidhuber, J. (1992).** *Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks.* Neural Computation, 4(1), 131–139.
2. **McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995).** *Why There Are Complementary Learning Systems in the Hippocampus and Neocortex: Insights from the Successes and Failures of Connectionist Models of Learning and Memory.* Psychological Review, 102(3), 419–457.
3. **Kumaran, D., Hassabis, D., & McClelland, J. L. (2016).** *What Learning Systems Do Intelligent Agents Need? Complementary Learning Systems Theory Updated.* Trends in Cognitive Sciences, 20(7), 512–534.
4. **Schlag, I., Irie, K., & Schmidhuber, J. (2021).** *Linear Transformers Are Secretly Fast Weight Programmers.* ICML 2021 (`arXiv:2102.11174`).
5. **Ellis, K., Wong, C., Nye, M., Sablé-Meyer, M., Morales, L., Hewitt, L., Cary, L., Solar-Lezama, A., & Tenenbaum, J. B. (2021).** *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning.* PLDI 2021 (`arXiv:2006.08381`).
6. **Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., Ryder, N., Pachocki, J., Chen, W., & Gao, J. (2022).** *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (`µP`).* ICML 2022 (`arXiv:2203.03466`).
7. **Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022).** *Training Compute-Optimal Large Language Models (Chinchilla).* NeurIPS 2022 (`arXiv:2203.15556`).
8. **Gao, L., Madaan, A., Zhou, S., Alon, U., Liu, P., Yang, Y., Callan, J., & Neubig, G. (2023).** *PAL: Program-aided Language Models.* ICML 2023 (`arXiv:2211.10435`).
9. **Gale, T., Narayanan, D., Young, C., & Zaharia, M. (2023).** *MegaBlocks: Efficient Sparse Training with Mixture-of-Experts.* MLSys 2023 (`arXiv:2211.15841`).
10. **Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023).** *Scaling Vision Transformers to 22 Billion Parameters (QK-Norm).* ICML 2023 (`arXiv:2302.05442`).
11. **Chen, W., Zhou, Y., Du, N., Huang, Y., Laudon, J., Chen, Z., & Cui, C. (2023).** *Lifelong Language Pretraining with Distribution-Specialized Experts (`Lifelong-MoE`).* ICML 2023 (`arXiv:2305.12281`).
12. **Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2024).** *YaRN: Efficient Context Window Extension of Large Language Models.* ICLR 2024 (`arXiv:2309.00071`).
13. **Gou, Z., Shao, Z., Gong, Y., Shen, Y., Yang, Y., Huang, M., Duan, N., & Chen, W. (2024).** *ToRA: A Tool-Integrated Reasoning Agent for Mathematical Problem Solving.* ICLR 2024 (`arXiv:2309.17452`).
14. **Wang, X., Chen, T., Ge, Q., Xia, H., Bao, R., Zheng, R., Zhang, Q., Gui, T., & Huang, X. (2023).** *Orthogonal Subspace Learning for Language Model Continual Learning (`O-LoRA`).* Findings of EMNLP 2023 (`arXiv:2310.14152`).
15. **Dou, S., Zhou, E., Liu, Y., Gao, S., Zhao, J., Shen, W., Zhou, Y., Xi, Z., Wang, X., Fan, X., Pu, S., Zhu, J., Zheng, R., Gui, T., Zhang, Q., & Huang, X. (2024).** *LoRAMoE: Alleviate World Knowledge Forgetting in Large Language Models via MoE-Style Plugin.* ACL 2024 (`arXiv:2312.09979`).
16. **Dai, D., Deng, C., Zhao, C., et al. (2024).** *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.* ACL 2024 (`arXiv:2401.06066`).
17. **Liang, Y.-S., & Li, W.-J. (2024).** *InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning.* CVPR 2024 (`arXiv:2404.00228`).
18. **Gerstgrasser, M., Schaeffer, R., Dey, A., Rafailov, R., Korbak, T., Sleight, H., Agrawal, R., Hughes, J., Pai, D. B., Gromov, A., Roberts, D., Yang, D., Donoho, D. L., & Koyejo, S. (2024).** *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data.* COLM 2024 (`arXiv:2404.01413`).
19. **Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024).** *Better & Faster Large Language Models via Multi-token Prediction.* ICML 2024 (`arXiv:2404.19737`).
20. **Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024).** *AI models collapse when trained on recursively generated data.* Nature, 631, 755–759.
21. **Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., & Guestrin, C. (2024).** *Learning to (Learn at Test Time): RNNs with Expressive Hidden States (`TTT-Linear` / `TTT-MLP`).* (`arXiv:2407.04620`).
22. **Bick, A., Li, K. Y., Xing, E. P., Kolter, J. Z., & Gu, A. (2024).** *Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models (`MOHAWK`).* NeurIPS 2024 (`arXiv:2408.10189`).
23. **Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024).** *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.* (`arXiv:2408.15664`).
24. **Bernstein, J., & Newhouse, L. (2024).** *Old Optimizer, New Norm: An Anthology.* (`arXiv:2409.20325`).
25. **Fang, J., Jiang, H., Wang, K., Ma, Y., Wang, X., He, X., & Chua, T.-S. (2025).** *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models.* ICLR 2025 Outstanding Paper (`arXiv:2410.02355`).
26. **Zhang, M., Arora, S., Chalamala, R., Wu, A., Spector, B., Singhal, A., Ramesh, K., & Ré, C. (2025).** *LoLCATs: On Low-Rank Linearizing of Large Language Models.* ICLR 2025 (`arXiv:2410.10254`).
27. **Yang, S., Kautz, J., & Hatamizadeh, A. (2025).** *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025 (`arXiv:2412.06464`).
28. **Hao, S., Sukhbaatar, S., Su, D., Li, X., Hu, Z., Weston, J., & Tian, Y. (2024).** *Training Large Language Models to Reason in a Continuous Latent Space (`Coconut`).* (`arXiv:2412.06769`).
29. **Berges, V.-P., Oğuz, B., Haziza, D., Yih, W., Zettlemoyer, L., & Ghosh, G. (2025).** *Memory Layers at Scale.* ICML 2025 (`arXiv:2412.09764`).
30. **DeepSeek-AI (2024).** *DeepSeek-V3 Technical Report.* (`arXiv:2412.19437`).
31. **Behrouz, A., Zhong, P., & Mirrokni, V. (2025).** *Titans: Learning to Memorize at Test Time.* (`arXiv:2501.00663`).
32. **Ben Allal, L., Lozhkov, A., Bakouch, E., et al. (2025).** *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model.* (`arXiv:2502.02737`).
33. **Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025).** *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (`Huginn`).* (`arXiv:2502.05171`).
34. **Siems, J., Carstensen, T., Zela, A., Hutter, F., Pontil, M., & Grazzi, R. (2025).** *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products.* (`arXiv:2502.10297`).
35. **Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., Zhang, Z., Xie, Z., Wei, Y. X., Wang, L., Xiao, Z., Wang, Y., Ruan, C., Zhang, M., Liang, W., & Zeng, W. (2025).** *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention.* (`arXiv:2502.11089`).
36. **Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., Qin, Y., Xu, W., Lu, E., Yan, J., Chen, Y., Zheng, H., Liu, Y., Liu, S., Yin, B., He, W., Zhu, H., Wang, Y., Wang, J., Dong, M., Zhang, Z., Kang, Y., Zhang, H., Xu, X., Zhang, Y., Wu, Y., Zhou, X., & Yang, Z. (2025).** *Muon is Scalable for LLM Training (`Moonlight`).* (`arXiv:2502.16982`).
37. **Lin, K., et al. (2025).** *Sleep-time Compute: Beyond Inference Scaling at Test-time.* (`arXiv:2504.13171`).
38. **Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025).** *It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization (`MIRAS`: Moneta, Yaad, Memora).* (`arXiv:2504.13173`).
39. **Zhang, T., Bi, S., Hong, Y., Zhang, K., Luan, F., Yang, S., Sunkavalli, K., Freeman, W. T., & Tan, H. (2025).** *Test-Time Training Done Right (`LaCT`).* (`arXiv:2505.23884`).
40. **Zweiger, A., Pari, J., Guo, H., Akyürek, E., Kim, Y., & Agrawal, P. (2025).** *Self-Adapting Language Models (`SEAL`).* (`arXiv:2506.10943`).
41. **Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025).** *Nested Learning: The Illusion of Deep Learning Architectures (`Hope`).* (`arXiv:2512.24695`).
42. **Li, R., Guille-Escuret, C., Kocetkov, D., Lamy-Poirier, J., Kumar, L., Tian, M., Paquet, S., Pal, C., & Scholak, T. (2025).** *Mitigating Forgetting in Continually Pretraining MoE-LLMs by Adding and Chilling Experts (`ACE`).* OpenReview / ICLR 2025 Submission; **Yu, J., et al. (2024).** *Boosting Continual Learning of Vision-Language Models via Mixture-of-Experts Adapters (`MoE-Adapters`).* CVPR 2024; **LEMoE (EMNLP 2024).**
