# Formal Ontology, Neuro-Symbolic Inductive Biases, and Recursive Self-Improvement (RSI)

> **Research Brief for Philosopher v2.0 → v3.0** (`philosopher-micro-rsi`)
> **Question:** Can formal ontology genuinely improve neural architecture performance (efficiency, OOD generalization, robustness, calibration) and accelerate Recursive Self-Improvement (RSI)—or is it a brittle GOFAI trap?
> **Epistemic Standard:** Primary literature only, explicit failure modes and caveats alongside wins, and three pre-registered, falsifiable 5-seed ablations (`exp10_ontology_ablation.py`) designed to kill any mechanism that fails parameter-matched, token-matched, or OOD controls.

---

## Executive Verdict (Zero Hype)

1. **Formal ontology is NOT magic free intelligence—it is a structured inductive bias.** When hand-authored rigidly as lookup tables or hard inference rules (classic GOFAI / Cyc), it shatters on surface paraphrases, unseen tokens, and open-domain prose.
2. **Philosopher already owes much of its v1.0–v2.0 strength to an implicit algebraic ontology** (`ℤ₁₂ ≀ S₃` Wreath gears, operator-atomic tokens, `166` non-identity `≤3`-op functional equivalence classes in `induce:`, and `8` verifier `SKILL_AXES`). Making that structure **differentiable, soft, and axiom-regularized**—rather than rigid—offers concrete, testable levers on three exact bottlenecks uncovered in `exp0`–`exp6`:
   - **Architectural robustness & sample efficiency (`O1`):** Typed sort embeddings + soft hierarchical concept bottlenecks + differentiable invariance/equivalence axioms (filler nullspace, algebraic involutions/commutativity) can reduce representation waste at `1.5M–500M` scale—*provided* they degrade gracefully on `paraphrases`, `unseen_fillers`, and `out_of_range` inputs instead of overfitting surface syntax.
   - **RSI discovery throughput (`O2`):** In `exp6` Part 6B, saturated `12M` RSI failed to beat step-matched `C0_fixed_data` (`p >= 0.12`) because random jumps from `L1` to `L2/L3` harvested only `~4.5–6` Goldilocks hits/session. A **Prerequisite Skill-DAG + Quotient-Equivalence Novelty Filter** directly removes **`46.9%` syntactic redundancy at 2-op** (`30/64` words) and **`75.8%` redundancy at 3-op** (`388/512` words) in `induce:`, focusing search strictly on novel semantic equivalence classes and topologically unlocked skills.
   - **Contradiction abstention (`O3`):** In `exp5`/`exp6`, token-probability and consistency estimators reached `0.937` AUROC on answerable tasks yet still hallucinated on **`66–85%`** of `adversarial_stress_v2.contradictory_abstain` items. Statistical token confidence measures *familiarity*, not *logical satisfiability*; coupling prompt-only ontological consistency invariants (`∃x: f(x)=y₁ ∧ f(x)=y₂ ∧ y₁≠y₂ ⊢ ⊥`; `assert(v == k)` conflict detection) with learned latent consistency features directly targets this failure mode.
3. **Hard falsification bar:** Every ontological mechanism must be judged on **strictly held-out OOD splits** (`ood_2op`, `ood_3op`, `16-op`, `unseen_fillers`, `paraphrases`, `out_of_range`, and unseen `contradictory_abstain`), never just on the in-distribution rules whose schema was supplied by humans.

---

## 1. What Formal Ontology Actually Is in AI — and Philosopher's Implicit Ontology

### 1.1 Formal Definition (KR&R Foundations)

In Knowledge Representation and Reasoning (KR&R), **Gruber (1993)** defined an ontology as *"an explicit specification of a conceptualization"*—a machine-readable vocabulary of classes, relations, and constraints designed for reuse across agents. **Guarino (1998)** sharpened this definition model-theoretically: an ontology is a **formal logical theory constraining the intended interpretations of a vocabulary** (its *ontological commitment*), ruling out unintended models via explicit axioms.

Concretely, a formal ontology `O = (S, R, A)` consists of three layers (standard in Description Logics such as `EL++`, used in SNOMED CT and Gene Ontology):

1. **Typed Sort / Concept Hierarchy (`S`, TBox):** Disjoint and subsumption-ordered sorts (`SubClass ⊑ SuperClass`, `Disjoint(A, B)`). Knowing that `ClockDial ⊑ StateVar` and `NoOpFiller ⊥ MutatingOp` restricts which operations are even meaningful on which entities.
2. **Typed Relations (`R`, RBox):** Formal binary/n-ary predicates with domain/range signatures—e.g. `is_a`, `mutates(Op, StateVar)`, `depends_on(Skill_B, Skill_A)`, `commutes_with(Op_1, Op_2)`, `equivalent_to(Prog_1, Prog_2)`, `contradicts(Premise_1, Premise_2)`.
3. **Formal Axioms & Invariants (`A`):** Laws that every valid world state or computation must obey—for instance:
   - *Functional determinism:* `∀x, y₁, y₂: f(x) = y₁ ∧ f(x) = y₂ ⇒ y₁ = y₂` (violation `⊢ ⊥`).
   - *No-op invariance:* `∀s, φ ∈ Filler: exec(s, φ) = s`.
   - *Algebraic identities:* `rev ∘ rev = id`, `swap(a,b) ∘ swap(a,b) = id`, `tick(+k) ∘ tick(+m) = tick(+(k+m) mod 12)`, `rev ∘ add1 = add1 ∘ rev`.
   - *Assertion consistency:* `∀s, v, k: assert(v == k) ∧ s[v] ≠ k ⊢ ⊥`.

### 1.2 Audit of Philosopher's Existing Implicit Algebraic Ontology

A direct inspection of `philosopher_v2/` reveals that Philosopher v2.0 is **already a partially ontologized architecture**, though its ontology is split implicitly across four separate modules without a unified typed representation:

| Layer | Where It Lives in `philosopher_v2/` | Exact Quantitative Structure (Verified from Code) | What Is Still Missing |
| :--- | :--- | :--- | :--- |
| **Algebraic Group Manifold** | `wreath_gears.py` (`WreathV2Layer`) | Encodes the wreath/semidirect state group `ℤ₁₂ ≀ S₃`: Prime-Power CRT `ℤ₄ × ℤ₃` / `SO(2)⁴` Clock Dials for `clk`/`dial` + Unsigned Householder `S_d = O(d) ∩ ℝ_{≥0}^{d×d}` Swap-Box for `{a,b,c}` / `{Ava,Ben,Zoe}`. | Operates on raw token embeddings with no explicit token-level sort routing (`StateVar` vs `Operator` vs `Filler` vs `Constraint`). |
| **Lexical Operator Atomicity** | `tokenizers.py` (`superbpe_op_atomic`) | `56` `MULTI_CHAR_ATOMICS` + `14` `SINGLE_CHAR_ATOMICS` + `8` `SPECIAL_TOKENS` covering the `18` core procedural operators (`8` `induce:` primitives + `5` `py:` + `5` `story:` op families). Gave **`+7.48 pp`** over plain BPE (`exp2`, `p = 0.00363`). | Purely surface-string anchored! Breaks immediately under `paraphrases` (`exchange a and b`, `assign a <- 3`), contributing to `0.00%` paraphrase accuracy in `exp4`. |
| **Quotient Equivalence Space** | `ood_benchmarks.py` (`get_induce_partition`), `process_verifier.py` (`PRIMITIVE_RULES`) | `8` primitives (`rev, rotL, sw01, sw12, add1, add2, ev_sw, clk_sh`) generate `8` 1-op classes; `64` 2-op words collapse to `40` functions (`34` strictly new: `22` ID / `12` OOD → **`46.9%` redundancy**); `512` 3-op words collapse to `163` length-3 signatures (`124` strictly new: `94` ID / `30` OOD → **`75.8%` redundancy**; `166` non-identity `≤3`-op classes total). Contains **`4` involutions** (`rev, sw01, sw12, ev_sw`), **`13` commuting pairs**, and **`10` 2-to-1 collapses** (`add1∘add1 = add2`, `rev∘rotL = sw01`, etc.). | Currently used **only** for offline OOD leakage partitioning and verification—never exploited as a differentiable representation axiom (`O1`) or online RSI novelty quotient (`O2`)! |
| **Diagnostic Skill Taxonomy** | `process_verifier.py` (`SKILL_AXES`), `rsi_algorithms.py` (`GoldilocksFrontierChallenger`) | `8` flat `SKILL_AXES` (`clock_mod12`, `swap_order`, `cond_branch`, `filler_drift`, `induce_rule_id`, `induce_comp_exec`, `think_ans_align`, `long_horizon`) mapped heuristically to `11` coarse curriculum genes. | Flat set with **no prerequisite DAG edges** (`clock_mod12 ∧ swap_order → cond_branch → long_horizon`) and no per-equivalence-class coverage tracking. |

---

## 2. Where Formal Ontology Genuinely Improves Neural Architectures (and Where It Fails)

### 2.1 Differentiable / Soft Ontology Embeddings & Concept Bottlenecks

Standard Euclidean token embeddings treat concepts as flat, symmetric points. Three geometric families embed ontologies differentiably inside neural representations:

- **Hyperbolic & Entailment-Cone Embeddings:**
  - *Poincaré Embeddings* (**Nickel & Kiela, NeurIPS 2017**) embed trees and taxonomies in negatively curved hyperbolic space where volume grows exponentially with radius, achieving dramatic low-dimensional compression of hierarchies like WordNet compared to Euclidean embeddings.
  - *Hyperbolic Entailment Cones* (**Ganea, Bécigneul, & Hofmann, ICML 2018**) represent partial orders and asymmetric subsumption (`A ⊑ B`) as nested angular cones, enforcing transitivity geometrically.
- **Geometric Region / Box Embeddings for Description Logics (`EL++`):**
  - *Probabilistic Box Embeddings* (**Vilnis et al., ACL 2018**) represent concepts as axis-aligned hyperrectangles (boxes), making subsumption (`Box(A) ⊆ Box(B)`), conjunction (`Box(A) ∩ Box(B)`), and disjointness (`Vol(A ∩ B) = 0`) closed, differentiable operations.
  - *`ELEmbeddings`* (**Kulmanov et al., IJCAI 2019**), *`BoxEL`* (**Xiong et al., 2022**), and *`Box²EL`* (**Jackermeier, Chen, & Horrocks, WWW 2024**) extend geometric models directly to `EL++` ontology axioms (concept inclusion, intersection, existential quantification, role inclusion), proving that neural networks can construct approximate model-theoretic interpretations of formal ontologies via gradient descent.
- **Concept Bottleneck Models (CBMs) & Hierarchical CBMs:**
  - *Concept Bottleneck Models* (**Koh et al., ICML 2020**) route representations through human-interpretable concept activations before downstream prediction, enabling test-time concept inspection and intervention. Subsequent *Hyperbolic / Ontology-Aware CBMs* enforce taxonomic consistency so intervening on a parent/child concept propagates coherently.
  - **Honest Caveat — Concept Leakage & Capacity Loss:** **Margeloiu et al. (2021)** and **Mahinpei et al. (2021)** demonstrated that soft continuous concept bottlenecks suffer severe *information leakage* (encoding arbitrary non-conceptual shortcuts in soft logit magnitudes), while overly hard/narrow bottlenecks choke downstream accuracy. **Design lesson for Philosopher (`O1`):** use a *residual* soft ontology projection (`x + gate * proj(sort_concept)`) plus auxiliary supervision/axiom losses rather than a hard narrow bottleneck that starves the DeltaNet residual stream!

### 2.2 Neuro-Symbolic Axiom Regularization & State-Tracking Expressivity

Rather than hard-coding symbolic interpreters into forward passes, neuro-symbolic regularization shapes the model's latent space via differentiable logical penalties during training:

- **Semantic Loss** (**Xu, Zhang, Friedman, Liang, & Van den Broeck, ICML 2018**): Compiles propositional symbolic constraints into differentiable probabilistic penalties measuring how much probability mass a neural network places on logically valid assignments. Yields large gains in low-data / semi-supervised structured prediction because unlabeled or partially labeled examples still receive gradient from logical invariants.
- **Logic Tensor Networks (LTN)** (**Badreddine, Serafini, Spranger, & Garcez, *Artificial Intelligence* 2022**): Grounds First-Order Logic predicates and quantifiers (`∀`, `∃`, `→`, `∧`, `¬`) via differentiable fuzzy-logic t-norms (*Real Logic*), enabling joint optimization of empirical task loss and symbolic background axioms (`L = L_task + λ * L_axiom`).
- **Algebraic / Group-Theoretic State Tracking Bounds:**
  - *Neural Networks and the Chomsky Hierarchy* (**Delétang et al., ICLR 2023**) empirically mapped OOD length-generalization walls across formal language classes, showing standard Transformers and vanilla RNNs fail systematic extrapolation without matching structural inductive bias.
  - *The Illusion of State in State-Space Models* (**Merrill, Petty, & Sabharwal, 2024**) proved that parallelizable linear SSMs (like S4/Mamba) and constant-depth Transformers reside in circuit complexity class `TC⁰` under log precision and therefore *cannot* solve general non-commutative group word problems (such as `S₅` permutation tracking, `NC¹`-complete) at arbitrary horizons without nonlinear/group-structured state transitions.
  - **Direct explanation of Philosopher's `exp3` & `exp6` results:** This theorem explains *exactly* why `ar_12m_looped` (`exp6` Part 6A) dominated ID accuracy (`66.05%`) yet collapsed on `story_16op` (`1.33%` vs `23.33%` for DeltaNet), while `M6_ar_wreath_v12_crt` (explicitly embedding the `ℤ₄ × ℤ₃` and `S_d` group axioms) tripled `16–64-op` extrapolation at `1.5M` and led `32/64-op` at `12M`!
- **Axiom Losses Directly Applicable to Philosopher (`O1`):**
  1. *Filler-Nullspace Invariance Axiom:* `‖h_prompt(P ⊕ filler) - h_prompt(P)‖₂² → 0` (directly training hidden states to be invariant to arbitrary `Filler(NoOp)` statements, targeting `adversarial_stress_v2.unseen_fillers` and `long_horizon_v2` 35% distractor density!).
  2. *Algebraic Equivalence / Involution Alignment Axiom:* For semantically equivalent `induce:` operator sequences (e.g., `op_1 ∘ op_2 ≡ op_2 ∘ op_1` on the 13 commuting pairs, or `rev ∘ rotL ≡ sw01`, `add1 ∘ add1 ≡ add2`, or paraphrases `swap a,b ≡ exchange a and b`), minimize cosine/MSE divergence between their latent rule-state summaries—forcing semantic equivalence classes to collapse to shared latent attractors!
  3. *Sort-Typed Auxiliary Supervision:* Supervise every prompt token's latent sort `{StateVar(Register, Clock), Operator(Swap, Tick, Conditional, ArrayOp), Constraint(Parity, Assertion), Filler(NoOp)}` via a soft ontology classifier head, giving dense token-level structural gradients even on long prompts (analogous to `exp2`'s `+6.52 pp` dense intermediate-state probe gain!).

### 2.3 Grammar & Type-Constrained Decoding — With the Crucial Reasoning Caveat

- **What works:** Finite-state / CFG / type-system token masking frameworks—**Outlines** (Willard & Louf, 2023), **SynCode** (Ugare et al., 2024), **XGrammar** (Dong et al., 2024), and **Type-Constrained Code Generation** (Mündler et al., 2025)—eliminate syntax and type errors at negligible latency by masking grammar-invalid next tokens to `-∞`.
- **The Critical Caveat — *"Let Me Speak Freely?"* (Tam et al., EMNLP 2024):** Applying rigid schema/grammar constraints across reasoning tokens **measurably degrades multi-step reasoning accuracy**, with stricter constraints causing larger drops. Constraining intermediate scratchpads disrupts the model's probabilistic planning workspace.
- **Design takeaway for Philosopher:** Never apply hard grammar masks inside `<think>` (where `exp5`/`exp6` proved 100% of reasoning uncertainty lives). If type/grammar constraints are used at all, apply them **only** as deferred constraints on `<ans>` or via soft training-time regularization—*think freely, verify/constrain at the boundary*.

### 2.4 Brutally Honest GOFAI / Cyc Failure Modes (When Ontologies Hurt!)

Historically, **Doug Lenat's Cyc project** (launched 1984, spanning 40 years and millions of hand-authored microtheory axioms) exposed three structural failure modes of rigid symbolic ontologies:

1. **Brittleness at Schema Boundaries:** If a test input uses a phrasing, entity, or composition outside the hand-authored ontology (`paraphrases`, `unseen_fillers`, `out_of_range` integers `8..15`, or open-domain `curated_ai_think`), a hard symbolic parser fails catastrophically with zero graceful degradation.
2. **The Knowledge-Acquisition Bottleneck:** Hand-authoring complete axioms does not scale to open-ended natural language or novel domains; maintaining global logical consistency across thousands of rules becomes exponentially costly.
3. **Schema-Mismatch Tax on Generalization:** Over-constraining a neural backbone to a rigid domain-specific taxonomy steals parameters and gradient capacity from general-purpose statistical abstractions—we already saw a real micro-example in `exp6` Part 6A, where `ar_12m_wreath_crt` gained on `32/64-op` extrapolation but paid an honest **`-8.15 pp` ID accuracy tax** vs plain `ar_12m_deltanet`!

**Core Principle for Soft Neuro-Symbolic Design:** Keep the ontology **soft, residual, and learned** (a token-level neural sort predictor + differentiable axiom loss, NEVER a hard regex router at inference time for `O1`), and always verify whether it helps or hurts on **unseen paraphrases, unseen fillers, and out-of-range values**!

---

## 3. Where Formal Ontology Genuinely Accelerates RSI (and Brutally Honest Caveats)

### 3.1 Prerequisite Skill-DAG Curricula (Solving `exp6`'s Discovery Starvation)

Why did `12M` saturated RSI (`exp6` Part 6B) still fail to beat step-matched `C0_fixed_data` (`p >= 0.12`)? Because jumping directly from `L1` (`1–2` ops, 1-op `induce:`) to random `L2/L3` (`4–9` ops, 2–3-op `induce:`) yielded only `~4.5–6` Goldilocks hits/session—the curriculum treated `11` coarse genes as an unstructured flat bandit rather than a **prerequisite DAG**.

Primary literature demonstrates three validated mechanisms for ontology-structured open-ended self-improvement:
- **Voyager** (**Wang et al., 2023**) maintained an explicit compositional **executable skill library** in Minecraft, letting an agent unlock complex tasks strictly after verifying prerequisite atomic skills, preventing blind random exploration.
- **OMNI** (**Zhang et al., ICLR 2024**) showed that pure learning-progress/Goldilocks bandits still drown in infinite *learnable-but-useless* tasks unless guided by a structured notion of conceptual novelty/interestingness.
- **AlphaGeometry** (**Trinh et al., *Nature* 2024**) and **Absolute Zero Reasoner (AZR)** (**Zhao et al., arXiv/NeurIPS 2025**) proved that verifiable self-play succeeds without human solution data when the proposer systematically composes valid formal primitives/axioms into stepping-stone tasks whose solvability stays in the active learning band.

In Philosopher, the exact **Prerequisite Skill Ontology DAG** is cleanly defined over our verified `SKILL_AXES`:
```text
Level 0 (Foundations):  clock_mod12, swap_order, induce_rule_id
                              │            │            │
                              ▼            ▼            ▼
Level 1 (Composition):   cond_branch   filler_drift   induce_comp_2op
                              │            │            │
                              └─────┬──────┘            ▼
                                    ▼             induce_comp_3op
Level 2 (Horizon):            long_horizon ◄────── (multihop + distractor)
```
Unlocking a child skill node strictly when its topological parents exceed a verified mastery threshold (e.g., `≥ 0.65` solve rate) and sampling smooth stepping-stone bridge compositions prevents zero-yield blind jumps.

### 3.2 Quotient-Space / Algebraic-Equivalence Deduplication (DreamCoder / Stitch / LILO)

- **DreamCoder** (**Ellis et al., PLDI 2021**) paired wake-phase neural program search with sleep-phase **library compression over semantic equivalence classes** (using version spaces / E-graphs), refactoring redundant solutions into canonical abstractions so search depth shrinks exponentially across iterations.
- **Stitch** (**Bowers et al., POPL 2023**) accelerated corpus-guided library abstraction by `3–4` orders of magnitude via top-down structural equivalence search.
- **LILO** (**Grand et al., ICLR 2024**) combined LLM synthesis with Stitch library compression and semantic documentation, showing that explicit abstraction deduplication dramatically lifts compositional generalization.

**Quantitative opportunity in Philosopher (`O2`):**
Because `64` length-2 `induce:` rule strings collapse to `34` novel equivalence classes (`46.9%` redundancy) and `512` length-3 strings collapse to `124` novel 3-op classes (`75.8%` redundancy), an unguided Challenger/replay buffer repeatedly samples and stores *syntactically different aliases of the same function* (`rev then add1` vs `add1 then rev`, `rev then rotL` vs `sw01`, `sw01 then sw01` vs `id`). A **Quotient-Equivalence Novelty Filter** hashes each discovered/proposed rule to its canonical functional equivalence signature (strictly within the allowed ID partition—zero OOD leakage!) and prioritizes **undiscovered equivalence classes** + minimal-length canonical representatives. This maximizes semantic coverage per gradient step without adding a single extra parameter or training step!

### 3.3 Ontological Consistency Axioms for Contradiction Detection & Safe Abstention

- **Logic-LM** (**Pan et al., EMNLP 2023**) and **SymbCoT** (**Xu et al., ACL 2024**) showed that coupling neural reasoning with formal symbolic consistency checks dramatically reduces logical fallacies and enables principled **unsatisfiability detection** (`⊥` → safe abstention) where standard neural CoT confidently hallucinates.
- **Direct diagnosis of `exp5`/`exp6`'s `66–85%` contradiction hallucination gap:**
  In `exp5`/`exp6`, `U1_mean_tok_prob`, `U2_conf_head`, and `U3_k_consistency` achieved `0.896–0.937` AUROC on ranking correct vs incorrect answers, yet failed miserably at abstaining on `adversarial_stress_v2.contradictory_abstain` (`7.2%–15.7%` Abstain F1, `66–85%` hallucination). Why? Because a contradictory prompt (`induce: [1,2,3]->[3,2,1] ; [1,2,3]->[2,3,4]` or `py: ... ; assert a==5`) looks *syntactically familiar*, so an ungrounded neural model confidently produces a fluent deterministic `<think>` and `<ans>` (`U3` agrees `8/8` times on the wrong hallucination!).
- **Ontological Consistency Gate (`O3`, strictly prompt-only, zero oracle):**
  Combines:
  1. **Prompt-only formal axiom violation features** (zero ground-truth labels, zero oracle answers):
     - *Functional determinism axiom* (`induce:`): checks whether the visible demonstration pairs contain `∃ i, j: inp_i == inp_j ∧ out_i != out_j` (pure input-consistency check, no rule search!).
     - *Constraint/assertion presence & state-type tension* (`py:`/`story:`): detects explicit `Constraint(Assertion)` tokens (`assert var==val`) and checks consistency between the model's *own* predicted `<think>` state and the prompt's stated assertion (`pred_state[var] != asserted_val`)—zero external simulator execution!
     - *Sort/type domain anomaly*: detects out-of-sort/out-of-range values or malformed domain bindings.
  2. **Learned latent ontological consistency features** from `PhilosopherV2Model`'s hidden state + `U2_conf_head` + `U1_mean_tok_prob` entropy.
  - **Honest scientific caveat to test explicitly in `O3`:** A pure symbolic checker on the exact `induce:` duplicate-input axiom (`inp_i == inp_j ∧ out_i != out_j`) is trivially `100%` accurate on that specific synthetic template—so we MUST **decompose and report separately**: (a) pure learned latent consistency gate (`O3_neural_only`), (b) pure symbolic prompt-axiom gate (`O3_symbolic_only`), and (c) hybrid neuro-symbolic gate (`O3_hybrid`) across **both** standard `contradictory_abstain` AND unseen **paraphrased contradictions + valid-assertion control prompts** (where `assert a == true_a` is *satisfiable* and the model must NOT falsely abstain!). Otherwise a naive regex that blindly abstains on every `assert` keyword would fake high recall while failing true logical reasoning!

### 3.4 Brutally Honest RSI Caveat (Avoiding the "Human-Supplied Ontology" Illusion)

> **Critical Epistemic Warning:** If a human writes an ontology describing the exact task rules and tests only on those same rules, gains reflect *human prior engineering*, NOT autonomous recursive self-improvement.

To claim **genuine ontology-accelerated RSI**, `O2_OntologySkillDAG_RSI` must satisfy three strict falsification criteria:
1. **Strict step & rollout parity** vs both `C0_fixed_data` and unguided `A2_goldilocks_sft` starting from the identical saturated birth checkpoint `B0_sat`.
2. **Strict zero OOD leakage:** The quotient-equivalence filter operates *exclusively* over allowed ID functional classes (verified via `audit_zero_leakage`); held-out `ood_2op` (`12` classes) and `ood_3op` (`30` classes) remain 100% untouched.
3. **Transfer test:** Does organizing ID discovery by Skill-DAG + Quotient-Equivalence produce statistically higher accuracy on **unseen `L2/L3`, held-out `ood_2op/ood_3op`, and zero-shot `16-op` extrapolation**—or does it merely overfit the known ID equivalence classes? If transfer is null, we report it transparently!

---

## 4. Actionable Integration Recommendations for Philosopher v3.0 Swarm

### For `@rsi-solver` (`exp7`: `stepping_stone_rsi.py` & `abstention_trainer.py`)
1. **Quotient-Equivalence Novelty Deduplication inside `stepping_stone_rsi.py`:** In `induce:`, `46.9%` of 2-op and `75.8%` of 3-op syntactic rule compositions are semantic duplicates/collapses (`compute_rule_signature` in `ood_benchmarks.py` already computes exact ID equivalence signatures!). Tracking a `seen_induce_sigs` counter and weighting Challenger sampling + hindsight replay toward *under-covered ID equivalence classes* prevents wasting `K = 16` rollouts on syntactic aliases like `rev then add1` vs `add1 then rev`.
2. **Topological Prerequisite Gating on the Stepping-Stone Ladder:** Gate `cond_branch` stepping stones (`L1.5+`) on `clock_mod12` & `swap_order` mastery, and gate `induce_2op` on mastering the exact constituent primitives (especially the 4 involutions & `ev_sw`/`clk_sh`), rather than uniform scalar difficulty alone.
3. **Include Satisfiable-Assertion Negatives in `abstention_trainer.py`:** When generating zero-leakage synthetic `assert var==val` contradiction training items, **pair 50% false assertions (`UNCERTAIN`) with 50% TRUE satisfiable assertions (normal answer!)**—otherwise the model will learn a brittle GOFAI keyword shortcut (`"assert" in prompt => ABSTAIN`) instead of actually simulating state to verify consistency!

### For `@wsp-solver` (`exp8`: `wsp_v2.py`)
1. **Hierarchy-Structured Skill Routing (`M = 8` Basis Bank):** The `8` `SKILL_AXES` are NOT mutually orthogonal—they form a **3-tier ontological hierarchy** (`StateTracking: {clock_mod12, swap_order} ⊑ {cond_branch, filler_drift} ⊑ long_horizon`; `RuleInduction: {induce_rule_id} ⊑ induce_comp_exec`; `Alignment: think_ans_align`). Adding a lightweight parent-cluster shared residual alongside the 8 leaf LoRA bases—or masking contrastive negatives (`L_contrast`) more strongly across *disjoint ontological branches* (`StateTracking` vs `RuleInduction`)—stabilizes specificity while allowing positive transfer from parent skills (`swap_order`) to unseen child/OOD compositions (`16-op`).
2. **Ontology-Typed Error Context Features:** Appending the prompt's inferred ontological sort histogram (counts/ratios of `StateVar`, `ClockOp`, `SwapOp`, `Conditional`, `Filler`, `ArrayOp`) to `SkillDiagnosisHead`'s input gives zero-leakage structural features that help `p_skill` generalize cleanly to OOD `16-op` & `ood_2op` without raw-embedding bypass.

### For `@scale-500m` (`exp9`: `scale_500m.py` & `verifiable_frontier`)
1. **Ontology-Aware Expert Load-Balancing in `v3_500m_moe_wreath` (`16` experts, `top-2`):** Standard MoE routers frequently collapse procedural domains onto 2–3 experts while starving rare math/code/assertion tokens. Adding a light auxiliary **sort-consistency / token-type diversity diagnostic** (logging expert routing entropy per ontological sort: `StateVar`, `Operator`, `Constraint`, `Filler`, `Prose/Math`) immediately reveals whether experts specialize meaningfully by formal type vs collapsing onto surface punctuation.
2. **Deferred Constraint Principle (`Tam et al., 2024`) for `verifiable_frontier`:** Keep `<think>` 100% unconstrained during `V = 4096` `superbpe_op_atomic_v3` decoding; reserve any formatting/canonicalization checks strictly for the `<ans>` extraction boundary so free-form chain-of-thought reasoning is never choked.
3. **Zero-Cost Quotient Deduplication for Curated/Procedural Mixing:** When upsampling multi-epoch `verifiable_frontier` + procedural `L1–L3` data at `500M` scale, apply semantic equivalence deduplication on `induce:` and paraphrase augmentation (`swap ↔ exchange`, `set = ↔ assign <-`, `tick ↔ advance by`) on `10–15%` of procedural prompts so `superbpe_op_atomic_v3` learns **semantic operators** rather than brittle surface token strings!

---

## 5. Pre-Registered Experimental Blueprint (`exp10_ontology_ablation.py`)

To test whether formal ontology genuinely helps—or fails under strict controls—`philosopher_v2/ontology_module.py` and `exp10_ontology_ablation.py` implement three strictly falsifiable **5-seed `[42, 123, 2026, 777, 999]`** ablations:

| Experiment | Mechanism Under Test | Strict Controls | Evaluation Suites & Falsification Bar |
| :--- | :--- | :--- | :--- |
| **Part 10A (`O1_TypedOntologyEncoder`)** | Compact differentiable **Ontology Sort/Hierarchy Bottleneck** over `4` coarse + `10` fine sorts (`StateVar{Register, Clock}`, `Operator{Swap, Tick, Conditional, ArrayOp}`, `Constraint{Parity, Assertion}`, `Filler{NoOp}`, `Other`) + **3 Axiom Consistency Losses** (Filler-Nullspace Invariance, Algebraic-Equivalence Alignment on commuting/collapsing `induce:` forms, and Sort-Typed Auxiliary Supervision). | Strictly param-matched (`±2%` around `~1.50M` via adjusted `mlp_mult`), token-matched (`1.50M` tok, Muon, same data & `superbpe_op_atomic` tokenizer) vs plain `M1_ar_deltanet` baseline. | `fixed_exam_v1` (L1/L2/L3), `ood_induce_v2` (OOD2/3), `long_horizon_v2` (`16-op`), **AND `adversarial_stress_v2` (`unseen_fillers`, `paraphrases`, `out_of_range`)** + same-checkpoint `<think>` causal & ontology-bypass ablations! |
| **Part 10B (`O2_OntologySkillDAG_RSI`)** | **Prerequisite Skill-DAG Curriculum + Quotient-Equivalence Novelty Filter** prioritizing topologically unlocked skills and undiscovered ID equivalence classes in online self-play. | Identical saturated `B0_sat` birth checkpoint and exact matched step/rollout budget vs **`C0_fixed_data`** AND unguided **`A2_goldilocks_sft`**. Zero OOD class leakage (`audit_zero_leakage`). | Must show whether DAG+Quotient RSI improves unique semantic equivalence classes discovered, `L2/L3`, and **held-out `ood_2op/ood_3op` + `16-op` transfer** with paired 5-seed Student-`t` `p`-values! |
| **Part 10C (`O3_OntologicalConsistencyGate`)** | **Prompt-Only Neuro-Symbolic Ontological Consistency Gate** fusing learned latent concept/type consistency features (`O3_neural_only`) with prompt-only formal axiom violation features (`O3_symbolic_only`, zero oracle, zero simulator!) into `O3_hybrid`. | Compared directly against `U1_mean_tok_prob`, `U2_conf_head`, and `U3_k_consistency` (frozen backbone, exact `0.0` drift, fair `val_threshold_80`) + **true-assertion non-contradictory controls** (testing false-positive abstention!). | Abstention Precision / Recall / F1, Contradiction Hallucination Rate, AUROC on unseen `adversarial_stress_v2.contradictory_abstain`, paraphrased contradictions, AND zero/minimal collateral drop on satisfiable assertions & `fixed_exam_v1`! |

---

## 6. Primary Literature References

1. **Gruber, T. R. (1993).** *A Translation Approach to Portable Ontology Specifications.* Knowledge Acquisition, 5(2), 199–220.
2. **Guarino, N. (1998).** *Formal Ontology and Information Systems.* Proceedings of FOIS '98, IOS Press, 3–15.
3. **Lenat, D. B. (1995).** *CYC: A Large-Scale Investment in Knowledge Infrastructure.* Communications of the ACM, 38(11), 33–38.
4. **Nickel, M., & Kiela, D. (2017).** *Poincaré Embeddings for Learning Hierarchical Representations.* NeurIPS 2017.
5. **Ganea, O.-E., Bécigneul, G., & Hofmann, T. (2018).** *Hyperbolic Entailment Cones for Learning Hierarchical Embeddings.* ICML 2018.
6. **Vilnis, L., Li, X., Murty, S., & McCallum, A. (2018).** *Probabilistic Embedding of Knowledge Graphs with Box Lattice Measures.* ACL 2018.
7. **Xu, J., Zhang, Z., Friedman, T., Liang, Y., & Van den Broeck, G. (2018).** *A Semantic Loss Function for Deep Learning with Symbolic Knowledge.* ICML 2018.
8. **Kulmanov, M., Liu-Wei, W., Yan, Y., & Hoehndorf, R. (2019).** *EL Embeddings: Geometric Construction of Models for the Description Logic `EL++`.* IJCAI 2019.
9. **Koh, P. W., Nguyen, T., Tang, Y. S., Mussmann, S., Pierson, E., Kim, B., & Liang, P. (2020).** *Concept Bottleneck Models.* ICML 2020.
10. **Margeloiu, A., Ashman, M., Bhatt, U., Chen, Y., Jamnik, M., & Weller, A. (2021).** *Do Concept Bottleneck Models Learn as Intended?* ICLR 2021 Workshop / arXiv:2105.04289; **Mahinpei, A., Clark, J., Lage, I., Doshi-Velez, F., & Pan, W. (2021).** *Promises and Pitfalls of Black-Box Concept Learning Models.* ICML 2021 Workshop.
11. **Ellis, K., Wong, C., Nye, M., Sablé-Meyer, M., Morales, L., Hewitt, L., Cary, L., Solar-Lezama, A., & Tenenbaum, J. B. (2021).** *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning.* PLDI 2021.
12. **Badreddine, S., Garcez, A. d'A., Serafini, L., & Spranger, M. (2022).** *Logic Tensor Networks.* Artificial Intelligence, 303, 103649.
13. **Xiong, B., Potyka, N., Tran, T.-K., Nayyeri, M., & Staab, S. (2022).** *Faithful Embeddings for `EL++` Knowledge Bases (BoxEL).* ISWC 2022; **Jackermeier, M., Chen, J., & Horrocks, I. (2024).** *Dual Box Embeddings for the Description Logic `EL++` (`Box²EL`).* WWW 2024.
14. **Bowers, M., Olausson, T. X., Wong, L., Grand, G., Tenenbaum, J. B., Ellis, K., & Solar-Lezama, A. (2023).** *Top-Down Synthesis for Library Learning (Stitch).* POPL 2023.
15. **Delétang, G., Ruoss, A., Grau-Moya, J., Genewein, T., Wenliang, L. K., Catt, E., Cundy, C., Hutter, M., Legg, S., Veness, J., & Ortega, P. A. (2023).** *Neural Networks and the Chomsky Hierarchy.* ICLR 2023.
16. **Pan, L., Albalak, A., Wang, X., & Wang, W. Y. (2023).** *Logic-LM: Empowering Large Language Models with Symbolic Solvers for Faithful Logical Reasoning.* Findings of EMNLP 2023.
17. **Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., & Anandkumar, A. (2023).** *Voyager: An Open-Ended Embodied Agent with Large Language Models.* TMLR / arXiv:2305.16291.
18. **Willard, B. T., & Louf, R. (2023).** *Efficient Guided Generation for Large Language Models (Outlines).* arXiv:2307.09702; **Ugare, S., Suresh, T., Kang, H., Misailovic, S., & Singh, G. (2024).** *SynCode: LLM Generation with Grammar Augmentation.* arXiv:2403.01632; **Dong, Y., Ruan, C. F., Cai, Y., Lai, R., Xu, Z., Zhao, Y., & Chen, T. (2024).** *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models.* arXiv:2411.15100.
19. **Grand, G., Wong, L., Bowers, M., Olausson, T. X., Liu, M., Tenenbaum, J. B., & Andreas, J. (2024).** *LILO: Learning Interpretable Libraries by Compressing and Documenting Code.* ICLR 2024.
20. **Merrill, W., Petty, J., & Sabharwal, A. (2024).** *The Illusion of State in State-Space Models.* ICML 2024 / arXiv:2404.08819.
21. **Tam, Z. R., Wu, C.-K., Tsai, Y.-L., Lin, C.-Y., Lee, H.-y., & Chen, Y.-N. (2024).** *Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models.* EMNLP 2024 Industry Track.
22. **Trinh, T. H., Wu, Y., Le, Q. V., He, H., & Luong, T. (2024).** *Solving Olympiad Geometry Without Human Demonstrations (AlphaGeometry).* Nature, 625, 476–482.
23. **Xu, J., Fei, H., Pan, L., Liu, Q., Lee, M.-L., & Hsu, W. (2024).** *Faithful Logical Reasoning via Symbolic Chain-of-Thought (SymbCoT).* ACL 2024.
24. **Zhang, J., Lehman, J., Stanley, K., & Clune, J. (2024).** *OMNI: Open-endedness via Models of human Notions of Interestingness.* ICLR 2024.
25. **Mündler, N., He, J., Wang, H., & Vechev, M. (2025).** *Type-Constrained Code Generation with Language Models.* PLDI 2025.
26. **Zhao, A., Wu, Y., Yue, Y., Wu, T., Xu, Q., Lin, M., Wang, S., Wu, Q., Zheng, Z., & Huang, G. (2025).** *Absolute Zero: Reinforced Self-play Reasoning with Zero Data.* NeurIPS 2025 Spotlight / arXiv:2505.03335.
