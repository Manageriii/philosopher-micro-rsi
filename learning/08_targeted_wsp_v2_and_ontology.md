# Guide 08: Targeted Weight-Space Programming v2.0 & Formal Ontology (`exp8`, `exp10`)

In Guide 05 (`exp4b`), our first Weight-Space Programmer beat the untouched model with zero forgetting—**but our falsification controls caught it cheating:** replacing the skill diagnosis with random noise (`B_random_diag`) gave the exact same score (`p = 1.00`), and swapping in a different skill's weight patch (`B_shuffled_delta`) kept `88–92%` of the gain!

Meanwhile, across `exp0`–`exp6`, our models kept running into three stubborn questions:
1. **Can we force a weight-space editor to truly route through its skill diagnosis and crush *all four* falsification controls (`exp8`)?**
2. **What is a formal ontology in AI—and does adding typed sorts, Skill-DAG curricula, or logical consistency axioms actually help neural reasoning, or is it a brittle GOFAI trap (`exp10`)?**

Let's unpack both experiments with short CPU PyTorch demos you can run in under one second!

---

## 1. How `ContrastiveSkillHyperLoRA` Fixes Diagnosis Bypass (`exp8`)

![Experiment 8 Targeted Weight-Space Programming v2.0](../figures/fig9_exp8_targeted_wsp_v2.svg)

Why did `exp4b`'s editor ignore its own diagnosis head? Because we handed it raw error embeddings *and* a tiny diagnosis vector side-by-side, with no penalty if a wrong skill's patch also worked.

In `exp8` ([../exp8_targeted_wsp_v2.py](../exp8_targeted_wsp_v2.py), code in [../philosopher_v2/wsp_v2.py](../philosopher_v2/wsp_v2.py)), we redesigned the editor around **three simple rules**:
1. **A Dedicated `M = 8` Skill-Basis Bank:** Instead of generating one unconstrained matrix from raw error text, every editable layer owns **`8` separate rank-`8` LoRA adapter pairs** $`(B_m, A_m)`$—one per canonical `SKILL_AXIS` (`clock_mod12`, `swap_order`, `cond_branch`, `filler_drift`, `induce_rule_id`, `induce_comp_exec`, `think_ans_align`, `long_horizon`). The diagnosis head outputs routing weights $`w = \operatorname{softmax}(\text{diag\_logits} / \tau)`$ ($`\tau = 0.35`$), and the synthesized weight patch is a weighted sum of those skill adapters plus a small FiLM-gated rank-`4` residual (`<= 20%` of the norm budget):
   ```math
   \Delta W = \sum_{m=0}^{7} w_m \alpha_m \left(B_m \operatorname{diag}(\gamma_m) A_m\right) + B_{\text{res}}(w, c)\, A_{\text{res}}(w, c)
   ```
   Because `>= 80%` of the Frobenius norm budget (`max_edit_norm = 1.25`) flows strictly through $`w_m`$, the editor **cannot ignore the diagnosis!**
2. **Gold-Free Synthesis + Ontology Sort Features:** `SkillDiagnosisHeadV2` looks *only* at frozen hidden states, log-prob statistics, verifier feedback, and `8` prompt-only sort features—never at gold answers (`0.0` `gold_poison_diff` verified live on CPU!).
3. **Contrastive Specificity Meta-Loss (`L_contrast`):** During meta-training (`710,809` WSP params on `1.5M`, `2,052,193` on `12M`), we explicitly penalize mismatched-skill patches (`lambda_contrast = 1.50`, weighted `1.40×` stronger across disjoint ontology branches) while protecting unrelated keep-set accuracy (`lambda_keep = 0.80, lambda_keep_kl = 0.50`).

Test a miniature 4-skill `TinySkillBankHyperLoRA` on CPU right now and watch how `B_random_diag` (permuted diagnosis) and `B_shuffled_delta` (different skill donor) produce genuinely distinct weight patches with near-zero post-revert drift:

```python
import torch
import torch.nn as nn

torch.manual_seed(7)


class TinySkillBankHyperLoRA(nn.Module):
    def __init__(self, d: int = 16, n_skills: int = 4, rank: int = 2, max_norm: float = 1.25):
        super().__init__()
        self.max_norm = max_norm
        # Dedicated rank-2 LoRA basis (B_m, A_m) for each of the M=4 skills
        self.A_bank = nn.Parameter(torch.randn(n_skills, rank, d) * 0.25)
        self.B_bank = nn.Parameter(torch.randn(n_skills, d, rank) * 0.25)

    def synthesize(self, diag_logits: torch.Tensor, tau: float = 0.35) -> torch.Tensor:
        route_w = torch.softmax(diag_logits / tau, dim=-1)          # [M]
        # Weighted sum of per-skill rank-2 outer products (zero cross-terms!)
        deltas = torch.einsum("m,mdr,mrk->dk", route_w, self.B_bank, self.A_bank)
        scale = torch.clamp(self.max_norm / deltas.norm().clamp(min=1e-8), max=1.0)
        return deltas * scale


editor = TinySkillBankHyperLoRA()
w_base = torch.randn(16, 16)
w_copy = w_base.clone()

# Real diagnosis points to Skill 1; falsification controls permute or swap skills
real_logits = torch.tensor([-1.5, 2.4, -1.0, -0.8])
perm_logits = real_logits[torch.tensor([2, 0, 3, 1])]  # B_random_diag (norm-matched!)
other_logits = torch.tensor([-1.0, -1.5, 2.4, -0.8])   # B_shuffled_delta (Skill 2 donor)

dW_real = editor.synthesize(real_logits)
dW_rand = editor.synthesize(perm_logits)
dW_shuf = editor.synthesize(other_logits)

# Apply reversible patch and revert
w_copy.add_(dW_real)
w_copy.sub_(dW_real)

print(f"||dW_real||_F = {dW_real.norm().item():.4f} (<= 1.25)")
print(f"||dW_real - dW_rand||_F = {(dW_real - dW_rand).norm().item():.4f} (no bypass!)")
print(f"||dW_real - dW_shuf||_F = {(dW_real - dW_shuf).norm().item():.4f} (skill-specific!)")
print(f"post-revert max drift   = {(w_copy - w_base).abs().max().item():.1e}")
```

Expected CPU output:
```text
||dW_real||_F = 1.2317 (<= 1.25)
||dW_real - dW_rand||_F = 1.4700 (no bypass!)
||dW_real - dW_shuf||_F = 1.7538 (skill-specific!)
post-revert max drift   = 1.2e-07
```

### What `exp8` Won—and What Still Hit a Wall (`5` Seeds × `2` Scales)

| Scale & Split (`n = 5` Seeds) | `WSP_v2_Targeted` NLL Gain | `B_grad_kstep` NLL Gain | `B_random` / `B_shuf` Gain | `WSP_v2` vs `B_grad` Keep Drop | `WSP_v2` Greedy Flips | Speedup vs `B_grad` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.5M` ID** (`diag 64.8%`) | **`+0.3228`** ($`p \le 0.0073`$) | `+0.1123` | `-0.0354` / `-0.0082` | **`-1.46 pp`** vs `-6.67 pp` (`4.6×`) | **`3.27%`** ($`p=0.021`$ vs `C0`) | `1.67×` (`76` vs `127 ms`) |
| **`1.5M` OOD** (`diag 69.6%`) | **`+0.6297`** ($`p \le 0.00057`$) | `+0.2164` | `-0.0024` / `-0.0284` | **`-0.21 pp`** vs `-8.54 pp` (`40.7×`) | `0.21%` *(ceiling)* | `1.95×` (`72` vs `141 ms`) |
| **`12M` ID** (`diag 51.3%`) | **`+0.6044`** ($`p \le 0.0107`$) | `+0.2313` | `+0.0035` / `-0.0642` | **`-0.42 pp`** vs **`-31.46 pp`** (**`75.6×`!**) | **`4.00%`** ($`p=0.0057`$ vs `C0`) | `1.78×` (`124` vs `221 ms`) |
| **`12M` OOD** (`diag 76.8%`) | **`+1.0584`** ($`p \le 0.0084`$) | `+0.5041` | `-0.0607` / `-0.1606` | **`-0.62 pp`** vs **`-48.75 pp`** (**`78.1×`!**) | `0.00%` *(ceiling)* | `1.78×` (`140` vs `249 ms`) |

* **Massive Verified Wins:** `WSP_v2_Targeted` passed **all `16/16` paired target-NLL falsification controls (`5/5` seeds, $`p \le 0.0107`$)**—crushing `C0`, `B_random_diag`, `B_shuffled_delta` (`100%` cross-skill donors), AND even `3`-step gold-oracle `B_grad_kstep` using **zero gold traces** at edit time, while suffering **`75.6×–78.1×` less catastrophic forgetting at `12M`** and exact `0.0` permanent backbone drift!
* **Three Honest Caveats to Keep in Mind:**
  1. **Discrete ID flip specificity is still noisy:** Even though `WSP_v2_Targeted` flipped `3.27%` (`1.5M`) and `4.00%` (`12M`) of failed ID episodes from wrong to `100%` exact on `5/5` seeds, large-norm random/shuffled edits (`B_random_diag` `5.08%` / `2.96%`, `B_shuffled_delta` `1.91%` / `4.48%`) also accidentally flipped a few borderline greedy trajectories ($`p \ge 0.073`$ vs `WSP_v2`).
  2. **OOD discrete flips stayed near zero (`0.21%` / `0.00%`):** Even cutting OOD NLL from `1.78 → 0.72` isn't enough to flip every single token of a 30+ token OOD reasoning chain (`overall_targeted_wsp_success = False` on OOD).
  3. **1-Round beat 2-Round:** Adding a second edit round (`WSP_v2_2Round`) cost `~5×` more time (`634–702 ms` at `12M`), gave zero extra ID flips (`3.16%` vs `4.00%`), and *increased* keep-set forgetting (`-5.00` / `-6.87 pp`, $`p = 0.026`$).

---

## 2. Formal Ontology: Brilliant Lever or Brittle GOFAI Trap? (`exp10`)

![Experiment 10 Formal Ontology 5-Seed Neuro-Symbolic Ablations](../figures/fig10_exp10_ontology_ablation.svg)

A **formal ontology** (see our full 26-paper research brief in [../docs/ontology_research_brief.md](../docs/ontology_research_brief.md)) is simply an explicit map of a domain's structure made of three pieces:
1. **Sorts (Types):** What kinds of things exist? (e.g., `Register`, `Clock`, `SwapOp`, `Filler(NoOp)`, `Assertion`).
2. **Relations:** How do they connect? (e.g., `cond_branch` *depends on* `clock_mod12` and `swap_order`; `rev ∘ add1` *is equivalent to* `add1 ∘ rev`).
3. **Axioms (Laws):** Rules that can *never* be violated in any valid world (e.g., a deterministic function cannot map the exact same input `[4,3,5]` to two different outputs `[5,3,4]` and `[5,4,6]`!).

In the 1980s–1990s, **GOFAI** ("Good Old-Fashioned AI", like the Cyc project) tried to hand-code rigid symbolic ontologies for everything—and shattered whenever a sentence used an unseen word or phrasing. So in `exp10` ([../exp10_ontology_ablation.py](../exp10_ontology_ablation.py), code in [../philosopher_v2/ontology_module.py](../philosopher_v2/ontology_module.py)), we ran **three pre-registered 5-seed ablations** to separate where formal ontology *fails* from where it *wins*:

| Ablation (`n = 5` Seeds) | Where We Put the Ontology | Result vs. Strict Control | Honest Verdict |
| :--- | :--- | :--- | :--- |
| **10A (`O1_TypedOntologyEncoder`)** | **Input layer:** soft `5`-coarse / `10`-fine sort encoder + invariance axioms (`+0.129%` params vs `M1`) | `avg(L1..L3)` `29.33%` vs `29.63%` (**`-0.30 pp`**, $`p = 0.851`$, `2/5`); **`unseen_fillers` `-2.66 pp`** (`5.00%` vs `7.67%`) | **Honest Null + GOFAI Warning!** Turning `O1` off at test time *recovered* `+1.33 pp` on `unseen_fillers`—vocab-anchored sorts mildly overfit training syntax! |
| **10B (`O2_OntologySkillDAG_RSI`)** | **Search curriculum:** Prerequisite Skill-DAG + Quotient-Equivalence novelty (`480` matched steps, `4,608` rollouts) | `mean(L1..L3)` **`24.22%`** vs `C0` `22.44%` (**`+1.78 pp`**, $`p = 0.00776`$, `5/5`) AND vs `A2` `22.67%` (**`+1.55 pp`**, $`p = 0.00197`$, `5/5`) | **Rigorous `5/5` Double Win!** Topological prerequisite pacing beat both fixed-data `C0` and unguided Goldilocks `A2` *(honest caveat: OOD/16-op stayed null at `1.4M`)*. |
| **10C (`O3_OntologicalConsistencyGate`)** | **Output boundary:** `6` prompt-only formal consistency axioms (zero oracle/simulator, frozen backbone `0.0` drift) | `O3_symbolic` **`0.974` AUROC**, **`87.6%` F1**, **`1.0%` halluc@cov80**, **`0.0%` paraphrase FP**; `O3_hybrid` **`0.949` AUROC** vs `U2 0.558` / `U3 0.515` ($`p \le 0.00046`$, `5/5`) | **Massive `5/5` Win!** Pure statistical confidence (`U1/U2/U3`) sat at random chance (`0.52–0.56`) on logical contradictions; formal consistency crushed the problem *(honest caveat: `29.3%` valid-assertion FP because `1.4M` state tracking is still noisy)*. |

Run this 35-line pure-Python script on CPU to see **both** ontological wins in action: (1) exact `induce:` quotient-equivalence deduplication (`46.9%` of 2-op rule strings are redundant aliases!) and (2) the zero-simulator functional-determinism axiom from `O3`:

```python
# Quotient-equivalence deduplication (induce: 2-op redundancy) + prompt-only axiom check
PRIMS = {
    "rev":    lambda v: [v[2], v[1], v[0]],
    "rotL":   lambda v: [v[1], v[2], v[0]],
    "sw01":   lambda v: [v[1], v[0], v[2]],
    "sw12":   lambda v: [v[0], v[2], v[1]],
    "add1":   lambda v: [(x + 1) % 8 for x in v],
    "add2":   lambda v: [(x + 2) % 8 for x in v],
    "ev_sw":  lambda v: [v[2], v[1], v[0]] if v[0] % 2 == 0 else list(v),
    "clk_sh": lambda v: [(x + v[0]) % 8 for x in v],
}
probes = [[0, 1, 2], [1, 2, 3], [2, 5, 7], [3, 0, 4]]

prim_sigs = {tuple(tuple(fn(p)) for p in probes) for fn in PRIMS.values()}
id_sig = tuple(tuple(p) for p in probes)
all_2op_sigs = set()
for f1 in PRIMS.values():
    for f2 in PRIMS.values():
        all_2op_sigs.add(tuple(tuple(f2(f1(p))) for p in probes))

novel_2op = all_2op_sigs - prim_sigs - {id_sig}
redundancy_pct = 100.0 * (1.0 - len(novel_2op) / 64.0)
print(f"64 2-op strings -> {len(all_2op_sigs)} functions ({len(novel_2op)} strictly new) => {redundancy_pct:.1f}% redundant!")


def prompt_only_induce_conflict(demos: list[tuple[tuple[int, ...], tuple[int, ...]]]) -> bool:
    seen: dict[tuple[int, ...], tuple[int, ...]] = {}
    for x, y in demos:
        if x in seen and seen[x] != y:
            return True  # Violates functional determinism: f(x)=y1 != y2!
        seen[x] = y
    return False


good_demos = [((4, 3, 5), (5, 3, 4)), ((1, 6, 0), (0, 6, 1))]
bad_demos = [((4, 3, 5), (5, 3, 4)), ((4, 3, 5), (5, 4, 6))]
print("Consistent demos conflict?   ", prompt_only_induce_conflict(good_demos))
print("Contradictory demos conflict?", prompt_only_induce_conflict(bad_demos))
```

Expected CPU output:
```text
64 2-op strings -> 40 functions (34 strictly new) => 46.9% redundant!
Consistent demos conflict?    False
Contradictory demos conflict? True
```

The lesson from `exp10` is razor clear: **do not bolt rigid symbolic lexicons onto a neural input layer (`O1`), where GOFAI brittleness bites on unseen phrasing—use formal ontology to structure *how the agent searches* (`O2` Skill-DAG) and *how it verifies logical consistency at the boundary* (`O3`)!**

---

## Check Yourself

1. How did `exp8`'s `ContrastiveSkillHyperLoRA` stop the editor from bypassing `SkillDiagnosisHead` like it did in `exp4b`? *(By routing `>= 80%` of the Frobenius norm budget through an `M = 8` skill-basis LoRA bank weighted directly by the diagnosis probabilities $`w_m`$, plus a contrastive margin loss penalizing wrong-skill patches.)*
2. Why did `O1_TypedOntologyEncoder` hurt `unseen_fillers` (`-2.66 pp`) even though it was a *soft* differentiable layer? *(Because its sort classifier was anchored to training vocabulary strings, so unseen filler words fell outside its learned schema—classic GOFAI boundary brittleness.)*
3. Why did `U1/U2/U3` sit near `0.52–0.56` AUROC on contradictions while `O3` hit `0.974`? *(Token probability and `K`-sample consistency measure statistical familiarity, not logical satisfiability—a model can be `100%` confident and self-consistent on an impossible prompt, whereas `O3` explicitly checks formal consistency invariants.)*

Ready to see how we finally **solved Unsolved #1** (`5/5`-seed genuine RSI over step-matched `C0`!) and uncovered the exact sliding-window architectural ceiling inside `12M` native abstention? Continue to [09_genuine_stepping_stone_rsi_and_abstention.md](09_genuine_stepping_stone_rsi_and_abstention.md)!
