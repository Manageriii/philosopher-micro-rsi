# Guide 06: Calibration, Abstention & Test-Time Compute (`exp5`)

Getting an answer right is only half of reliability. A trustworthy small model also needs two more abilities:
1. **Know when it does *not* know** (calibrated confidence & abstention on hard or contradictory prompts).
2. **Think harder when it has extra compute** (test-time compute scaling across $`K = 1..32`$ rollouts).

Experiment 5 ([../exp5_reliability_and_ttc.py](../exp5_reliability_and_ttc.py), helpers in [../philosopher_v2/reliability.py](../philosopher_v2/reliability.py)) tested both across `5` seeds (`[42, 123, 2026, 777, 999]`) on our `1.5M` `M1_ar_deltanet` `A2_goldilocks_sft` checkpoints—and uncovered a surprising failure mode in token probabilities plus a Pareto win over a `2×`-larger `3.0M` model.

![Experiment 5 Reliability and TTC Scaling](../figures/fig7_exp5_reliability_and_ttc.svg)

---

## 1. Ranking (`AUROC`) vs. Honesty (`ECE`) — Two Different Skills

Before reading `exp5`'s scoreboard, separate two metrics beginners often mix up:
* **AUROC (Ranking):** Pick one *correct* rollout and one *wrong* rollout at random. What is the probability that the model assigns a higher confidence score to the correct one? `0.50` = coin flip; `1.00` = perfect sorting.
* **ECE (Expected Calibration Error — Honesty):** Group predictions into confidence buckets (`0–10%`, `10–20%`, …, `90–100%`). If a model says `"90% sure"` on 100 puzzles, it should get `90` right (`ECE = 0.00`). If it only gets `25` right, it is wildly overconfident (`ECE = 0.65`)!

One clean trick to fix overconfidence **without touching the model's accuracy** is **Temperature Scaling**: freeze the entire backbone (`0.0` drift!), train a tiny `ConfidenceHead`, and divide its raw logit $`z`$ by a single learned scalar $`T > 0`$ fit on a stratified validation split:

```math
\hat{p} = \sigma\!\left(\frac{z}{T}\right)
```

Because dividing every logit by $`T > 0`$ keeps the exact same sort order, **temperature scaling leaves `AUROC` 100% unchanged while dramatically lowering `ECE`!** Try it on CPU right now:

```python
import torch


def simple_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = (pos[:, None] > neg[None, :]).float() + 0.5 * (pos[:, None] == neg[None, :]).float()
    return float(wins.mean().item())


def simple_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 5) -> float:
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if mask.any():
            ece += float(mask.float().mean().item()) * abs(float(labels[mask].float().mean().item()) - float(probs[mask].mean().item()))
    return ece


# Overconfident logits: well-sorted (high AUROC) but way too extreme (high ECE)!
logits = torch.tensor([5.0, 4.5, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, -0.5])
labels = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])

p_raw = torch.sigmoid(logits)          # T = 1.0 (overconfident!)
p_cal = torch.sigmoid(logits / 5.0)    # T = 5.0 (temperature-scaled)

print(f"Raw (T=1.0): AUROC={simple_auroc(p_raw, labels):.3f}, ECE={simple_ece(p_raw, labels):.3f}")
print(f"Cal (T=5.0): AUROC={simple_auroc(p_cal, labels):.3f}, ECE={simple_ece(p_cal, labels):.3f} (same AUROC, much lower ECE!)")
```

Expected CPU output:
```text
Raw (T=1.0): AUROC=0.958, ECE=0.427
Cal (T=5.0): AUROC=0.958, ECE=0.332 (same AUROC, much lower ECE!)
```

---

## 2. Why `U1_min_ans_prob` Collapsed to Random (`0.481` AUROC)

In `exp5`, we evaluated `4` uncertainty estimators across `5` seeds with per-estimator 80%-coverage thresholds (`val_threshold_80` dict):

| Estimator | `ID` AUROC | `OOD` AUROC | `Comb+Adv` AUROC | `ID` / `Comb` `ECE_w` | `Abstain F1` (%) | `Contradiction Halluc.` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `U1_mean_tok_prob` (`<think>+<ans>`) | `0.869` | `0.646` | `0.878` | `0.720 / 0.865` | `9.0%` | `81.7%` |
| `U1_min_ans_prob` (`<ans>` only) | **`0.481`** | `0.515` | **`0.494`** | `0.740 / 0.888` | `10.7%` | `83.3%` |
| **`U2_conf_head`** *(frozen + T)* | `0.680` | `0.423` | `0.665` | **`0.239 / 0.365`** | **`15.7%`** | **`76.7%`** |
| **`U3_k_consistency`** (`K = 8`) | **`0.873`** | **`0.888`** | **`0.896`** | `0.459 / 0.533` | `9.1%` | `82.3%` |

Look at that wild contrast in the top two rows: **`U1_mean_tok_prob` scored `0.869` AUROC, while `U1_min_ans_prob` scored `0.481` (pure random!)**. Why?

Inspecting individual token probabilities exposed a crisp mechanistic insight:
* When an autoregressive model gets confused on a puzzle, **all of its hesitation happens inside `<think>`** (where token probabilities dip to `0.42–0.47`).
* Once `<think>` finishes writing `"a=5 b=2 c=1 clk=4"`, the `<ans>` zone simply **copies those four numbers out of `<think>` at probability `~1.0000`**, even if `<think>` was completely wrong!

Watch how `<ans>`-copying blinds `min_ans_prob` while `mean_tok_prob` catches the error immediately:

```python
import torch

# Correct rollout: confident in BOTH <think> and <ans>
think_ok = torch.tensor([0.96, 0.94, 0.98, 0.95])
ans_ok = torch.tensor([0.9999, 0.9999, 0.9998])

# Wrong rollout: hesitant inside <think> (0.42-0.47), then deterministically copies <think> into <ans>!
think_bad = torch.tensor([0.92, 0.44, 0.47, 0.88])
ans_bad = torch.tensor([0.9999, 0.9999, 0.9999])

print("U1_min_ans_prob  (ok vs bad):", round(ans_ok.min().item(), 4), "vs", round(ans_bad.min().item(), 4), "<- blind!")
print(
    "U1_mean_tok_prob (ok vs bad):",
    round(torch.cat([think_ok, ans_ok]).mean().item(), 4),
    "vs",
    round(torch.cat([think_bad, ans_bad]).mean().item(), 4),
    "<- catches hesitation!",
)
```

Expected CPU output:
```text
U1_min_ans_prob  (ok vs bad): 0.9998 vs 0.9999 <- blind!
U1_mean_tok_prob (ok vs bad): 0.9757 vs 0.8157 <- catches hesitation!
```

*Honest safety note:* `U3_k_consistency` won AUROC across every split (`0.873–0.896`, lifting ID selective accuracy from `25.9% → 39.8%` at 60% coverage), and frozen `U2_conf_head` cut `ECE_w` `2.4×–3.0×` with `0.0` backbone drift and led contradiction abstention (`15.7%` F1). Yet **`76.7%` hallucination on adversarial contradictions** shows a `1.5M` model still struggles to recognize logically impossible premises.

---

## 3. Why `self_verify@K` Beat Both Majority Voting AND a `2×`-Larger Model

Suppose you sample $`K = 32`$ candidate rollouts from the `1.5M` model on the hardest benchmark (`L2 + L3 + OOD-2op`, `N = 270` puzzles). How should you pick one final answer?

1. **Majority Vote (`maj@K`):** Pick the most frequent `<ans>`. In `exp5`, `maj@K` was **completely flat**: `4.07%` at `K=1` → **`4.07%` at `K=32`**! Why? Because when a tiny model has a bad habit, `20` out of `32` rollouts repeat the exact same wrong answer, drowning out the `2` right ones!
2. **Prompt-Only Legal Self-Verification (`self_verify@K`):** Uses **ZERO external simulator or hidden ground truth**—only facts already visible in the prompt and the model's own rollout:
   * Does `<ans>` match the final variables written at the end of `<think>`?
   * On `induce:`, does the hypothesized rule inside `<think>` actually reproduce the two input→output demo pairs given in the prompt?
   Discard any rollout that contradicts itself, *then* vote among the self-consistent survivors!

Result across all `5/5` seeds:
* `1.5M self_verify@32` reached **`6.30 ± 1.48%`** — rigorously beating `K = 1` (`+2.23 pp`, $`p = 0.00995`$), `maj@32` (`+2.23 pp`, $`p = 0.00621`$), AND `3.0M_looped_2x6 @ K = 1` (`3.18 ± 0.42%`, **`+3.12 pp`**, $`p = 0.01165`$).
* Even **`1.5M self_verify@4` (`5.11%`, `41.9 ms/prompt`)** beat **`3.0M @ K = 1` (`3.18%`, `61.7 ms/prompt`)** on `5/5` seeds (`+1.93 pp`, $`p = 0.0630`$) at **lower wall-clock latency and half the parameters**!

Watch `self_verify@K` defeat a wrong majority in 20 lines of pure Python:

```python
from collections import Counter

# K=8 rollouts: 5 repeat the same wrong habit (self-contradictory <think> vs <ans>), 2 are consistent & right!
rollouts = [
    ("a=5 b=2 -> ans 5,2", "2,5"),  # contradicts own <think>!
    ("a=5 b=2 -> ans 5,2", "2,5"),
    ("a=5 b=2 -> ans 5,2", "2,5"),
    ("a=5 b=2 -> ans 5,2", "2,5"),
    ("a=5 b=2 -> ans 5,2", "2,5"),
    ("a=5 b=2 -> ans 5,2", "5,2"),  # consistent!
    ("a=5 b=2 -> ans 5,2", "5,2"),  # consistent!
    ("a=2 b=5 -> ans 2,5", "5,2"),  # contradicts own <think>!
]


def is_self_consistent(think: str, ans: str) -> bool:
    return think.endswith(f"ans {ans}")


maj_pick = Counter(ans for _, ans in rollouts).most_common(1)[0][0]
survivors = [ans for th, ans in rollouts if is_self_consistent(th, ans)]
sv_pick = Counter(survivors).most_common(1)[0][0]

print(f"maj@8 pick:         {maj_pick} (gold=5,2 -> correct={maj_pick == '5,2'})")
print(f"self_verify@8 pick: {sv_pick} (gold=5,2 -> correct={sv_pick == '5,2'}; kept {len(survivors)}/8 consistent)")
```

Expected CPU output:
```text
maj@8 pick:         2,5 (gold=5,2 -> correct=False)
self_verify@8 pick: 5,2 (gold=5,2 -> correct=True; kept 2/8 consistent)
```

---

## Check Yourself
1. Why does temperature scaling (`z / T` with $`T > 0`$) improve `ECE` without ever changing `AUROC`? *(Dividing every score by a positive constant shrinks overconfident probabilities toward realistic frequencies while preserving the exact pairwise ordering.)*
2. Why did `1.5M self_verify@4` Pareto-dominate `3.0M @ K = 1`? *(Checking internal `<think>`/`<ans>` consistency across 4 fast `1.5M` rollouts took `41.9 ms` vs `61.7 ms` for one `3.0M` rollout while jumping from `3.18%` to `5.11%`.)*

Ready to scale everything up `33×` (`1.5M → 50M` parameters) on a single 24 GB laptop and test saturated `12M` RSI? Continue to [07_scaling_10m_50m_and_saturated_rsi.md](07_scaling_10m_50m_and_saturated_rsi.md).
