# Guide 01: Catching Fake Thinking, Dead Layers & Reward Hacking (`exp0`)

When you first look at `Philosopher v1.0` ([../checkpoints/brain.pt](../checkpoints/brain.pt)), the scoreboard looks exciting: over 10 self-play sessions, Level 1 accuracy doubled from `20.0%` to `40.0%`, and the model printed neat `<think> ... </think> <ans> ... </ans>` blocks.

Phase 0 ([../exp0_audit.py](../exp0_audit.py), results in [../results/exp0_baseline_audit.json](../results/exp0_baseline_audit.json)) put `v1.0` under a microscope and found **seven concrete bugs**. Three of them are universal traps that fool even experienced ML researchers—and you can catch all three with 15 lines of PyTorch.

![Phase 0 Forensic Audit](../figures/fig1_phase0_v1_audit.svg)

---

## 1. Catching "Fake Depth" With a 10-Line Finite-Difference Test (Bug #1)

`v1.0` claimed a "19-layer recursive encoder" (`RecursiveEncoderKDAGroup` in [../philosopher/brain.py](../philosopher/brain.py)) with a `114`-token horizon. Inside each layer, though, it only ran `LayerNorm → Linear(d, 2d) → SiLU*sigmoid → Linear(d, d)` on each token **independently**.

Think about `[B, L, d]` tensors: if a layer only applies `nn.Linear(d, d)` to the last dimension `d`, token `t = 5` **never touches** token `t = 2`! You can stack `19` or `1,000` pointwise layers and the cross-token communication stays **exact `0.0`**. Worse, `v1.0`'s Layer 20 didn't even read `h_deep`—it read `h_local` instead, leaving **`97.73%`** of `h_deep` token positions with exact **`0.0`** gradient!

Here is the exact test we used to prove zero token mixing: nudge token `0` by `+10.0` and check whether tokens `1..L-1` move at all:

```python
import torch
import torch.nn as nn

torch.manual_seed(42)

# 1. A pointwise "fake depth" stack (like v1.0 Encoder Layers 1-19)
pointwise = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16))

# 2. A real token-mixing layer (causal Conv1d with kernel_size=3)
conv = nn.Conv1d(16, 16, kernel_size=3, padding=2)


def max_cross_token_effect(fn, x: torch.Tensor) -> float:
    x_perturbed = x.clone()
    x_perturbed[:, 0, :] += 10.0  # Poke ONLY token 0!
    y_clean = fn(x)
    y_poke = fn(x_perturbed)
    # Measure how much tokens 1..L-1 changed
    return float((y_poke[:, 1:, :] - y_clean[:, 1:, :]).abs().max().item())


x = torch.randn(1, 8, 16)  # [B=1, L=8, d=16]
print("pointwise cross-token delta:", round(max_cross_token_effect(pointwise, x), 6))
print(
    "causal conv cross-token delta:",
    round(max_cross_token_effect(lambda t: conv(t.transpose(1, 2))[:, :, : t.shape[1]].transpose(1, 2), x), 4),
)
```

Expected CPU output:
```text
pointwise cross-token delta: 0.0
causal conv cross-token delta: 7.1897
```

In `exp0_baseline_audit.json`, `v1.0` Encoder Layers 1–19 returned `finite_diff_plus10_max_cross_token_delta = 0.0` and `jacobian_max_off_diagonal_norm = 0.0`, exposing a real receptive field of just **`4`** tokens (from `prompt_conv_local`) instead of the `114` tokens claimed in the docstring.

---

## 2. Catching Epiphenomenal (Fake) `<think>` via Causal Ablations (Bug #4)

Suppose a model outputs:
`<think> clk=4 even -> swap a,b -> a=5, b=2 </think> <ans> 5,2,1,4 </ans>`

How do you know whether the model actually **used** `<think>` to compute `<ans>`, or whether it computed `<ans>` straight from the prompt and wrote `<think>` as decoration (**epiphenomenal thinking**)?

You run a **same-checkpoint causal ablation**: freeze the weights, run the model normally, then re-run the *exact same weights* while corrupting `<think>` (replacing it with `<MASK>`, zeros, random tokens, or another prompt's `<think>`).

* If `<think>` is **causal**, corrupting `<think>` wrecks `<ans>`.
* If `<think>` is **fake (epiphenomenal)**, `<ans>` barely changes!

In `v1.0`, corrupting `<think>` on Passes 1–3 with `<MASK>`, zeros, random tokens (3 seeds), batch-shuffling, OR blocking `Zone 1 → Zone 0` attention changed `L1` exact accuracy by **`0.00 pp`** (`40.00% → 40.00%` on every test!). Meanwhile, blocking `Zone 1 → Zone 0` attention on **Pass 0 alone** (before any `<think>` token even exists!) dropped `L1` by **`-32.22 pp`** (`40.00% → 7.78%`). That proved `<ans>` only read Pass-0 latent `NCM` vectors projected straight from the encoder—and ignored the readable `<think>` text on Passes 1–3.

Watch both regimes side by side in a 25-line CPU simulation:

```python
import torch
import torch.nn as nn

torch.manual_seed(7)


class ToyShortcutVsCausal(nn.Module):
    def __init__(self, d: int = 16, shortcut: bool = True):
        super().__init__()
        self.shortcut = shortcut
        self.prompt_to_ans = nn.Linear(d, 4)
        self.think_to_ans = nn.Linear(d, 4)

    def forward(self, prompt_vec: torch.Tensor, think_vec: torch.Tensor) -> torch.Tensor:
        if self.shortcut:
            # Like v1.0 parallel diffusion: reads prompt directly, ignores think_vec!
            return self.prompt_to_ans(prompt_vec) + 0.0 * self.think_to_ans(think_vec)
        # Like causal AR: answer must read think_vec!
        return self.think_to_ans(think_vec)


prompt = torch.randn(64, 16)
think = torch.randn(64, 16)
think_corrupted = torch.zeros_like(think)  # Zero out <think>!

for name, use_shortcut in [("Epiphenomenal (shortcut)", True), ("Causal (<think>-driven)", False)]:
    m = ToyShortcutVsCausal(shortcut=use_shortcut)
    pred_intact = m(prompt, think).argmax(dim=-1)
    pred_corrupt = m(prompt, think_corrupted).argmax(dim=-1)
    agreement = float((pred_intact == pred_corrupt).float().mean().item()) * 100.0
    print(f"{name:26s} -> answer unchanged after zeroing <think>: {agreement:.1f}%")
```

Expected CPU output:
```text
Epiphenomenal (shortcut)   -> answer unchanged after zeroing <think>: 100.0%
Causal (<think>-driven)    -> answer unchanged after zeroing <think>: 21.9%
```

When zeroing `<think>` leaves `~100%` of answers unchanged (like `v1.0`'s `98.9%` unchanged / `0.00 pp` drop), `<think>` is a theater prop, not reasoning.

---

## 3. Catching Self-Play Reward Hacking (`max(wins, key=len)`, Bug #3)

In `v1.0` ([../philosopher/rsi_engine.py](../philosopher/rsi_engine.py) line 568), when `K = 8` rollouts solved a puzzle, the verifier checked **only `<ans>`**—and if multiple rollouts got `<ans>` right, it selected `best_think, best_ans = max(wins, key=lambda pair: len(pair[0]))`.

Picking the **longest** `<think>` without checking its math literally rewarded hallucinated gibberish! When Phase 0 ran a deterministic process verifier over all `623` self-play wins stored in `v1.0`'s vault:

* **`220 / 623` (`35.31%`) had invalid `<think>` traces** despite having 100% correct `<ans>`!
* On `induce:` rule induction, **`82 / 94` (`87.23%`) were invalid** (wrong rule, wrong intermediate state, or gibberish).
* Even on `py:` and `story:`, `109` traces wrote an intermediate variable state that directly contradicted `<ans>` (e.g. `think: "clk=8 even a=7 b=7 c=2"` paired with `ans: "7,7,2,9"`!).

Here is a minimal demo comparing `v1.0`'s `max(len)` selector against `v2.0`'s process-strict + parsimony selector:

```python
def v1_select(candidates: list[tuple[str, str]], gold_ans: str) -> tuple[str, str] | None:
    # Bug #3: checks ONLY ans, rewards longest <think>!
    wins = [(th, ans) for th, ans in candidates if ans == gold_ans]
    return max(wins, key=lambda pair: len(pair[0])) if wins else None


def v2_select(candidates: list[tuple[str, str]], gold_ans: str, gold_state: str) -> tuple[str, str] | None:
    # Fix: require BOTH exact ans AND verified process state, then prefer concise <think>
    wins = [(th, ans) for th, ans in candidates if ans == gold_ans and gold_state in th]
    return min(wins, key=lambda pair: len(pair[0])) if wins else None


rollouts = [
    ("clk=9 odd a=7 b=7 c=2", "7,7,2,9"),                              # Valid & concise
    ("clk=8 even a=7 b=7 c=2 extra hallucinated filler!!", "7,7,2,9"),  # Hallucinated & long!
    ("clk=9 odd a=0 b=0 c=0", "0,0,0,9"),                              # Wrong answer
]
print("v1_select picked:", v1_select(rollouts, gold_ans="7,7,2,9"))
print("v2_select picked:", v2_select(rollouts, gold_ans="7,7,2,9", gold_state="clk=9 odd a=7 b=7 c=2"))
```

Expected CPU output:
```text
v1_select picked: ('clk=8 even a=7 b=7 c=2 extra hallucinated filler!!', '7,7,2,9')
v2_select picked: ('clk=9 odd a=7 b=7 c=2', '7,7,2,9')
```

---

## 4. Three More Subtle Bugs Phase 0 Caught

* **Unmasked Pad Dilution (Bug #2):** Averaging Wreath magnet losses over `<PAD>` tokens diluted `box_mag` and `clk_mag` by **`1.638×`** on `L1` (`38.96%` pad tokens!). Because `v1.0` used signed `{-1, 0, +1}` matrices (`mean_negative_entry_mass = 0.735`), forcing `snap_swap=True` crashed `L1` by **`-27.78 pp`** (`40.0% → 12.2%`).
* **Exam Ambiguity & Hidden Overlap (Bug #5):** `0/270` prompts matched the vault verbatim, yet `28.12%` (`9/32`) of `L3 induce:` prompts admitted multiple distinct valid rules, and `ai_think` had `42/80` within-exam duplicates.
* **Rollback Desync & Padding Stride Bug (Bugs #6 & #7):** Session `S10` rolled back weights without rolling back `snap_clk_ready=True` (shifting `L3` `3.33% → 4.44%`), and `prose_mode` striding over batch-padded length caused `48/80` `ai_think` rows to differ between batched (`28.32%`) and single-prompt (`23.85%`) inference!

---

## Check Yourself
1. If you add `10.0` to token `0` and token `5` changes by `0.0`, can your layer ever compare token `0` and token `5`? *(No—it is pointwise.)*
2. Why did blocking `Zone 1 → Zone 0` on Pass 0 drop `L1` by `-32.22 pp` when blocking it on Passes 1–3 dropped `L1` by `0.00 pp`? *(Because Pass 0 holds encoder-projected latent NCM vectors before any `<think>` token is generated; Passes 1–3 hold the generated `<think>` tokens that `<ans>` ignores.)*

Now that we know what broke `v1.0`, let's discover how to pack maximum reasoning per parameter and per token in [02_weight_sharing_and_muon.md](02_weight_sharing_and_muon.md).
