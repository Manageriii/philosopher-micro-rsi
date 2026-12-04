#!/usr/bin/env python3
"""Experiment 4c: Philosopher v1.0 (Upgraded External RSI) vs Philosopher v2.0 on Curated Traces.

Strictly reuses the external local curated reasoning corpora (`ai_reasoning_think.jsonl`
+ `verifiable_frontier.jsonl`, passed ONLY via `--curated-dir` or `PHILOSOPHER_CURATED_DIR`
— NEVER hardcoded paths, NEVER copied into git, strictly zero-leakage filtered against
`vault/fixed_exam.json` at Jaccard < 0.70) to compare 5 apples-to-apples arms across
5 seeds [42, 123, 2026, 777, 999]:

  1. `v1_0_baseline`             : Untouched `checkpoints/brain.pt` (reporting BOTH
                                   pre-rollback `snap_clk=False` [S10 exact] and saved
                                   `snap_clk=True`, batched & Bug-#7-clean unbatched
                                   `ai_think`, full-80 & unique-38).
  2. `v1_0_fixed_data_control`   : From `checkpoints/brain.pt`, step-matched training on
                                   clean curated train + L1 bootstrap ONLY (no self-play).
  3. `v1_0_better_rsi_curated`   : From `checkpoints/brain.pt` via external adapter fixing
                                   ALL 6 v1.0 defects WITHOUT editing `philosopher/*` or
                                   overwriting `checkpoints/brain.pt`:
                                     - Process-strict verification (kills `max(len)` hack)
                                     - Online RLOO/Contrastive RSI (wins AND losses + KL)
                                     - Disjoint `val_exam_v2` only (no `fixed_exam` leak)
                                     - Atomic weight+flag snapshots (fixes Bug #6)
                                     - Continuous EMA accuracy (no hardcoded `0.72` reset)
                                     - Unbatched `prose_mode=True` eval & pure-domain chunks
                                       (fixes Bug #7 and `rsi_engine.py:529` mixed chunk bug)
  4. `v2_0_curated_fixed_control`: `PhilosopherV2Model` trained on exact same clean
                                   curated train + L1 bootstrap ONLY (matched steps &
                                   curated exposure, zero self-play).
  5. `v2_0_curated_rsi`          : Exact same `PhilosopherV2Model` trained with exact same
                                   curated traces + procedural bootstrap + winning Phase 2
                                   RSI loop (Goldilocks + RLOO/SimPO + Schulman KL).

HARD SAFETY GUARDS:
  - `philosopher/*` is NEVER modified; `checkpoints/brain.pt` SHA-256 is verified identical
    before and after every run.
  - All trained checkpoints save strictly to gitignored `checkpoints_v2/exp4c/`.
  - All JSON results (`results/exp4c_v1_vs_v2_curated_rsi.json`) pass `assert_privacy_clean`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher.brain import BLOCK_LEN, THINK_LEN, PhilosopherBrain
from philosopher.rsi_engine import collate_prompts_only, collate_records, decode_zones
from philosopher.tokenizer import PhilosopherTokenizer

from philosopher_v2.checkpoint import (
    load_model_from_checkpoint,
    save_checkpoint,
    save_json_clean,
)
from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.curated_data import (
    CuratedDatasetBundle,
    audit_curated_zero_leakage,
    deduplicate_ai_think_exam,
    load_curated_splits,
    make_synthetic_curated_smoke_bundle,
    tokenizer_agnostic_concept_overlap,
)
from philosopher_v2.eval_bridge import aggregate_seed_metrics, resolve_device
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    audit_zero_leakage,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    load_fixed_exam_v1,
    normalize_prompt,
)
from philosopher_v2.optimizers import build_cosine_schedule, build_optimizer, clip_grad_norm_unique
from philosopher_v2.process_verifier import (
    select_best_rollout,
    select_near_miss_failure,
    verify_trace,
)
from philosopher_v2.rsi_algorithms import (
    AdaptiveTempController,
    GoldilocksFrontierChallenger,
    RSISessionRunner,
    collate_prompt_resp_batch,
    compute_group_advantages,
    compute_rloo_grpo_loss,
    compute_sft_loss,
    compute_simpo_dpo_loss,
    encode_text_compat,
    evaluate_exam_levels,
    evaluate_split_strict,
    extract_think_ans_from_gen,
    format_response_text,
    get_pad_id,
    make_preset_rsi_config,
    paired_rsi_vs_control_stats,
    schulman_reverse_kl,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from exp4_rsi_showdown import (
    DEFAULT_SEEDS,
    build_or_load_tokenizer,
    build_preset_config,
    generate_l1_bootstrap_pool,
    resolve_tokenizer_for_checkpoint,
    set_all_seeds,
)


BRAIN_V1_REL_PATH = Path("checkpoints/brain.pt")
TOK_V1_REL_PATH = Path("checkpoints/tokenizer.json")
STATE_V1_REL_PATH = Path("vault/rsi_state.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# =====================================================================
# 1. External Wrapper for Untouched Philosopher v1.0 (`PhilosopherBrain`)
# =====================================================================

class V1BrainExternalAdapter:
    """Read-only loader & bug-fixed external trainer/evaluator for Philosopher 1.0.

    NEVER modifies `philosopher/*` or `checkpoints/brain.pt`. Fixes all 6 v1.0 bugs
    externally: process verification, RLOO/contrastive negative learning + KL anchor,
    atomic weight+flag snapshots, disjoint `val_exam_v2` gating, continuous EMA acc,
    and Bug-#7-clean unbatched `prose_mode=True` evaluation.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        snap_clk: bool = False,
        snap_swap: bool = False,
        clk_dz: float = 0.05,
        box_dz: float = 0.05,
    ) -> None:
        self.device = device
        self.tok = PhilosopherTokenizer.load(str(TOK_V1_REL_PATH))
        self.brain = PhilosopherBrain(
            base_vocab=len(self.tok.base_to_id),
            mod_vocab=len(self.tok.mod_to_id),
            mask_base_id=self.tok.base_to_id["<MASK>"],
        ).to(device)
        sd = torch.load(BRAIN_V1_REL_PATH, map_location=device, weights_only=True)
        self.brain.load_state_dict(sd, strict=True)
        self.brain.eval()
        self.flags: dict[str, Any] = {
            "clk_dz": float(clk_dz),
            "box_dz": float(box_dz),
            "snap_swap": bool(snap_swap),
            "snap_clk": bool(snap_clk),
        }

    def clone(self) -> "V1BrainExternalAdapter":
        other = V1BrainExternalAdapter.__new__(V1BrainExternalAdapter)
        other.device = self.device
        other.tok = self.tok
        other.brain = copy.deepcopy(self.brain).to(self.device)
        other.flags = dict(self.flags)
        return other

    def snapshot_atomic(self) -> dict[str, Any]:
        """Fixes Bug #6: snapshots BOTH weights AND gear flags atomically."""
        return {
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.brain.state_dict().items()},
            "flags": dict(self.flags),
        }

    def restore_atomic(self, snap: dict[str, Any]) -> None:
        self.brain.load_state_dict({k: v.to(self.device) for k, v in snap["state_dict"].items()})
        self.flags = dict(snap["flags"])

    def save_to_v2_dir(self, path: Path, metadata: dict[str, Any]) -> Path:
        """Saves upgraded v1.0 weights strictly into gitignored `checkpoints_v2/exp4c/`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().clone() for k, v in self.brain.state_dict().items()}
        torch.save(sd, path)
        sidecar = {
            "format_version": "philosopher_v1_external_adapter_1",
            "flags": dict(self.flags),
            "param_count": sum(p.numel() for p in self.brain.parameters()),
            "metadata": metadata,
        }
        save_json_clean(path.with_suffix(".json"), sidecar)
        return path

    def load_from_v2_dir(self, path: Path) -> None:
        sd = torch.load(path, map_location=self.device, weights_only=True)
        self.brain.load_state_dict(sd, strict=True)
        side_p = path.with_suffix(".json")
        if side_p.exists():
            with open(side_p, "r", encoding="utf-8") as fh:
                side = json.load(fh)
            if "flags" in side:
                self.flags = dict(side["flags"])

    def compute_pass3_logprobs(
        self,
        records: Sequence[dict[str, Any]],
        *,
        prose_mode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable Pass-3 per-supertoken logprobs + mask + entropy + gear reg."""
        pb, pm, tb, tm, tw, _ = collate_records(list(records), self.tok, str(self.device))
        b_logs, m_logs, b_mag, c_mag = self.brain(
            pb,
            pm,
            clk_dz=self.flags["clk_dz"],
            box_dz=self.flags["box_dz"],
            snap_swap=self.flags["snap_swap"],
            snap_clk=self.flags["snap_clk"],
            explore_temp=0.0,
            prose_mode=prose_mode,
        )
        lp_b = F.log_softmax(b_logs[-1].float(), dim=-1)
        lp_m = F.log_softmax(m_logs[-1].float(), dim=-1)
        tok_lp = lp_b.gather(-1, tb.unsqueeze(-1)).squeeze(-1) + 0.5 * lp_m.gather(
            -1, tm.unsqueeze(-1)
        ).squeeze(-1)
        probs_b = lp_b.exp()
        tok_ent = -(probs_b * lp_b).sum(dim=-1)
        # Mask non-PAD target slots cleanly (tb != 0)
        mask = (tb != 0).float()
        reg = (b_mag + c_mag) if not prose_mode else torch.tensor(0.0, device=self.device)
        return tok_lp, mask, tok_ent, reg

    def compute_v1_multipass_sft_loss(
        self,
        records: Sequence[dict[str, Any]],
        *,
        prose_mode: bool,
        ref_adapter: "V1BrainExternalAdapter | None" = None,
        kl_beta: float = 0.0,
        lam_gear: float = 0.20,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Multi-pass diffusion SFT loss (Passes 0..3) with optional Schulman reverse-KL anchor."""
        pb, pm, tb, tm, tw, _ = collate_records(list(records), self.tok, str(self.device))
        b_logs, m_logs, b_mag, c_mag = self.brain(
            pb,
            pm,
            clk_dz=self.flags["clk_dz"],
            box_dz=self.flags["box_dz"],
            snap_swap=self.flags["snap_swap"],
            snap_clk=self.flags["snap_clk"],
            explore_temp=0.0,
            prose_mode=prose_mode,
        )
        denom = tw.sum().clamp(min=1.0)

        def _pl(bl: torch.Tensor, ml: torch.Tensor) -> torch.Tensor:
            cb = F.cross_entropy(bl.reshape(-1, self.brain.base_vocab), tb.reshape(-1), reduction="none")
            cm = F.cross_entropy(ml.reshape(-1, self.brain.mod_vocab), tm.reshape(-1), reduction="none")
            return ((cb + 0.5 * cm) * tw.reshape(-1)).sum() / denom

        sft = (
            0.15 * _pl(b_logs[0], m_logs[0])
            + 0.25 * _pl(b_logs[1], m_logs[1])
            + 0.40 * _pl(b_logs[2], m_logs[2])
            + 1.00 * _pl(b_logs[3], m_logs[3])
        )
        reg = lam_gear * (b_mag + c_mag) if not prose_mode else torch.tensor(0.0, device=self.device)
        loss = sft + reg

        kl_val = 0.0
        if ref_adapter is not None and kl_beta > 0.0:
            lp_b = F.log_softmax(b_logs[-1].float(), dim=-1).gather(-1, tb.unsqueeze(-1)).squeeze(-1)
            mask = (tb != 0).float()
            with torch.no_grad():
                rb_logs, _, _, _ = ref_adapter.brain(
                    pb,
                    pm,
                    clk_dz=ref_adapter.flags["clk_dz"],
                    box_dz=ref_adapter.flags["box_dz"],
                    snap_swap=ref_adapter.flags["snap_swap"],
                    snap_clk=ref_adapter.flags["snap_clk"],
                    explore_temp=0.0,
                    prose_mode=prose_mode,
                )
                ref_lp_b = F.log_softmax(rb_logs[-1].float(), dim=-1).gather(-1, tb.unsqueeze(-1)).squeeze(-1)
            kl = (schulman_reverse_kl(lp_b, ref_lp_b) * mask).sum() / mask.sum().clamp(min=1.0)
            loss = loss + kl_beta * kl
            kl_val = float(kl.detach().item())

        return loss, {"loss": float(loss.detach().item()), "sft": float(sft.detach().item()), "kl": kl_val}

    @torch.no_grad()
    def sample_rollouts_v1(
        self,
        challenges: Sequence[dict[str, Any]],
        *,
        k_rollouts: int,
        temperature: float,
        prose_mode: bool,
        batch_size: int = 24,
    ) -> list[dict[str, Any]]:
        """Generates K stochastic rollouts on v1.0 (pure-domain chunks -> fixes rsi_engine:529)."""
        self.brain.eval()
        groups: list[dict[str, Any]] = []
        for start in range(0, len(challenges), batch_size):
            sub = challenges[start : start + batch_size]
            B_sub = len(sub)
            rep_prompts = [ch["prompt"] for ch in sub for _ in range(k_rollouts)]
            pb, pm = collate_prompts_only(rep_prompts, self.tok, str(self.device))
            b_logs, m_logs, _, _ = self.brain(
                pb,
                pm,
                clk_dz=self.flags["clk_dz"],
                box_dz=self.flags["box_dz"],
                snap_swap=self.flags["snap_swap"],
                snap_clk=self.flags["snap_clk"],
                explore_temp=float(temperature),
                prose_mode=prose_mode,
            )
            bl_fin = b_logs[-1].float()
            ml_fin = m_logs[-1].float()

            # Greedy slot 0
            pb_g, pm_g = collate_prompts_only([ch["prompt"] for ch in sub], self.tok, str(self.device))
            bg_logs, mg_logs, _, _ = self.brain(
                pb_g,
                pm_g,
                clk_dz=self.flags["clk_dz"],
                box_dz=self.flags["box_dz"],
                snap_swap=self.flags["snap_swap"],
                snap_clk=self.flags["snap_clk"],
                explore_temp=0.0,
                prose_mode=prose_mode,
            )

            probs_fin = F.softmax(bl_fin, dim=-1)
            max_conf, greedy_b = probs_fin.max(dim=-1)
            # Sample via Gumbel on finite-temperature logits
            u_rand = torch.rand_like(bl_fin).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u_rand)) * (0.40 * max(0.1, float(temperature)))
            sampled_b = (bl_fin + gumbel).argmax(dim=-1)
            cand_b = torch.where(max_conf >= 0.92, greedy_b, sampled_b).view(B_sub, k_rollouts, BLOCK_LEN)
            cand_m = ml_fin.argmax(dim=-1).view(B_sub, k_rollouts, BLOCK_LEN)
            cand_b[:, 0] = bg_logs[-1].argmax(dim=-1)
            cand_m[:, 0] = mg_logs[-1].argmax(dim=-1)

            # Mean logprob per rollout for verified parsimony selection (replaces max(len) hack!)
            logp_fin = F.log_softmax(bl_fin, dim=-1).view(B_sub, k_rollouts, BLOCK_LEN, -1)
            chosen_lp = logp_fin.gather(-1, cand_b.unsqueeze(-1)).squeeze(-1)
            non_pad = (cand_b != 0).float()
            mean_lps = ((chosen_lp * non_pad).sum(dim=-1) / non_pad.sum(dim=-1).clamp(min=1.0)).cpu().tolist()

            b_rows = cand_b.reshape(-1, BLOCK_LEN).cpu().tolist()
            m_rows = cand_m.reshape(-1, BLOCK_LEN).cpu().tolist()

            for i, ch in enumerate(sub):
                res_list = []
                th_list = []
                an_list = []
                uniq = set()
                for ki in range(k_rollouts):
                    row = i * k_rollouts + ki
                    th_s, an_s = decode_zones(b_rows[row], m_rows[row], self.tok)
                    th_clean = th_s.replace("<think>", "").replace("</think>", "").strip()
                    res = verify_trace(
                        ch["prompt"], th_clean, an_s, known_gold=ch.get("ans"), mode="process_strict"
                    )
                    res_list.append(res)
                    th_list.append(th_clean)
                    an_list.append(an_s)
                    uniq.add((th_clean, an_s))
                groups.append(
                    {
                        "challenge": ch,
                        "results": res_list,
                        "thinks": th_list,
                        "answers": an_list,
                        "mean_logprobs": mean_lps[i],
                        "unique_ratio": len(uniq) / max(1, k_rollouts),
                    }
                )
        return groups

    @torch.no_grad()
    def eval_verifiable_items(
        self,
        items: Sequence[dict[str, Any]],
        *,
        prose_mode: bool = False,
        unbatched: bool = False,
        batch_size: int = 32,
    ) -> dict[str, float]:
        self.brain.eval()
        ans_ok = 0
        proc_ok = 0
        full_ok = 0
        step_bs = 1 if unbatched else batch_size

        for start in range(0, len(items), step_bs):
            chunk = items[start : start + step_bs]
            pb, pm = collate_prompts_only([it["prompt"] for it in chunk], self.tok, str(self.device))
            b_logs, m_logs, _, _ = self.brain(
                pb,
                pm,
                clk_dz=self.flags["clk_dz"],
                box_dz=self.flags["box_dz"],
                snap_swap=self.flags["snap_swap"],
                snap_clk=self.flags["snap_clk"],
                explore_temp=0.0,
                prose_mode=prose_mode,
            )
            pb_pred = b_logs[-1].argmax(dim=-1).cpu().tolist()
            pm_pred = m_logs[-1].argmax(dim=-1).cpu().tolist()
            for i, it in enumerate(chunk):
                th_s, an_s = decode_zones(pb_pred[i], pm_pred[i], self.tok)
                th_clean = th_s.replace("<think>", "").replace("</think>", "").strip()
                res = verify_trace(
                    it["prompt"], th_clean, an_s, known_gold=it.get("ans"), mode="process_strict"
                )
                ans_ok += int(res.ans_ok)
                proc_ok += int(res.proc_ok)
                full_ok += int(res.accepted)

        n = max(1, len(items))
        return {
            "ans_exact_pct": round(100.0 * ans_ok / n, 2),
            "proc_valid_pct": round(100.0 * proc_ok / n, 2),
            "strict_exact_pct": round(100.0 * full_ok / n, 2),
            "n": len(items),
        }

    @torch.no_grad()
    def eval_ai_think_items(
        self,
        items: Sequence[dict[str, Any]],
        *,
        unbatched: bool = True,
    ) -> dict[str, float]:
        """Evaluates `ai_think` returning BOTH legacy v1.0 token overlap AND tokenizer-agnostic word F1/recall."""
        self.brain.eval()
        specials = {0, 1, 2, 3, 4, 5, 6, 7}
        tok_overlaps: list[float] = []
        word_recalls: list[float] = []
        word_f1s: list[float] = []

        step_bs = 1 if unbatched else max(1, len(items))
        for start in range(0, len(items), step_bs):
            chunk = items[start : start + step_bs]
            pb, pm, tb, _, _, _ = collate_records(list(chunk), self.tok, str(self.device))
            b_logs, m_logs, _, _ = self.brain(
                pb,
                pm,
                clk_dz=self.flags["clk_dz"],
                box_dz=self.flags["box_dz"],
                snap_swap=self.flags["snap_swap"],
                snap_clk=self.flags["snap_clk"],
                explore_temp=0.0,
                prose_mode=True,
            )
            pred_b = b_logs[-1].argmax(dim=-1)
            pred_m = m_logs[-1].argmax(dim=-1)
            pred_b_list = pred_b.cpu().tolist()
            pred_m_list = pred_m.cpu().tolist()

            for i, it in enumerate(chunk):
                t_set = {int(x) for x in tb[i, :THINK_LEN].cpu().tolist() if x not in specials}
                p_set = {int(x) for x in pred_b[i, :THINK_LEN].cpu().tolist() if x not in specials}
                if t_set:
                    tok_overlaps.append(len(t_set & p_set) / float(len(t_set)))
                th_pred, _ = decode_zones(pred_b_list[i], pred_m_list[i], self.tok)
                w_ov = tokenizer_agnostic_concept_overlap(th_pred, str(it.get("think", "")))
                word_recalls.append(w_ov["recall_pct"])
                word_f1s.append(w_ov["f1_pct"])

        n = max(1, len(items))
        return {
            "v1_tok_concept_pct": round(100.0 * sum(tok_overlaps) / max(1, len(tok_overlaps)), 2),
            "word_concept_recall_pct": round(sum(word_recalls) / n, 2),
            "word_concept_f1_pct": round(sum(word_f1s) / n, 2),
            "n": len(items),
        }


def evaluate_v1_full(
    adapter: V1BrainExternalAdapter,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    ai_think_unique38: list[dict[str, Any]],
    ood_induce: dict[str, list[dict[str, Any]]],
    long_horizon: dict[str, list[dict[str, Any]]],
    curated: CuratedDatasetBundle,
    batch_size: int = 32,
) -> dict[str, Any]:
    l1 = adapter.eval_verifiable_items(fixed_exam["1"], prose_mode=False, batch_size=batch_size)
    l2 = adapter.eval_verifiable_items(fixed_exam["2"], prose_mode=False, batch_size=batch_size)
    l3 = adapter.eval_verifiable_items(fixed_exam["3"], prose_mode=False, batch_size=batch_size)
    ai_80_unbatched = adapter.eval_ai_think_items(fixed_exam["ai_think"], unbatched=True)
    ai_80_batched = adapter.eval_ai_think_items(fixed_exam["ai_think"], unbatched=False)
    ai_38_clean = adapter.eval_ai_think_items(ai_think_unique38, unbatched=True)

    ood = {
        k: adapter.eval_verifiable_items(v, prose_mode=False, batch_size=batch_size)
        for k, v in ood_induce.items()
    }
    lh = {
        k: adapter.eval_verifiable_items(v, prose_mode=False, batch_size=max(8, batch_size // 2))
        for k, v in long_horizon.items()
    }
    cur_ver = adapter.eval_verifiable_items(curated.verifiable_test, prose_mode=True, unbatched=True)
    cur_ai = adapter.eval_ai_think_items(curated.ai_think_test, unbatched=True)

    return {
        "fixed_exam_v1": {
            "L1": l1,
            "L2": l2,
            "L3": l3,
            "ai_think_80_unbatched_clean": ai_80_unbatched,
            "ai_think_80_batched_legacy": ai_80_batched,
            "ai_think_38_unique_clean": ai_38_clean,
        },
        "ood_induce_v2": ood,
        "long_horizon_v2": lh,
        "curated_heldout": {
            "verifiable_test": cur_ver,
            "ai_think_test": cur_ai,
        },
        "headline": {
            "L1_ans_exact": l1["ans_exact_pct"],
            "L2_ans_exact": l2["ans_exact_pct"],
            "L3_ans_exact": l3["ans_exact_pct"],
            "L1_strict_exact": l1["strict_exact_pct"],
            "L2_strict_exact": l2["strict_exact_pct"],
            "L3_strict_exact": l3["strict_exact_pct"],
            "ai_think_38_word_f1": ai_38_clean["word_concept_f1_pct"],
            "ai_think_38_word_recall": ai_38_clean["word_concept_recall_pct"],
            "ai_think_38_v1_tok_pct": ai_38_clean["v1_tok_concept_pct"],
            "curated_ai_test_word_f1": cur_ai["word_concept_f1_pct"],
            "curated_ver_test_ans_exact": cur_ver["ans_exact_pct"],
            "ood_2op_strict": ood["ood_2op"]["strict_exact_pct"],
            "ood_3op_strict": ood["ood_3op"]["strict_exact_pct"],
            "py_16op_strict": lh["py_16op"]["strict_exact_pct"],
            "story_16op_strict": lh["story_16op"]["strict_exact_pct"],
        },
    }


def train_v1_fixed_data_control(
    start_adapter: V1BrainExternalAdapter,
    boot_pool: list[dict[str, Any]],
    curated: CuratedDatasetBundle,
    *,
    seed: int,
    n_sessions: int,
    steps_per_session: int,
    batch_size: int,
    lr: float,
    curated_step_frac: float = 0.40,
) -> tuple[V1BrainExternalAdapter, dict[str, Any]]:
    """`v1_0_fixed_data_control`: exact deterministic curated/procedural step counts per session (no self-play)."""
    adapter = start_adapter.clone()
    ref_adapter = start_adapter.clone()
    ref_adapter.brain.eval()
    for p in ref_adapter.brain.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(adapter.brain.parameters(), lr=lr, weight_decay=1e-4)
    rng = random.Random(seed + 301)
    curated_train = curated.all_train
    cur_per_sess = int(round(steps_per_session * curated_step_frac)) if curated_train else 0
    proc_per_sess = max(0, steps_per_session - cur_per_sess)
    curated_steps = 0
    proc_steps = 0
    losses: list[float] = []
    t0 = time.time()

    adapter.brain.train()
    for _sess in range(n_sessions):
        schedule = ([True] * cur_per_sess) + ([False] * proc_per_sess)
        rng.shuffle(schedule)
        for use_cur in schedule:
            opt.zero_grad(set_to_none=True)
            if use_cur:
                recs = rng.choices(curated_train, k=min(batch_size, len(curated_train)))
                loss, m = adapter.compute_v1_multipass_sft_loss(
                    recs, prose_mode=True, ref_adapter=ref_adapter, kl_beta=0.02
                )
                curated_steps += 1
            else:
                recs = rng.choices(boot_pool, k=min(batch_size, len(boot_pool)))
                loss, m = adapter.compute_v1_multipass_sft_loss(
                    recs, prose_mode=False, ref_adapter=ref_adapter, kl_beta=0.02
                )
                proc_steps += 1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.brain.parameters(), 1.0)
            opt.step()
            losses.append(m["loss"])

    adapter.brain.eval()
    return adapter, {
        "total_grad_steps": curated_steps + proc_steps,
        "curated_grad_steps": curated_steps,
        "procedural_grad_steps": proc_steps,
        "total_rollouts": 0,
        "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def train_v1_better_rsi_curated(
    start_adapter: V1BrainExternalAdapter,
    boot_pool: list[dict[str, Any]],
    curated: CuratedDatasetBundle,
    val_exam: dict[str, list[dict[str, Any]]],
    *,
    seed: int,
    n_sessions: int,
    steps_per_session: int,
    n_challenges: int,
    k_rollouts: int,
    batch_size: int,
    lr: float,
    curated_step_frac: float = 0.40,
    banned_prompts: set[str] | None = None,
) -> tuple[V1BrainExternalAdapter, dict[str, Any]]:
    """`v1_0_better_rsi_curated`: upgraded external RSI with exact curated step parity, persistent optimizer & atomic val rollback."""
    adapter = start_adapter.clone()
    ref_adapter = start_adapter.clone()
    ref_adapter.brain.eval()
    for p in ref_adapter.brain.parameters():
        p.requires_grad_(False)

    all_banned = set(banned_prompts) if banned_prompts else collect_banned_exam_prompts(".")
    for v_items in val_exam.values():
        for it in v_items:
            if "prompt" in it:
                all_banned.add(normalize_prompt(it["prompt"]))

    challenger = GoldilocksFrontierChallenger(
        seed=seed + 1103, banned_prompts=all_banned, partition_seed=OOD_PARTITION_SEED
    )
    temp_ctrl = AdaptiveTempController(base_temp=0.85, min_temp=0.55, max_temp=1.20)
    rng = random.Random(seed + 401)
    curated_train = curated.all_train
    cur_per_sess = int(round(steps_per_session * curated_step_frac)) if curated_train else 0
    rsi_per_sess = max(0, steps_per_session - cur_per_sess)

    # Persistent optimizer across sessions (matching fixed-data control!)
    opt = torch.optim.AdamW(adapter.brain.parameters(), lr=lr, weight_decay=1e-4)

    discovered: list[dict[str, Any]] = []
    total_grad_steps = 0
    curated_steps = 0
    rl_steps = 0
    total_rollouts = 0
    rollbacks = 0
    history: list[dict[str, Any]] = []
    t0 = time.time()

    # Continuous EMA accuracy + atomic val_exam_v2 baseline (fixes Bug #6 & 0.72 reset!)
    init_l1 = adapter.eval_verifiable_items(val_exam["1"], prose_mode=False, batch_size=batch_size)
    init_l2 = adapter.eval_verifiable_items(val_exam["2"], prose_mode=False, batch_size=batch_size)
    best_val_score = 0.5 * (init_l1["strict_exact_pct"] + init_l2["strict_exact_pct"])
    running_ema_acc = init_l1["strict_exact_pct"] / 100.0

    for sess in range(1, n_sessions + 1):
        pre_snap = adapter.snapshot_atomic()
        challenges = challenger.sample_batch(n_challenges, use_goldilocks=True)
        groups = adapter.sample_rollouts_v1(
            challenges,
            k_rollouts=k_rollouts,
            temperature=temp_ctrl.temp,
            prose_mode=False,
            batch_size=min(24, max(4, n_challenges)),
        )
        total_rollouts += len(challenges) * k_rollouts

        sess_wins: list[dict[str, Any]] = []
        rl_groups: list[dict[str, Any]] = []
        contrastive_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        pass_rates: list[float] = []
        uniq_ratios: list[float] = []

        for g in groups:
            ch = g["challenge"]
            res_list = g["results"]
            pr = sum(1 for r in res_list if r.accepted) / max(1, len(res_list))
            pass_rates.append(pr)
            uniq_ratios.append(g["unique_ratio"])
            challenger.record_outcome(ch["curriculum_gene"], pr)

            win_i = select_best_rollout(res_list, g["mean_logprobs"], allow_length_hack=False)
            if win_i is not None:
                wr = res_list[win_i]
                w_rec = {
                    "prompt": ch["prompt"],
                    "think": wr.canonical_think,
                    "ans": wr.pred_ans,
                    "domain": ch["domain"],
                    "level": ch["level"],
                }
                sess_wins.append(w_rec)
                fail_i = select_near_miss_failure(res_list)
                if fail_i is not None:
                    fr = res_list[fail_i]
                    l_rec = {
                        "prompt": ch["prompt"],
                        "think": fr.canonical_think,
                        "ans": fr.pred_ans,
                        "domain": ch["domain"],
                        "level": ch["level"],
                    }
                    contrastive_pairs.append((w_rec, l_rec))

            n_acc = sum(1 for r in res_list if r.accepted)
            rews = [1.0 if r.accepted else 0.0 for r in res_list]
            if 0 < n_acc < len(res_list):
                g["rl_rewards"] = rews
                rl_groups.append(g)

        discovered.extend(sess_wins)
        if len(discovered) > 6000:
            discovered = discovered[-6000:]

        mean_pr = sum(pass_rates) / max(1, len(pass_rates))
        mean_uniq = sum(uniq_ratios) / max(1, len(uniq_ratios))
        running_ema_acc = 0.85 * running_ema_acc + 0.15 * mean_pr
        temp_ctrl.update(mean_uniq, mean_pr)

        # Precompute old policy logprobs in eval() mode for RLOO groups
        cached_rl: list[tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor]] = []
        if rl_groups:
            adapter.brain.eval()
            g_per_b = max(1, batch_size // k_rollouts)
            rng.shuffle(rl_groups)
            with torch.no_grad():
                for gs in range(0, len(rl_groups), g_per_b):
                    sub_g = rl_groups[gs : gs + g_per_b]
                    flat_recs = []
                    rew_rows = []
                    for gi in sub_g:
                        ch = gi["challenge"]
                        rew_rows.append(
                            gi.get("rl_rewards") or [1.0 if r.accepted else 0.0 for r in gi["results"]]
                        )
                        for th_s, an_s in zip(gi["thinks"], gi["answers"]):
                            flat_recs.append(
                                {"prompt": ch["prompt"], "think": th_s, "ans": an_s, "domain": ch["domain"]}
                            )
                    old_lp, _, _, _ = adapter.compute_pass3_logprobs(flat_recs, prose_mode=False)
                    rew_t = torch.tensor(rew_rows, dtype=torch.float32, device=adapter.device)
                    adv_t = compute_group_advantages(rew_t, advantage_type="rloo").reshape(-1)
                    cached_rl.append((flat_recs, old_lp.detach(), adv_t))

        # Exact deterministic curated/RSI schedule per session (100% matched across all 4 arms!)
        adapter.brain.train()
        sess_losses: list[float] = []
        schedule = ([True] * cur_per_sess) + ([False] * rsi_per_sess)
        rng.shuffle(schedule)
        rsi_idx = 0

        for use_cur in schedule:
            opt.zero_grad(set_to_none=True)
            if use_cur:
                recs = rng.choices(curated_train, k=min(batch_size, len(curated_train)))
                loss, m = adapter.compute_v1_multipass_sft_loss(
                    recs, prose_mode=True, ref_adapter=ref_adapter, kl_beta=0.02
                )
                curated_steps += 1
            else:
                r_sub = rng.random()
                if cached_rl and r_sub < 0.55:
                    flat_recs, old_lp, adv_t = cached_rl[rsi_idx % len(cached_rl)]
                    cur_lp, mask, _, reg = adapter.compute_pass3_logprobs(flat_recs, prose_mode=False)
                    denom = mask.sum().clamp(min=1.0)
                    ratio = torch.exp((cur_lp - old_lp).clamp(-10.0, 10.0))
                    adv_tok = adv_t.unsqueeze(-1)
                    pg = -torch.minimum(ratio * adv_tok, ratio.clamp(0.8, 1.2) * adv_tok)
                    pg_loss = (pg * mask).sum() / denom
                    with torch.no_grad():
                        ref_lp, _, _, _ = ref_adapter.compute_pass3_logprobs(flat_recs, prose_mode=False)
                    kl = (schulman_reverse_kl(cur_lp, ref_lp) * mask).sum() / denom
                    loss = pg_loss + 0.04 * kl + 0.15 * reg
                    m = {"loss": float(loss.detach().item())}
                    rl_steps += 1
                elif contrastive_pairs and r_sub < 0.75:
                    sub_p = rng.choices(contrastive_pairs, k=min(batch_size, max(2, len(contrastive_pairs))))
                    lp_w, mw, _, rw = adapter.compute_pass3_logprobs([p[0] for p in sub_p], prose_mode=False)
                    lp_l, ml, _, rl = adapter.compute_pass3_logprobs([p[1] for p in sub_p], prose_mode=False)
                    avg_w = (lp_w * mw).sum(dim=-1) / mw.sum(dim=-1).clamp(min=1.0)
                    avg_l = (lp_l * ml).sum(dim=-1) / ml.sum(dim=-1).clamp(min=1.0)
                    margin = 2.0 * (avg_w - avg_l) - 0.5
                    loss = -F.logsigmoid(margin).mean() + 0.25 * (-avg_w.mean()) + 0.10 * (rw + rl)
                    m = {"loss": float(loss.detach().item())}
                    rl_steps += 1
                else:
                    pool = (sess_wins + discovered) if (sess_wins or discovered) else boot_pool
                    n_rep = batch_size // 2
                    recs = rng.choices(boot_pool, k=min(n_rep, len(boot_pool))) + rng.choices(
                        pool, k=max(1, batch_size - n_rep)
                    )
                    loss, m = adapter.compute_v1_multipass_sft_loss(
                        recs, prose_mode=False, ref_adapter=ref_adapter, kl_beta=0.02
                    )
                rsi_idx += 1

            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.brain.parameters(), 1.0)
            opt.step()
            total_grad_steps += 1
            sess_losses.append(m["loss"])

        # Atomic val_exam_v2 rollback guard (actively fixes Bug #6: restores weights + flags together!)
        val_l1 = adapter.eval_verifiable_items(val_exam["1"], prose_mode=False, batch_size=batch_size)
        val_l2 = adapter.eval_verifiable_items(val_exam["2"], prose_mode=False, batch_size=batch_size)
        cur_val_score = 0.5 * (val_l1["strict_exact_pct"] + val_l2["strict_exact_pct"])
        rolled_back = False
        if cur_val_score < best_val_score - 2.0:
            adapter.restore_atomic(pre_snap)
            rolled_back = True
            rollbacks += 1
        elif cur_val_score > best_val_score:
            best_val_score = cur_val_score

        history.append(
            {
                "session": sess,
                "verified_wins": len(sess_wins),
                "rl_groups": len(rl_groups),
                "contrastive_pairs": len(contrastive_pairs),
                "running_ema_acc": round(running_ema_acc, 4),
                "val_L1_strict": val_l1["strict_exact_pct"],
                "val_L2_strict": val_l2["strict_exact_pct"],
                "rolled_back_atomic": rolled_back,
                "mean_loss": round(sum(sess_losses) / max(1, len(sess_losses)), 4),
            }
        )

    adapter.brain.eval()
    return adapter, {
        "total_grad_steps": total_grad_steps,
        "curated_grad_steps": curated_steps,
        "rl_contrastive_grad_steps": rl_steps,
        "total_rollouts": total_rollouts,
        "discovered_count": len(discovered),
        "atomic_rollbacks": rollbacks,
        "history": history,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


# =====================================================================
# 2. Philosopher v2.0 Curated Evaluators & Matched Fixed vs RSI Runners
# =====================================================================

def _collate_bucketed(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV2Tokenizer,
    model: PhilosopherV2Model,
    device: torch.device,
    *,
    bucket: int = 128,
) -> dict[str, torch.Tensor | None]:
    """Pads curated `(prompt, resp)` tensors to bucket multiples (prevents Apple MPSGraph dynamic-shape leak)."""
    batch = collate_prompt_resp_batch(records, tokenizer, model, device)
    if not str(device).startswith("mps") or bucket <= 1:
        return batch
    pad_id = get_pad_id(tokenizer, model)
    p_ids = batch["prompt_ids"]
    r_ids = batch["resp_ids"]
    assert p_ids is not None and r_ids is not None
    B, _ = p_ids.shape
    Lr = r_ids.shape[1]
    cap = int(model.config.max_seq_len)
    # compute_logprobs packs to `max_p_real + Lr`, so bucket `r_ids` so `max_p_real + r_bkt` is a multiple of `bucket`!
    assert batch["prompt_mask"] is not None
    max_p_real = int(batch["prompt_mask"].sum(dim=1).max().clamp(min=1).item())
    cur_tot = max_p_real + Lr
    tot_bkt = min(cap, max(bucket, ((cur_tot + bucket - 1) // bucket) * bucket))
    r_bkt = max(Lr, tot_bkt - max_p_real)
    if r_bkt > Lr:
        pad_r = torch.full((B, r_bkt - Lr), pad_id, dtype=r_ids.dtype, device=device)
        batch["resp_ids"] = torch.cat([r_ids, pad_r], dim=1)
        batch["resp_mask"] = torch.cat(
            [batch["resp_mask"], torch.zeros((B, r_bkt - Lr), dtype=torch.bool, device=device)], dim=1
        )
        if batch["resp_mod_ids"] is not None:
            batch["resp_mod_ids"] = torch.cat(
                [batch["resp_mod_ids"], torch.zeros((B, r_bkt - Lr), dtype=r_ids.dtype, device=device)], dim=1
            )
    return batch


@torch.no_grad()
def _greedy_decode_bucketed_ar(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: torch.device,
    *,
    max_think_tokens: int,
    max_ans_tokens: int,
    bucket: int = 64,
) -> list[tuple[str, str]]:
    """Bit-exact causal AR greedy decode using bucketed `step_T` (prevents 28GB Apple MPSGraph leak!)."""
    model.eval()
    cfg = model.config
    B = len(prompts)
    p_seqs = [encode_text_compat(tokenizer, p, add_bos=True, add_eos=False) for p in prompts]
    p_lens = [len(s[0]) for s in p_seqs]
    max_new = max_think_tokens + max_ans_tokens + 6
    max_total = min(cfg.max_seq_len, max(p_lens) + max_new)
    buf_cap = min(cfg.max_seq_len, max(bucket, ((max_total + bucket - 1) // bucket) * bucket))

    buf = torch.full((B, buf_cap), cfg.pad_token_id, dtype=torch.long, device=device)
    buf_mask = torch.zeros((B, buf_cap), dtype=torch.bool, device=device)
    has_mod = p_seqs[0][1] is not None and cfg.is_dual_stream
    buf_mod = torch.zeros((B, buf_cap), dtype=torch.long, device=device) if has_mod else None
    cur_lens: list[int] = []
    for i, (pb, pm) in enumerate(p_seqs):
        n = min(len(pb), buf_cap)
        buf[i, :n] = torch.tensor(pb[:n], dtype=torch.long, device=device)
        buf_mask[i, :n] = True
        if buf_mod is not None and pm is not None:
            buf_mod[i, :n] = torch.tensor(pm[:n], dtype=torch.long, device=device)
        cur_lens.append(n)

    done = [False] * B
    gen_toks: list[list[int]] = [[] for _ in range(B)]
    gen_mods: list[list[int]] | None = ([[] for _ in range(B)] if has_mod else None)
    ar_rows = torch.arange(B, device=device)

    for _ in range(max_new):
        if all(done):
            break
        cur_max = max(cur_lens)
        if cur_max >= buf_cap:
            break
        step_T = min(buf_cap, max(bucket, ((cur_max + bucket - 1) // bucket) * bucket))
        out = model(
            buf[:, :step_T],
            mod_ids=buf_mod[:, :step_T] if buf_mod is not None else None,
            attention_mask=buf_mask[:, :step_T],
            return_hidden=False,
        )
        pos_idx = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=device)
        nxt_tok = out.logits[ar_rows, pos_idx].argmax(dim=-1).tolist()
        nxt_mod = (
            out.mod_logits[ar_rows, pos_idx].argmax(dim=-1).tolist()
            if (has_mod and out.mod_logits is not None)
            else None
        )
        for i in range(B):
            if done[i]:
                continue
            tv = int(nxt_tok[i])
            gen_toks[i].append(tv)
            if gen_mods is not None and nxt_mod is not None:
                gen_mods[i].append(int(nxt_mod[i]))
            if tv == cfg.eos_token_id:
                done[i] = True
            elif cur_lens[i] < buf_cap:
                buf[i, cur_lens[i]] = tv
                buf_mask[i, cur_lens[i]] = True
                if buf_mod is not None and nxt_mod is not None:
                    buf_mod[i, cur_lens[i]] = int(nxt_mod[i])
                cur_lens[i] += 1

    pairs: list[tuple[str, str]] = []
    for i in range(B):
        mods_i = gen_mods[i] if gen_mods is not None else None
        th, an = tokenizer.decode_think_and_ans(gen_toks[i], mods_i, zone_split=None)
        pairs.append((th, an))
    return pairs


@torch.no_grad()
def evaluate_v2_split_bucketed(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 32,
    max_think_tokens: int = 288,
    max_ans_tokens: int = 84,
) -> dict[str, float]:
    """Long-sequence strict evaluator using bucketed AR decode (exact parity, zero MPSGraph leak)."""
    if model.config.arch_type != "ar" or not str(device).startswith("mps"):
        return evaluate_split_strict(
            model, tokenizer, items, device,
            batch_size=batch_size, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens,
        )
    ans_ok = proc_ok = full_ok = 0
    proc_scores: list[float] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        pairs = _greedy_decode_bucketed_ar(
            model, tokenizer, [it["prompt"] for it in chunk], device,
            max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, bucket=64,
        )
        for it, (th, an) in zip(chunk, pairs):
            res = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict", trace_tier="auto")
            ans_ok += int(res.ans_ok)
            proc_ok += int(res.proc_ok)
            full_ok += int(res.accepted)
            proc_scores.append(res.process_score)
        torch.mps.empty_cache()
    n = max(1, len(items))
    return {
        "ans_exact_pct": round(100.0 * ans_ok / n, 2),
        "proc_valid_pct": round(100.0 * proc_ok / n, 2),
        "strict_exact_pct": round(100.0 * full_ok / n, 2),
        "mean_process_score": round(sum(proc_scores) / n, 4),
        "n": len(items),
    }


@torch.no_grad()
def evaluate_v2_ai_think_items(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 32,
    max_think_tokens: int = 256,
    max_ans_tokens: int = 24,
) -> dict[str, Any]:
    """Tokenizer-agnostic `<think>` concept recall/F1 on `ai_think` items for v2.0."""
    model.eval()
    pad_id = get_pad_id(tokenizer, model)
    word_recalls: list[float] = []
    word_f1s: list[float] = []
    per_item_scores: list[tuple[str, float, float]] = []

    use_bucketed = (model.config.arch_type == "ar" and str(device).startswith("mps"))
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        if use_bucketed:
            pairs = _greedy_decode_bucketed_ar(
                model, tokenizer, [it["prompt"] for it in chunk], device,
                max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, bucket=64,
            )
            for it, (th_pred, _) in zip(chunk, pairs):
                ov = tokenizer_agnostic_concept_overlap(th_pred, str(it.get("think", "")))
                word_recalls.append(ov["recall_pct"])
                word_f1s.append(ov["f1_pct"])
                per_item_scores.append((normalize_prompt(it["prompt"]), ov["recall_pct"], ov["f1_pct"]))
            torch.mps.empty_cache()
        else:
            p_seqs = [encode_text_compat(tokenizer, it["prompt"], add_bos=True, add_eos=False) for it in chunk]
            max_p = max(len(s[0]) for s in p_seqs)
            p_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            p_mod = (
                torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
                if p_seqs[0][1] is not None
                else None
            )
            for i, (pb, pm) in enumerate(p_seqs):
                p_ids[i, : len(pb)] = torch.tensor(pb, dtype=torch.long, device=device)
                if p_mod is not None and pm is not None:
                    p_mod[i, : len(pm)] = torch.tensor(pm, dtype=torch.long, device=device)

            gen = model.generate(
                p_ids,
                prompt_mod_ids=p_mod,
                tokenizer=tokenizer,
                num_samples=1,
                temperature=0.0,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                return_logprobs=False,
                return_confidence=False,
            )
            for i, it in enumerate(chunk):
                th_pred, _ = extract_think_ans_from_gen(gen, tokenizer, i, 0)
                ov = tokenizer_agnostic_concept_overlap(th_pred, str(it.get("think", "")))
                word_recalls.append(ov["recall_pct"])
                word_f1s.append(ov["f1_pct"])
                per_item_scores.append((normalize_prompt(it["prompt"]), ov["recall_pct"], ov["f1_pct"]))
            del gen, p_ids, p_mod

    n = max(1, len(items))
    return {
        "word_concept_recall_pct": round(sum(word_recalls) / n, 2),
        "word_concept_f1_pct": round(sum(word_f1s) / n, 2),
        "n": len(items),
        "_per_item": per_item_scores,
    }


def evaluate_v2_full(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: torch.device,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    ai_think_unique38: list[dict[str, Any]],
    ood_induce: dict[str, list[dict[str, Any]]],
    long_horizon: dict[str, list[dict[str, Any]]],
    curated: CuratedDatasetBundle,
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    cur_ai_think_tokens: int = 256,
    cur_ver_think_tokens: int = 288,
    cur_ver_ans_tokens: int = 84,
) -> dict[str, Any]:
    eval_bs = batch_size if batch_size <= 16 else 48
    ai_bs = batch_size if batch_size <= 16 else 40
    ver_bs = batch_size if batch_size <= 16 else 40
    fx_levels = evaluate_exam_levels(
        model, tokenizer, fixed_exam, device,
        batch_size=eval_bs, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens,
    )
    ai_80_raw = evaluate_v2_ai_think_items(
        model, tokenizer, fixed_exam["ai_think"], device,
        batch_size=ai_bs, max_think_tokens=cur_ai_think_tokens, max_ans_tokens=max(max_ans_tokens, 24),
    )
    # Deduplicate ai_38 directly from ai_80 (exact subset -> bit-identical, zero redundant decode!)
    seen_p: set[str] = set()
    u_rec: list[float] = []
    u_f1: list[float] = []
    for p_norm, rc, f1v in ai_80_raw["_per_item"]:
        if p_norm not in seen_p:
            seen_p.add(p_norm)
            u_rec.append(rc)
            u_f1.append(f1v)
    ai_80 = {k: v for k, v in ai_80_raw.items() if k != "_per_item"}
    ai_38 = {
        "word_concept_recall_pct": round(sum(u_rec) / max(1, len(u_rec)), 2),
        "word_concept_f1_pct": round(sum(u_f1) / max(1, len(u_f1)), 2),
        "n": len(u_rec),
    }
    ood = {
        k: evaluate_split_strict(
            model, tokenizer, v, device,
            batch_size=eval_bs, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens,
        )
        for k, v in ood_induce.items()
    }
    lh = {
        k: evaluate_split_strict(
            model, tokenizer, v, device,
            batch_size=min(24, batch_size), max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens,
        )
        for k, v in long_horizon.items()
    }
    cur_ver = evaluate_v2_split_bucketed(
        model, tokenizer, curated.verifiable_test, device,
        batch_size=ver_bs, max_think_tokens=cur_ver_think_tokens, max_ans_tokens=cur_ver_ans_tokens,
    )
    cur_ai_raw = evaluate_v2_ai_think_items(
        model, tokenizer, curated.ai_think_test, device,
        batch_size=ai_bs, max_think_tokens=cur_ai_think_tokens, max_ans_tokens=max(max_ans_tokens, 24),
    )
    cur_ai = {k: v for k, v in cur_ai_raw.items() if k != "_per_item"}
    return {
        "fixed_exam_v1": {
            **fx_levels,
            "ai_think_80_clean": ai_80,
            "ai_think_38_unique_clean": ai_38,
        },
        "ood_induce_v2": ood,
        "long_horizon_v2": lh,
        "curated_heldout": {
            "verifiable_test": cur_ver,
            "ai_think_test": cur_ai,
        },
        "headline": {
            "L1_ans_exact": fx_levels["L1_ans_exact"],
            "L2_ans_exact": fx_levels["L2_ans_exact"],
            "L3_ans_exact": fx_levels["L3_ans_exact"],
            "L1_strict_exact": fx_levels["L1_strict_exact"],
            "L2_strict_exact": fx_levels["L2_strict_exact"],
            "L3_strict_exact": fx_levels["L3_strict_exact"],
            "ai_think_38_word_f1": ai_38["word_concept_f1_pct"],
            "ai_think_38_word_recall": ai_38["word_concept_recall_pct"],
            "curated_ai_test_word_f1": cur_ai["word_concept_f1_pct"],
            "curated_ver_test_ans_exact": cur_ver["ans_exact_pct"],
            "ood_2op_strict": ood["ood_2op"]["strict_exact_pct"],
            "ood_3op_strict": ood["ood_3op"]["strict_exact_pct"],
            "py_16op_strict": lh["py_16op"]["strict_exact_pct"],
            "story_16op_strict": lh["story_16op"]["strict_exact_pct"],
        },
    }


def train_v2_curated_birth(
    cfg: PhilosopherV2Config,
    tokenizer: PhilosopherV2Tokenizer,
    boot_pool: list[dict[str, Any]],
    curated: CuratedDatasetBundle,
    seed: int,
    device: torch.device,
    *,
    optimizer_name: str = "muon",
    birth_steps: int = 450,
    batch_size: int = 32,
    lr: float = 2.0e-3,
    curated_frac: float = 0.35,
) -> tuple[PhilosopherV2Model, dict[str, Any]]:
    """Pretrains v2.0 birth model on L1 procedural bootstrap + clean curated train traces."""
    set_all_seeds(seed)
    model = PhilosopherV2Model(cfg).to(device)
    opt = build_optimizer(model, name=optimizer_name, lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=max(1, birth_steps), warmup_frac=0.08)
    rng = random.Random(seed + 801)
    cur_pool = curated.all_train
    cur_bs = min(6, batch_size)
    t0 = time.time()
    losses: list[float] = []

    model.train()
    for step in range(birth_steps):
        use_cur = bool(cur_pool) and (rng.random() < curated_frac)
        if use_cur:
            recs = rng.choices(cur_pool, k=min(cur_bs, len(cur_pool)))
            batch = _collate_bucketed(recs, tokenizer, model, device, bucket=128)
        else:
            recs = rng.choices(boot_pool, k=min(batch_size, len(boot_pool)))
            batch = collate_prompt_resp_batch(recs, tokenizer, model, device)
        opt.zero_grad(set_to_none=True)
        loss, m = compute_sft_loss(model, batch, reg_loss_weight=0.15)
        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(m["loss"])
        del batch, loss
        if use_cur and str(device) == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    model.eval()
    return model, {
        "birth_steps": birth_steps,
        "param_count": model.count_parameters(),
        "mean_loss": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4),
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def train_v2_curated_fixed_control(
    start_model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    boot_pool: list[dict[str, Any]],
    curated: CuratedDatasetBundle,
    *,
    seed: int,
    n_sessions: int,
    steps_per_session: int,
    batch_size: int,
    lr: float,
    optimizer_name: str = "muon",
    curated_step_frac: float = 0.40,
) -> tuple[PhilosopherV2Model, dict[str, Any]]:
    """`v2_0_curated_fixed_control`: exact deterministic curated/procedural step counts per session (no self-play)."""
    model = copy.deepcopy(start_model).to(next(start_model.parameters()).device)
    ref_model = copy.deepcopy(start_model).to(next(start_model.parameters()).device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    dev = next(model.parameters()).device
    opt = build_optimizer(model, name=optimizer_name, lr=lr, weight_decay=0.01)
    rng = random.Random(seed + 901)
    cur_pool = curated.all_train
    cur_bs = min(6, batch_size)
    cur_per_sess = int(round(steps_per_session * curated_step_frac)) if cur_pool else 0
    proc_per_sess = max(0, steps_per_session - cur_per_sess)
    cur_steps = 0
    proc_steps = 0
    losses: list[float] = []
    t0 = time.time()

    model.train()
    for _sess in range(n_sessions):
        schedule = ([True] * cur_per_sess) + ([False] * proc_per_sess)
        rng.shuffle(schedule)
        for use_cur in schedule:
            if use_cur:
                recs = rng.choices(cur_pool, k=min(cur_bs, len(cur_pool)))
                cur_steps += 1
                batch = _collate_bucketed(recs, tokenizer, model, dev, bucket=128)
            else:
                recs = rng.choices(boot_pool, k=min(batch_size, len(boot_pool)))
                proc_steps += 1
                batch = collate_prompt_resp_batch(recs, tokenizer, model, dev)
            opt.zero_grad(set_to_none=True)
            loss, m = compute_sft_loss(model, batch, ref_model=ref_model, kl_beta=0.02, reg_loss_weight=0.15)
            loss.backward()
            clip_grad_norm_unique(model.parameters(), 1.0)
            opt.step()
            losses.append(m["loss"])
            del batch, loss
            if use_cur and str(dev) == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    model.eval()
    return model, {
        "total_grad_steps": cur_steps + proc_steps,
        "curated_grad_steps": cur_steps,
        "procedural_grad_steps": proc_steps,
        "total_rollouts": 0,
        "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def train_v2_curated_rsi(
    start_model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    boot_pool: list[dict[str, Any]],
    curated: CuratedDatasetBundle,
    val_exam: dict[str, list[dict[str, Any]]],
    *,
    seed: int,
    n_sessions: int,
    steps_per_session: int,
    n_challenges: int,
    k_rollouts: int,
    batch_size: int,
    lr: float,
    optimizer_name: str = "muon",
    v2_rsi_alg: str = "A3_grpo_rloo",
    curated_step_frac: float = 0.40,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    banned_prompts: set[str] | None = None,
) -> tuple[PhilosopherV2Model, dict[str, Any]]:
    """`v2_0_curated_rsi`: exact same total & curated step counts with persistent optimizer across sessions."""
    dev = next(start_model.parameters()).device
    model = copy.deepcopy(start_model).to(dev)
    ref_model = copy.deepcopy(start_model).to(dev)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    cur_pool = curated.all_train
    cur_bs = min(6, batch_size)
    cur_steps_per_sess = int(round(steps_per_session * curated_step_frac)) if cur_pool else 0
    rsi_steps_per_sess = max(1, steps_per_session - cur_steps_per_sess)

    # Single persistent optimizer shared cleanly across RSI & curated updates across sessions!
    shared_opt = build_optimizer(model, name=optimizer_name, lr=lr, weight_decay=0.01)

    def _opt_factory(_m: nn.Module, _lr_v: float, _wd: float) -> torch.optim.Optimizer:
        return shared_opt

    rsi_cfg = make_preset_rsi_config(
        v2_rsi_alg,
        seed=seed,
        n_sessions=n_sessions,
        steps_per_session=rsi_steps_per_sess,
        batch_size=batch_size,
        n_challenges=n_challenges,
        k_rollouts=k_rollouts,
        rollout_batch_size=min(40, max(4, n_challenges)),
        lr=lr,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
    )
    runner = RSISessionRunner(
        model, tokenizer, boot_pool, val_exam, rsi_cfg, dev,
        banned_prompts=banned_prompts, optimizer_factory=_opt_factory,
    )
    rng = random.Random(seed + 1001)
    cur_steps_done = 0
    t0 = time.time()

    for sess in range(1, n_sessions + 1):
        runner.run_session(sess)
        if cur_pool and cur_steps_per_sess > 0:
            model.train()
            for _ in range(cur_steps_per_sess):
                recs = rng.choices(cur_pool, k=min(cur_bs, len(cur_pool)))
                batch = _collate_bucketed(recs, tokenizer, model, dev, bucket=128)
                shared_opt.zero_grad(set_to_none=True)
                loss, _ = compute_sft_loss(model, batch, ref_model=ref_model, kl_beta=0.02, reg_loss_weight=0.15)
                loss.backward()
                clip_grad_norm_unique(model.parameters(), 1.0)
                shared_opt.step()
                cur_steps_done += 1
                del batch, loss
                if str(dev) == "mps" and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

    model.eval()
    return model, {
        "total_grad_steps": runner.total_grad_steps + cur_steps_done,
        "curated_grad_steps": cur_steps_done,
        "rsi_grad_steps": runner.total_grad_steps,
        "total_rollouts": runner.total_rollouts,
        "discovered_count": len(runner.discovered_buffer),
        "history": runner.history,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def _apply_safe_loop_override(
    cfg: PhilosopherV2Config, n_unique_blocks: int, loop_repeats: int
) -> PhilosopherV2Config:
    """Safely remaps attention & Wreath layer indices inside ``range(n_unique_blocks)``."""
    d = cfg.to_dict()
    n_u = int(n_unique_blocks)
    reps = int(loop_repeats)
    d["n_unique_blocks"] = n_u
    d["loop_repeats"] = reps
    d["n_layers"] = n_u * reps
    # Always keep the top unique block as full/sliding attention!
    d["attn_layers"] = (n_u - 1,)
    if d.get("use_wreath", False):
        if n_u >= 3:
            d["wreath_clk_layers"] = (0,)
            d["wreath_swap_layers"] = (1,)
        elif n_u == 2:
            # 2 unique blocks: block 0 = swap-box (or clock), block 1 = attention
            d["wreath_clk_layers"] = ()
            d["wreath_swap_layers"] = (0,)
        else:
            d["wreath_clk_layers"] = ()
            d["wreath_swap_layers"] = ()
            d["use_wreath"] = False
    else:
        d["wreath_clk_layers"] = ()
        d["wreath_swap_layers"] = ()
    return PhilosopherV2Config.from_dict(d)


# =====================================================================
# 3. Main CLI Entrypoint
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4c: v1.0 Upgraded RSI vs v2.0 Curated RSI.")
    parser.add_argument(
        "--curated-dir",
        type=str,
        default="",
        help="External local directory with ai_reasoning_think.jsonl & verifiable_frontier.jsonl (or set PHILOSOPHER_CURATED_DIR).",
    )
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--v2-arch-preset", type=str, default="ar_1_5m_deltanet")
    parser.add_argument("--v2-n-unique-blocks", type=int, default=0, help="Optional override (e.g. 2 for looped_2x4).")
    parser.add_argument("--v2-loop-repeats", type=int, default=0, help="Optional override (e.g. 4 for looped_2x4).")
    parser.add_argument("--v2-tokenizer-mode", type=str, default="superbpe_op_atomic")
    parser.add_argument("--v2-tokenizer-path", type=str, default="", help="Matching tokenizer JSON when loading --v2-backbone-checkpoint.")
    parser.add_argument("--v2-birth-optimizer", type=str, default="muon", choices=["muon", "adamw"])
    parser.add_argument("--v2-birth-lr", type=float, default=3.0e-3)
    parser.add_argument("--v2-optimizer", type=str, default="adamw", choices=["muon", "adamw"])
    parser.add_argument("--v2-rsi-alg", type=str, default="A2_goldilocks_sft")
    parser.add_argument("--v2-backbone-checkpoint", type=str, default="", help="Optional path/template ({seed}) to Phase 1 v2.0 checkpoint.")
    parser.add_argument("--n-sessions", type=int, default=6)
    parser.add_argument("--steps-per-session", type=int, default=100)
    parser.add_argument("--n-challenges", type=int, default=120)
    parser.add_argument("--k-rollouts", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--v1-lr", type=float, default=3.0e-4)
    parser.add_argument("--v2-lr", type=float, default=3.0e-4)
    parser.add_argument("--v2-birth-steps", type=int, default=550)
    parser.add_argument("--curated-step-frac", type=float, default=0.40)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="results/exp4c_v1_vs_v2_curated_rsi.json")
    args = parser.parse_args()

    # Safety check: snapshot checkpoints/brain.pt SHA-256 before starting!
    brain_v1_sha_before = _sha256_file(BRAIN_V1_REL_PATH)

    device = resolve_device(args.device)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = seeds[:1]
        args.n_sessions = 1
        args.steps_per_session = 4
        args.n_challenges = 6
        args.k_rollouts = 4
        args.batch_size = 8
        args.v2_birth_steps = 6

    out_path = Path(args.out)
    ckpt_dir = Path("checkpoints_v2/exp4c")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ckpt_dir / f"v2_tokenizer_{args.v2_tokenizer_mode}.json"

    # Load external curated corpora via CLI arg or PHILOSOPHER_CURATED_DIR (never hardcoded!)
    curated_bundle = load_curated_splits(
        args.curated_dir or None,
        repo_root=".",
        n_test_ai=4 if args.smoke else 120,
        n_test_verifiable=4 if args.smoke else 120,
        required=(not args.smoke),
    )
    if curated_bundle is None:
        # Only permitted in --smoke when external curated dir was not provided
        curated_bundle = make_synthetic_curated_smoke_bundle(seed=42)
    else:
        cur_audit = audit_curated_zero_leakage(curated_bundle, repo_root=".")
        assert cur_audit["clean"], f"Curated leakage audit failed: {cur_audit}"
        curated_bundle.stats["leakage_audit"] = cur_audit

    if args.smoke:
        curated_bundle = CuratedDatasetBundle(
            ai_think_train=curated_bundle.ai_think_train[:24],
            ai_think_test=curated_bundle.ai_think_test[:3],
            verifiable_train=curated_bundle.verifiable_train[:16],
            verifiable_test=curated_bundle.verifiable_test[:3],
            stats=curated_bundle.stats,
        )

    fixed_exam = load_fixed_exam_v1(".")
    ai_think_unique38 = deduplicate_ai_think_exam(fixed_exam["ai_think"])
    val_exam = build_val_exam_v2(n_per_level=6 if args.smoke else 90, repo_root=".")
    ood_induce = build_ood_induce_v2(
        n_2op=3 if args.smoke else 90, n_3op=3 if args.smoke else 90, n_4op=3 if args.smoke else 60
    )
    long_horizon = build_long_horizon_v2(
        n_per_horizon=2 if args.smoke else 60, horizons=(16, 32)
    )
    if args.smoke:
        fixed_exam = {
            "1": fixed_exam["1"][:3],
            "2": fixed_exam["2"][:3],
            "3": fixed_exam["3"][:3],
            "ai_think": fixed_exam["ai_think"][:4],
        }
        ai_think_unique38 = ai_think_unique38[:3]

    banned = collect_banned_exam_prompts(".")
    max_th_tok = 8 if args.smoke else 28
    max_an_tok = 6 if args.smoke else 12
    cur_ai_th_tok = 10 if args.smoke else 256
    cur_ver_th_tok = 10 if args.smoke else 288
    cur_ver_an_tok = 8 if args.smoke else 84
    total_steps = args.n_sessions * args.steps_per_session

    payload: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    payload.setdefault("experiment", "exp4c_v1_vs_v2_curated_rsi")
    payload["config"] = {
        "seeds": seeds,
        "v2_arch_preset": args.v2_arch_preset,
        "v2_n_unique_blocks": args.v2_n_unique_blocks,
        "v2_loop_repeats": args.v2_loop_repeats,
        "v2_tokenizer_mode": args.v2_tokenizer_mode,
        "v2_optimizer": args.v2_optimizer,
        "v2_rsi_alg": args.v2_rsi_alg,
        "n_sessions": args.n_sessions,
        "steps_per_session": args.steps_per_session,
        "total_matched_grad_steps": total_steps,
        "n_challenges": args.n_challenges,
        "k_rollouts": args.k_rollouts,
        "batch_size": args.batch_size,
        "curated_step_frac": args.curated_step_frac,
        "smoke": args.smoke,
        "device": str(device),
    }
    payload["curated_stats"] = curated_bundle.stats
    payload.setdefault("per_seed", {})

    # Arm 1: Untouched `v1_0_baseline` (evaluate BOTH S10 pre-rollback snap_clk=False & saved snap_clk=True!)
    if "v1_0_baseline" not in payload or not args.resume:
        v1_s10 = V1BrainExternalAdapter(device, snap_clk=False, snap_swap=False, clk_dz=0.05, box_dz=0.05)
        v1_saved = V1BrainExternalAdapter(device, snap_clk=True, snap_swap=False, clk_dz=0.05, box_dz=0.05)
        payload["v1_0_baseline"] = {
            "brain_pt_sha256": brain_v1_sha_before,
            "param_count": sum(p.numel() for p in v1_s10.brain.parameters()),
            "pre_rollback_snap_clk_false": evaluate_v1_full(
                v1_s10,
                fixed_exam=fixed_exam,
                ai_think_unique38=ai_think_unique38,
                ood_induce=ood_induce,
                long_horizon=long_horizon,
                curated=curated_bundle,
                batch_size=args.batch_size,
            ),
            "saved_flags_snap_clk_true": evaluate_v1_full(
                v1_saved,
                fixed_exam=fixed_exam,
                ai_think_unique38=ai_think_unique38,
                ood_induce=ood_induce,
                long_horizon=long_horizon,
                curated=curated_bundle,
                batch_size=args.batch_size,
            ),
        }
        save_json_clean(out_path, payload)

    # Start all upgraded v1.0 arms cleanly from pre-rollback S9 flags (Bug #6 fixed!)
    v1_start_adapter = V1BrainExternalAdapter(device, snap_clk=False, snap_swap=False, clk_dz=0.05, box_dz=0.05)

    for seed in seeds:
        s_key = str(seed)
        seed_rec = payload["per_seed"].setdefault(s_key, {})
        boot_pool = generate_l1_bootstrap_pool(seed, 80 if args.smoke else 2400, "tier1", banned)
        leak_b = audit_zero_leakage(
            boot_pool,
            {"L1": fixed_exam["1"], "L2": fixed_exam["2"], "L3": fixed_exam["3"], "ood_2op": ood_induce["ood_2op"]},
        )
        assert leak_b.clean, f"Bootstrap pool leak: {leak_b}"

        # ---- Arm 2: v1_0_fixed_data_control ----
        v1_fix_ckpt = ckpt_dir / f"v1_0_fixed_data_control_seed{seed}.pt"
        if not (args.resume and "v1_0_fixed_data_control" in seed_rec and v1_fix_ckpt.exists()):
            set_all_seeds(seed * 11 + 1)
            v1_fix, info_fix = train_v1_fixed_data_control(
                v1_start_adapter, boot_pool, curated_bundle,
                seed=seed, n_sessions=args.n_sessions, steps_per_session=args.steps_per_session,
                batch_size=args.batch_size, lr=args.v1_lr, curated_step_frac=args.curated_step_frac,
            )
            ev_fix = evaluate_v1_full(
                v1_fix, fixed_exam=fixed_exam, ai_think_unique38=ai_think_unique38,
                ood_induce=ood_induce, long_horizon=long_horizon, curated=curated_bundle, batch_size=args.batch_size,
            )
            v1_fix.save_to_v2_dir(v1_fix_ckpt, {"arm": "v1_0_fixed_data_control", "seed": seed, "headline": ev_fix["headline"]})
            seed_rec["v1_0_fixed_data_control"] = {
                "checkpoint_rel": f"checkpoints_v2/exp4c/v1_0_fixed_data_control_seed{seed}.pt",
                "train_info": info_fix,
                "eval": ev_fix,
            }
            h = ev_fix["headline"]
            print(
                f"[exp4c seed={seed}] v1_0_fixed_data_control ({info_fix['elapsed_seconds']}s) "
                f"L1={h['L1_strict_exact']:.1f}% L2={h['L2_strict_exact']:.1f}% L3={h['L3_strict_exact']:.1f}% "
                f"ai38F1={h['ai_think_38_word_f1']:.1f}% curAiF1={h['curated_ai_test_word_f1']:.1f}% curVer={h['curated_ver_test_ans_exact']:.1f}%",
                flush=True,
            )
            save_json_clean(out_path, payload)
            del v1_fix
            gc.collect()
            if str(device) == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # ---- Arm 3: v1_0_better_rsi_curated ----
        v1_rsi_ckpt = ckpt_dir / f"v1_0_better_rsi_curated_seed{seed}.pt"
        if not (args.resume and "v1_0_better_rsi_curated" in seed_rec and v1_rsi_ckpt.exists()):
            set_all_seeds(seed * 11 + 2)
            v1_rsi, info_rsi = train_v1_better_rsi_curated(
                v1_start_adapter, boot_pool, curated_bundle, val_exam,
                seed=seed, n_sessions=args.n_sessions, steps_per_session=args.steps_per_session,
                n_challenges=args.n_challenges, k_rollouts=args.k_rollouts, batch_size=args.batch_size,
                lr=args.v1_lr, curated_step_frac=args.curated_step_frac, banned_prompts=banned,
            )
            ev_rsi = evaluate_v1_full(
                v1_rsi, fixed_exam=fixed_exam, ai_think_unique38=ai_think_unique38,
                ood_induce=ood_induce, long_horizon=long_horizon, curated=curated_bundle, batch_size=args.batch_size,
            )
            v1_rsi.save_to_v2_dir(v1_rsi_ckpt, {"arm": "v1_0_better_rsi_curated", "seed": seed, "headline": ev_rsi["headline"]})
            seed_rec["v1_0_better_rsi_curated"] = {
                "checkpoint_rel": f"checkpoints_v2/exp4c/v1_0_better_rsi_curated_seed{seed}.pt",
                "train_info": info_rsi,
                "eval": ev_rsi,
            }
            h = ev_rsi["headline"]
            print(
                f"[exp4c seed={seed}] v1_0_better_rsi_curated ({info_rsi['elapsed_seconds']}s, disc={info_rsi['discovered_count']}, rb={info_rsi['atomic_rollbacks']}) "
                f"L1={h['L1_strict_exact']:.1f}% L2={h['L2_strict_exact']:.1f}% L3={h['L3_strict_exact']:.1f}% "
                f"ai38F1={h['ai_think_38_word_f1']:.1f}% curAiF1={h['curated_ai_test_word_f1']:.1f}% curVer={h['curated_ver_test_ans_exact']:.1f}%",
                flush=True,
            )
            save_json_clean(out_path, payload)
            del v1_rsi
            gc.collect()
            if str(device) == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # ---- Prepare v2.0 Tokenizer & Birth Model (matching checkpoint vocab strictly!) ----
        tok_corpus_pool = boot_pool + curated_bundle.all_train
        v2_birth_ckpt = ckpt_dir / f"v2_0_birth_seed{seed}.pt"
        ext_v2 = args.v2_backbone_checkpoint.format(seed=seed) if args.v2_backbone_checkpoint else ""

        if ext_v2 and Path(ext_v2).exists():
            v2_tok = resolve_tokenizer_for_checkpoint(
                Path(ext_v2), args.v2_tokenizer_path, args.v2_tokenizer_mode, tok_path, tok_corpus_pool
            )
            v2_birth, v2_cfg, _ = load_model_from_checkpoint(ext_v2, map_location=device)
            assert (
                v2_tok.vocab_size == v2_cfg.vocab_size and v2_tok.mod_vocab_size == v2_cfg.mod_vocab_size
            ), f"Tokenizer vocab ({v2_tok.vocab_size}, {v2_tok.mod_vocab_size}) != loaded ckpt ({v2_cfg.vocab_size}, {v2_cfg.mod_vocab_size})"
        elif args.resume and v2_birth_ckpt.exists():
            v2_tok = resolve_tokenizer_for_checkpoint(
                v2_birth_ckpt, args.v2_tokenizer_path, args.v2_tokenizer_mode, tok_path, tok_corpus_pool
            )
            v2_birth, v2_cfg, _ = load_model_from_checkpoint(v2_birth_ckpt, map_location=device)
            assert v2_tok.vocab_size == v2_cfg.vocab_size
        else:
            if args.v2_tokenizer_path and Path(args.v2_tokenizer_path).exists():
                v2_tok = PhilosopherV2Tokenizer.load(args.v2_tokenizer_path)
            else:
                v2_tok = build_or_load_tokenizer(args.v2_tokenizer_mode, tok_path, tok_corpus_pool)
            v2_cfg = build_preset_config(args.v2_arch_preset, v2_tok, smoke=args.smoke)
            if args.v2_n_unique_blocks > 0 and args.v2_loop_repeats > 0:
                v2_cfg = _apply_safe_loop_override(v2_cfg, args.v2_n_unique_blocks, args.v2_loop_repeats)
            v2_birth, v2_binfo = train_v2_curated_birth(
                v2_cfg, v2_tok, boot_pool, curated_bundle, seed, device,
                optimizer_name=args.v2_birth_optimizer, birth_steps=args.v2_birth_steps,
                batch_size=args.batch_size, lr=args.v2_birth_lr,
            )
            v2_tok_rel = args.v2_tokenizer_path if args.v2_tokenizer_path else str(tok_path)
            save_checkpoint(
                v2_birth_ckpt, v2_birth, v2_cfg,
                metadata={"seed": seed, "tokenizer_path": v2_tok_rel, **v2_binfo},
            )
        v2_tok_rel = args.v2_tokenizer_path if args.v2_tokenizer_path else str(tok_path)

        # ---- Arm 4: v2_0_curated_fixed_control ----
        v2_fix_ckpt = ckpt_dir / f"v2_0_curated_fixed_control_seed{seed}.pt"
        if not (args.resume and "v2_0_curated_fixed_control" in seed_rec and v2_fix_ckpt.exists()):
            set_all_seeds(seed * 11 + 3)
            v2_fix, info_v2f = train_v2_curated_fixed_control(
                v2_birth, v2_tok, boot_pool, curated_bundle,
                seed=seed, n_sessions=args.n_sessions, steps_per_session=args.steps_per_session,
                batch_size=args.batch_size, lr=args.v2_lr, optimizer_name=args.v2_optimizer,
                curated_step_frac=args.curated_step_frac,
            )
            ev_v2f = evaluate_v2_full(
                v2_fix, v2_tok, device, fixed_exam=fixed_exam, ai_think_unique38=ai_think_unique38,
                ood_induce=ood_induce, long_horizon=long_horizon, curated=curated_bundle,
                batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok,
                cur_ai_think_tokens=cur_ai_th_tok, cur_ver_think_tokens=cur_ver_th_tok, cur_ver_ans_tokens=cur_ver_an_tok,
            )
            save_checkpoint(
                v2_fix_ckpt, v2_fix, v2_cfg,
                metadata={"arm": "v2_0_curated_fixed_control", "seed": seed, "tokenizer_path": v2_tok_rel, "headline": ev_v2f["headline"]},
            )
            seed_rec["v2_0_curated_fixed_control"] = {
                "checkpoint_rel": f"checkpoints_v2/exp4c/v2_0_curated_fixed_control_seed{seed}.pt",
                "param_count": v2_fix.count_parameters(),
                "train_info": info_v2f,
                "eval": ev_v2f,
            }
            h = ev_v2f["headline"]
            print(
                f"[exp4c seed={seed}] v2_0_curated_fixed      ({info_v2f['elapsed_seconds']}s) "
                f"L1={h['L1_strict_exact']:.1f}% L2={h['L2_strict_exact']:.1f}% L3={h['L3_strict_exact']:.1f}% "
                f"ai38F1={h['ai_think_38_word_f1']:.1f}% curAiF1={h['curated_ai_test_word_f1']:.1f}% curVer={h['curated_ver_test_ans_exact']:.1f}%",
                flush=True,
            )
            save_json_clean(out_path, payload)
            del v2_fix
            gc.collect()
            if str(device) == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # ---- Arm 5: v2_0_curated_rsi ----
        v2_rsi_ckpt = ckpt_dir / f"v2_0_curated_rsi_seed{seed}.pt"
        if not (args.resume and "v2_0_curated_rsi" in seed_rec and v2_rsi_ckpt.exists()):
            set_all_seeds(seed * 11 + 4)
            v2_rsi, info_v2r = train_v2_curated_rsi(
                v2_birth, v2_tok, boot_pool, curated_bundle, val_exam,
                seed=seed, n_sessions=args.n_sessions, steps_per_session=args.steps_per_session,
                n_challenges=args.n_challenges, k_rollouts=args.k_rollouts, batch_size=args.batch_size,
                lr=args.v2_lr, optimizer_name=args.v2_optimizer, v2_rsi_alg=args.v2_rsi_alg,
                curated_step_frac=args.curated_step_frac,
                max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, banned_prompts=banned,
            )
            ev_v2r = evaluate_v2_full(
                v2_rsi, v2_tok, device, fixed_exam=fixed_exam, ai_think_unique38=ai_think_unique38,
                ood_induce=ood_induce, long_horizon=long_horizon, curated=curated_bundle,
                batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok,
                cur_ai_think_tokens=cur_ai_th_tok, cur_ver_think_tokens=cur_ver_th_tok, cur_ver_ans_tokens=cur_ver_an_tok,
            )
            save_checkpoint(
                v2_rsi_ckpt, v2_rsi, v2_cfg,
                metadata={"arm": "v2_0_curated_rsi", "seed": seed, "tokenizer_path": v2_tok_rel, "headline": ev_v2r["headline"]},
            )
            seed_rec["v2_0_curated_rsi"] = {
                "checkpoint_rel": f"checkpoints_v2/exp4c/v2_0_curated_rsi_seed{seed}.pt",
                "param_count": v2_rsi.count_parameters(),
                "train_info": info_v2r,
                "eval": ev_v2r,
            }
            h = ev_v2r["headline"]
            print(
                f"[exp4c seed={seed}] v2_0_curated_rsi        ({info_v2r['elapsed_seconds']}s, disc={info_v2r['discovered_count']}) "
                f"L1={h['L1_strict_exact']:.1f}% L2={h['L2_strict_exact']:.1f}% L3={h['L3_strict_exact']:.1f}% "
                f"ai38F1={h['ai_think_38_word_f1']:.1f}% curAiF1={h['curated_ai_test_word_f1']:.1f}% curVer={h['curated_ver_test_ans_exact']:.1f}%",
                flush=True,
            )
            save_json_clean(out_path, payload)
            del v2_rsi
            gc.collect()
            if str(device) == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    # Cross-seed aggregation & paired comparisons
    trained_arms = (
        "v1_0_fixed_data_control",
        "v1_0_better_rsi_curated",
        "v2_0_curated_fixed_control",
        "v2_0_curated_rsi",
    )
    payload["aggregated"] = {
        arm: aggregate_seed_metrics([payload["per_seed"][str(s)][arm]["eval"]["headline"] for s in seeds])
        for arm in trained_arms
    }

    key_metrics = (
        "L1_strict_exact",
        "L2_strict_exact",
        "L3_strict_exact",
        "ai_think_38_word_f1",
        "curated_ai_test_word_f1",
        "curated_ver_test_ans_exact",
        "ood_2op_strict",
        "py_16op_strict",
    )
    comparisons = {
        "v1_better_rsi_vs_v1_fixed": ("v1_0_better_rsi_curated", "v1_0_fixed_data_control"),
        "v2_rsi_vs_v2_fixed": ("v2_0_curated_rsi", "v2_0_curated_fixed_control"),
        "v2_rsi_vs_v1_better_rsi": ("v2_0_curated_rsi", "v1_0_better_rsi_curated"),
        "v2_fixed_vs_v1_fixed": ("v2_0_curated_fixed_control", "v1_0_fixed_data_control"),
    }
    paired_out: dict[str, Any] = {}
    for cmp_name, (a_arm, b_arm) in comparisons.items():
        paired_out[cmp_name] = {
            mk: paired_rsi_vs_control_stats(
                [payload["per_seed"][str(s)][a_arm]["eval"]["headline"][mk] for s in seeds],
                [payload["per_seed"][str(s)][b_arm]["eval"]["headline"][mk] for s in seeds],
            )
            for mk in key_metrics
        }
    payload["paired_comparisons"] = paired_out

    # Final immutability assertion on checkpoints/brain.pt!
    brain_v1_sha_after = _sha256_file(BRAIN_V1_REL_PATH)
    assert brain_v1_sha_after == brain_v1_sha_before, "CRITICAL: checkpoints/brain.pt SHA-256 changed!"
    payload["integrity_checks"] = {
        "brain_pt_sha256_unchanged": True,
        "brain_pt_sha256": brain_v1_sha_after,
    }

    save_json_clean(out_path, payload)
    print(f"[exp4c_v1_vs_v2_curated_rsi] Completed cleanly -> {args.out}")


if __name__ == "__main__":
    main()
