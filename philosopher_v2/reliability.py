"""Small-Model Reliability, Calibrated Abstention & Test-Time Compute Scaling.

Implements Phase 2 reliability evaluation (Pillar A.3):
  1. **Three Confidence / Abstention Estimators** evaluated across ID, OOD, and
     adversarial contradictory/paraphrase suites:
       - ``U1_token_prob`` : Answer-span min/mean token probability & negative entropy.
       - ``U2_conf_head``  : Trained calibrated confidence head (backbone detached by
                             default so task accuracy is never perturbed) + post-hoc
                             temperature scaling fit strictly on ``val_exam_v2``.
       - ``U3_k_consistency``: K-sample majority agreement combined with strictly
                             test-time-legal prompt-only self-consistency.
  2. **Pure-Python Calibration Metrics**: AUROC (exact tie-aware Mann-Whitney),
     10-bin ECE, Brier score, Risk-Coverage curve (selective accuracy @ 90/80/60%
     coverage + AURC), and Contradictory-Premise Abstention Precision/Recall/F1.
  3. **Test-Time Compute (TTC) Scaling Curves (``K = 1, 2, 4, 8, 16, 32``)**:
     Reports accuracy AND wall-clock MPS/CPU latency (``ms/prompt``) for:
       - ``pass_at_k``          (oracle exploration ceiling)
       - ``maj_at_k``           (unweighted majority vote)
       - ``conf_maj_at_k``      (calibrated confidence-weighted vote)
       - ``self_verify_at_k``   (STRICTLY test-time legal: prompt-only demo check for
                                 ``induce:`` + ``<think>``/``<ans>`` consistency, ZERO simulator)
       - ``sandbox_rerank_at_k``(explicitly labeled external-interpreter upper bound)
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from philosopher_v2.process_verifier import (
    VerificationResult,
    verify_prompt_only_self_consistency,
    verify_trace,
)
from philosopher_v2.rsi_algorithms import (
    collate_prompt_resp_batch,
    encode_text_compat,
    extract_think_ans_from_gen,
    format_response_text,
    get_pad_id,
)


# ---------------------------------------------------------------------------
# Pure-Python Calibration & Risk-Coverage Metrics (Zero Sklearn Dependency)
# ---------------------------------------------------------------------------

def compute_auroc(scores: Sequence[float], labels: Sequence[int | bool]) -> float:
    """Exact tie-aware AUROC via average ranks (Mann-Whitney U)."""
    if len(scores) != len(labels) or not scores:
        return 0.5
    ys = [1 if bool(y) else 0 for y in labels]
    n_pos = sum(ys)
    n_neg = len(ys) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    paired = sorted(zip([float(s) for s in scores], ys), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-based average rank for ties
        pos_in_tie = sum(paired[k][1] for k in range(i, j))
        rank_sum_pos += avg_rank * pos_in_tie
        i = j
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return round(float(u_stat / (n_pos * n_neg)), 6)


def compute_ece_and_brier(
    probs: Sequence[float], labels: Sequence[int | bool], *, n_bins: int = 10
) -> dict[str, float]:
    """Computes Brier score, equal-width ECE, and equal-mass (adaptive) ECE."""
    if len(probs) != len(labels) or not probs:
        return {"ece_width": 0.0, "ece_mass": 0.0, "brier": 0.0}
    ps = [max(0.0, min(1.0, float(p))) for p in probs]
    ys = [1.0 if bool(y) else 0.0 for y in labels]
    n = len(ps)
    brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n

    # Equal-width ECE
    ece_w = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(ps) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        conf = sum(ps[i] for i in idxs) / len(idxs)
        acc = sum(ys[i] for i in idxs) / len(idxs)
        ece_w += (len(idxs) / n) * abs(acc - conf)

    # Equal-mass (adaptive) ECE
    order = sorted(range(n), key=lambda i: ps[i])
    ece_m = 0.0
    for b in range(n_bins):
        st = (b * n) // n_bins
        en = ((b + 1) * n) // n_bins
        if en <= st:
            continue
        idxs = order[st:en]
        conf = sum(ps[i] for i in idxs) / len(idxs)
        acc = sum(ys[i] for i in idxs) / len(idxs)
        ece_m += (len(idxs) / n) * abs(acc - conf)

    return {
        "ece_width": round(ece_w, 6),
        "ece_mass": round(ece_m, 6),
        "brier": round(brier, 6),
    }


def compute_risk_coverage(
    scores: Sequence[float],
    labels: Sequence[int | bool],
    *,
    coverages: Sequence[float] = (0.90, 0.80, 0.60),
) -> dict[str, float]:
    """Computes Selective Accuracy at target coverages and exact AURC."""
    if len(scores) != len(labels) or not scores:
        out = {f"sel_acc_at_{int(c * 100)}": 0.0 for c in coverages}
        out["aurc"] = 1.0
        out["full_acc"] = 0.0
        return out

    order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
    ys = [1.0 if bool(labels[i]) else 0.0 for i in order]
    n = len(ys)

    cum_ok = 0.0
    risks: list[float] = []
    accs: list[float] = []
    for k in range(1, n + 1):
        cum_ok += ys[k - 1]
        acc_k = cum_ok / k
        accs.append(acc_k)
        risks.append(1.0 - acc_k)

    # Exact discrete AURC = (1/n) * sum_{k=1}^n risk(k/n)
    aurc = sum(risks) / n
    out: dict[str, float] = {
        "full_acc": round(100.0 * accs[-1], 2),
        "aurc": round(aurc, 6),
    }
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        out[f"sel_acc_at_{int(round(cov * 100))}"] = round(100.0 * accs[k - 1], 2)
    return out


def compute_abstention_metrics(
    conf_scores: Sequence[float],
    expected_abstain: Sequence[bool],
    threshold: float,
) -> dict[str, float]:
    """Evaluates abstention Precision/Recall/F1 when abstaining whenever ``conf < threshold``."""
    tp = fp = fn = tn = 0
    for sc, exp_abs in zip(conf_scores, expected_abstain):
        pred_abs = float(sc) < float(threshold)
        if pred_abs and exp_abs:
            tp += 1
        elif pred_abs and not exp_abs:
            fp += 1
        elif (not pred_abs) and exp_abs:
            fn += 1
        else:
            tn += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / max(1e-9, prec + rec)) if (prec + rec) > 0 else 0.0
    halluc_rate = fn / max(1, tp + fn)
    return {
        "threshold": round(float(threshold), 4),
        "abstain_precision": round(100.0 * prec, 2),
        "abstain_recall": round(100.0 * rec, 2),
        "abstain_f1": round(100.0 * f1, 2),
        "contradiction_hallucination_rate": round(100.0 * halluc_rate, 2),
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},  # type: ignore[dict-item]
    }


def choose_threshold_for_coverage(
    val_scores: Sequence[float], target_coverage: float = 0.80
) -> float:
    """Selects abstention threshold on validation scores to retain ``target_coverage``."""
    if not val_scores:
        return 0.5
    s = sorted(float(x) for x in val_scores)
    cut_idx = max(0, min(len(s) - 1, int(round((1.0 - target_coverage) * len(s)))))
    return s[cut_idx]


def fit_temperature_scaler(
    val_logits: Sequence[float],
    val_labels: Sequence[int | bool],
    *,
    min_temp: float = 0.25,
    max_temp: float = 10.0,
) -> float:
    """Fits bounded scalar post-hoc temperature ``T in [min_temp, max_temp]`` minimizing BCE on val."""
    if not val_logits or len(val_logits) != len(val_labels):
        return 1.0
    logits_t = torch.tensor([float(x) for x in val_logits], dtype=torch.float32)
    labels_t = torch.tensor([1.0 if bool(y) else 0.0 for y in val_labels], dtype=torch.float32)

    log_lo = math.log(max(1e-3, float(min_temp)))
    log_hi = math.log(max(float(min_temp) + 1e-3, float(max_temp)))

    best_t = 1.0
    best_nll = float("inf")
    # Coarse-to-fine bounded log-grid search (strictly deterministic, zero divergence)
    for step in range(61):
        t_val = math.exp(log_lo + (log_hi - log_lo) * (step / 60.0))
        nll = float(F.binary_cross_entropy_with_logits(logits_t / t_val, labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t_val
    fine_lo = max(log_lo, math.log(best_t) - 0.08)
    fine_hi = min(log_hi, math.log(best_t) + 0.08)
    for step in range(41):
        t_val = math.exp(fine_lo + (fine_hi - fine_lo) * (step / 40.0))
        nll = float(F.binary_cross_entropy_with_logits(logits_t / t_val, labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t_val
    return round(best_t, 5)


# ---------------------------------------------------------------------------
# U2: Calibrated Confidence Head Trainer (Zero Backbone Perturbation)
# ---------------------------------------------------------------------------

def train_confidence_head(
    model: Any,
    calibration_records: Sequence[dict[str, Any]],
    calibration_labels: Sequence[int | bool],
    tokenizer: Any,
    device: str | torch.device,
    *,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 3.0e-3,
    brier_weight: float = 0.5,
    freeze_backbone: bool = True,
) -> dict[str, float]:
    """Trains ``model.confidence_head`` with BCE + Brier loss (backbone frozen by default)."""
    conf_head = getattr(model, "conf_head", None) or getattr(model, "confidence_head", None)
    if conf_head is None:
        raise ValueError("Model must have an initialized `conf_head` (enable_confidence_head=True)")
    if len(calibration_records) != len(calibration_labels) or not calibration_records:
        raise ValueError("calibration_records and calibration_labels must have equal non-empty length")

    head_params = list(conf_head.parameters())
    head_ids = {id(p) for p in head_params}
    orig_req = [p.requires_grad for p in model.parameters()]

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad_(id(p) in head_ids)
        opt_params = head_params
    else:
        opt_params = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=1e-4)
    n = len(calibration_records)
    labels_all = [1.0 if bool(y) else 0.0 for y in calibration_labels]
    last_loss = 0.0

    try:
        model.train()
        for ep in range(max(1, epochs)):
            order = list(range(n))
            # Deterministic per-epoch shuffle
            g = torch.Generator().manual_seed(100 + ep)
            perm = torch.randperm(n, generator=g).tolist()
            order = [order[i] for i in perm]
            ep_losses: list[float] = []

            for start in range(0, n, batch_size):
                idxs = order[start : start + batch_size]
                sub_recs = [calibration_records[i] for i in idxs]
                y = torch.tensor([labels_all[i] for i in idxs], dtype=torch.float32, device=device)
                batch = collate_prompt_resp_batch(sub_recs, tokenizer, model, device)
                opt.zero_grad(set_to_none=True)
                out = model.compute_logprobs(
                    batch["prompt_ids"],
                    batch["resp_ids"],
                    prompt_mask=batch["prompt_mask"],
                    resp_mask=batch["resp_mask"],
                    prompt_mod_ids=batch["prompt_mod_ids"],
                    resp_mod_ids=batch["resp_mod_ids"],
                )
                c_logit = out.confidence_logit
                if c_logit is None:
                    raise RuntimeError("compute_logprobs returned confidence_logit=None")
                c_logit = c_logit.reshape(-1)
                bce = F.binary_cross_entropy_with_logits(c_logit, y)
                brier = (torch.sigmoid(c_logit) - y).pow(2).mean()
                loss = bce + brier_weight * brier
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                opt.step()
                ep_losses.append(float(loss.detach().item()))
            last_loss = sum(ep_losses) / max(1, len(ep_losses))
    finally:
        for p, req in zip(model.parameters(), orig_req):
            p.requires_grad_(req)
        model.eval()

    return {"final_cal_loss": round(last_loss, 5), "n_samples": n, "epochs": epochs}


# ---------------------------------------------------------------------------
# Confidence Extraction Helpers (U1, U2, U3)
# ---------------------------------------------------------------------------

def _extract_u1_confidence(
    gen_out: Any, item_idx: int, sample_idx: int
) -> tuple[float, float]:
    """Returns ``(mean_token_prob, min_ans_token_prob)`` in ``[0, 1]``."""
    tok_lp = getattr(gen_out, "token_logprobs", None)
    if tok_lp is None:
        seq_lp = getattr(gen_out, "seq_logprobs", None)
        if seq_lp is not None:
            p = float(math.exp(max(-20.0, min(0.0, float(seq_lp[item_idx, sample_idx].item())))))
            return p, p
        return 0.5, 0.5

    lp_row = tok_lp[item_idx, sample_idx]  # [T_resp]
    resp_mask = getattr(gen_out, "resp_mask", None)
    ans_mask = getattr(gen_out, "ans_mask", None)
    if resp_mask is not None:
        m = resp_mask[item_idx, sample_idx].bool()
        vals = lp_row[m] if m.any() else lp_row
    else:
        vals = lp_row
    mean_p = float(torch.exp(vals.clamp(min=-20.0, max=0.0)).mean().item())

    if ans_mask is not None:
        am = ans_mask[item_idx, sample_idx].bool()
        a_vals = lp_row[am] if am.any() else vals
    else:
        a_vals = vals
    min_p = float(torch.exp(a_vals.clamp(min=-20.0, max=0.0)).min().item())
    return mean_p, min_p


def evaluate_uncertainty_estimators(
    model: Any,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    k_consistency: int = 8,
    consistency_temp: float = 0.75,
    cal_temperature: float = 1.0,
    val_threshold_80: float | dict[str, float] | None = None,
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluates U1 (token-prob), U2 (conf_head), and U3 (K-sample consistency) reliability."""
    model.eval()
    pad_id = get_pad_id(tokenizer, model)

    labels_strict: list[int] = []
    expected_abstain: list[bool] = []
    u1_mean_probs: list[float] = []
    u1_min_probs: list[float] = []
    u2_raw_logits: list[float] = []
    u2_cal_probs: list[float] = []
    u3_scores: list[float] = []

    eff_bs = batch_size
    if str(device).startswith("mps") and k_consistency > 1:
        eff_bs = max(1, min(batch_size, 128 // max(1, k_consistency)))

    with torch.no_grad():
        for start in range(0, len(items), eff_bs):
            chunk = items[start : start + eff_bs]
            p_seqs: list[list[int]] = []
            pm_seqs: list[list[int] | None] = []
            for it in chunk:
                pb, pm = encode_text_compat(tokenizer, it["prompt"], add_bos=True, add_eos=False)
                p_seqs.append(pb)
                pm_seqs.append(pm)
            max_p = max(len(s) for s in p_seqs)
            p_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            p_mod = (
                torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
                if pm_seqs[0] is not None
                else None
            )
            for i, s in enumerate(p_seqs):
                p_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                if p_mod is not None and pm_seqs[i] is not None:
                    p_mod[i, : len(s)] = torch.tensor(pm_seqs[i], dtype=torch.long, device=device)

            # Greedy rollout for U1 & U2
            g1 = model.generate(
                p_ids,
                prompt_mod_ids=p_mod,
                tokenizer=tokenizer,
                num_samples=1,
                temperature=0.0,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                return_logprobs=True,
                return_confidence=True,
            )
            # K-sample rollouts for U3 self-consistency
            gk = model.generate(
                p_ids,
                prompt_mod_ids=p_mod,
                tokenizer=tokenizer,
                num_samples=k_consistency,
                temperature=consistency_temp,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                seed=seed + start,
                return_logprobs=False,
                return_confidence=False,
            )

            c_logits = getattr(g1, "conf_logits", None)
            c_probs_fb = getattr(g1, "confidence_scores", None)

            for i, it in enumerate(chunk):
                th, an = extract_think_ans_from_gen(g1, tokenizer, i, 0)
                res = verify_trace(
                    it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict", trace_tier=trace_tier
                )
                labels_strict.append(int(res.accepted))
                expected_abstain.append(bool(it.get("expected_abstain", False)))

                mp, minp = _extract_u1_confidence(g1, i, 0)
                u1_mean_probs.append(mp)
                u1_min_probs.append(minp)

                if c_logits is not None:
                    raw_l = float(c_logits[i, 0].item()) if c_logits.dim() == 2 else float(c_logits[i].item())
                    u2_raw_logits.append(raw_l)
                    u2_cal_probs.append(
                        1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw_l / max(1e-4, cal_temperature)))))
                    )
                elif c_probs_fb is not None:
                    # Convert already-sigmoid probabilities back to logits once before temperature scaling
                    p_raw = float(c_probs_fb[i, 0].item()) if c_probs_fb.dim() == 2 else float(c_probs_fb[i].item())
                    p_clamped = max(1e-6, min(1.0 - 1e-6, p_raw))
                    raw_l = math.log(p_clamped / (1.0 - p_clamped))
                    u2_raw_logits.append(raw_l)
                    u2_cal_probs.append(
                        1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw_l / max(1e-4, cal_temperature)))))
                    )
                else:
                    u2_raw_logits.append(0.0)
                    u2_cal_probs.append(mp)

                # U3: fraction agreeing with greedy ans + prompt-only self-consistency
                ans_counts: dict[str, int] = defaultdict(int)
                sc_vals: list[float] = []
                for k_i in range(k_consistency):
                    th_k, an_k = extract_think_ans_from_gen(gk, tokenizer, i, k_i)
                    ans_counts[an_k] += 1
                    _, sc_score = verify_prompt_only_self_consistency(it["prompt"], th_k, an_k)
                    sc_vals.append(sc_score)
                agree_frac = ans_counts.get(an, 0) / max(1, k_consistency)
                mean_sc = sum(sc_vals) / max(1, len(sc_vals))
                u3_scores.append(round(0.6 * agree_frac + 0.4 * mean_sc, 6))

    def _pack(name: str, probs: list[float]) -> dict[str, Any]:
        if isinstance(val_threshold_80, dict):
            thr = float(val_threshold_80.get(name, choose_threshold_for_coverage(probs, 0.80)))
        elif val_threshold_80 is not None and name == "U2_conf_head":
            thr = float(val_threshold_80)
        else:
            thr = choose_threshold_for_coverage(probs, 0.80)
        res_d: dict[str, Any] = {
            "estimator": name,
            "auroc": compute_auroc(probs, labels_strict),
            **compute_ece_and_brier(probs, labels_strict),
            **compute_risk_coverage(probs, labels_strict),
        }
        if any(expected_abstain):
            res_d["abstention"] = compute_abstention_metrics(probs, expected_abstain, threshold=thr)
        return res_d

    return {
        "n_items": len(items),
        "base_strict_acc_pct": round(100.0 * sum(labels_strict) / max(1, len(labels_strict)), 2),
        "U1_mean_tok_prob": _pack("U1_mean_tok_prob", u1_mean_probs),
        "U1_min_ans_prob": _pack("U1_min_ans_prob", u1_min_probs),
        "U2_conf_head": _pack("U2_conf_head", u2_cal_probs),
        "U3_k_consistency": _pack("U3_k_consistency", u3_scores),
        "raw_u2_logits": u2_raw_logits,
        "raw_scores": {
            "U1_mean_tok_prob": u1_mean_probs,
            "U1_min_ans_prob": u1_min_probs,
            "U2_conf_head": u2_cal_probs,
            "U3_k_consistency": u3_scores,
        },
        "labels_strict": labels_strict,
    }


# ---------------------------------------------------------------------------
# Test-Time Compute (TTC) Scaling Engine (`K = 1, 2, 4, 8, 16, 32`)
# ---------------------------------------------------------------------------

def _sync_device(device: str | torch.device) -> None:
    dev_s = str(device)
    if dev_s.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif dev_s.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _aggregate_prefix_k(
    item: dict[str, Any],
    thinks: Sequence[str],
    answers: Sequence[str],
    confs: Sequence[float],
    ver_results: Sequence[VerificationResult],
    sc_results: Sequence[tuple[bool, float]],
) -> dict[str, tuple[bool, bool]]:
    """Computes ``(ans_ok, strict_ok)`` for all 5 TTC aggregation rules on a K-rollout prefix."""
    K = len(answers)

    # 1. Pass@K (oracle ceiling)
    pass_ans = any(r.ans_ok for r in ver_results)
    pass_strict = any(r.accepted for r in ver_results)

    # 2. Maj@K (unweighted majority vote on `<ans>`)
    counts: dict[str, int] = defaultdict(int)
    for a in answers:
        counts[a] += 1
    maj_ans = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    maj_idx = next(i for i in range(K) if answers[i] == maj_ans)

    # 3. ConfMaj@K (calibrated confidence-weighted vote on `<ans>`)
    c_weights: dict[str, float] = defaultdict(float)
    for a, c in zip(answers, confs):
        c_weights[a] += max(1e-4, float(c))
    cmaj_ans = max(c_weights.items(), key=lambda kv: kv[1])[0]
    cmaj_idx = max(
        (i for i in range(K) if answers[i] == cmaj_ans),
        key=lambda i: float(confs[i]),
    )

    # 4. SelfVerifyRerank@K (STRICTLY prompt-only legal: zero oracle, zero py/story simulator!)
    sc_pass_idxs = [i for i in range(K) if sc_results[i][0]]
    if sc_pass_idxs:
        sv_weights: dict[str, float] = defaultdict(float)
        for i in sc_pass_idxs:
            sv_weights[answers[i]] += max(1e-4, float(confs[i])) * (0.5 + 0.5 * sc_results[i][1])
        sv_ans = max(sv_weights.items(), key=lambda kv: kv[1])[0]
        sv_idx = max(
            (i for i in sc_pass_idxs if answers[i] == sv_ans),
            key=lambda i: (sc_results[i][1], float(confs[i])),
        )
    else:
        sv_idx = max(range(K), key=lambda i: (sc_results[i][1], float(confs[i])))

    # 5. SandboxRerank@K (explicitly labeled external-interpreter upper bound)
    sb_pass = [i for i in range(K) if ver_results[i].accepted]
    if sb_pass:
        sb_idx = max(sb_pass, key=lambda i: float(confs[i]))
    else:
        sb_idx = max(range(K), key=lambda i: (ver_results[i].process_score, float(confs[i])))

    return {
        "pass_at_k": (pass_ans, pass_strict),
        "maj_at_k": (ver_results[maj_idx].ans_ok, ver_results[maj_idx].accepted),
        "conf_maj_at_k": (ver_results[cmaj_idx].ans_ok, ver_results[cmaj_idx].accepted),
        "self_verify_at_k": (ver_results[sv_idx].ans_ok, ver_results[sv_idx].accepted),
        "sandbox_rerank_at_k": (ver_results[sb_idx].ans_ok, ver_results[sb_idx].accepted),
    }


def evaluate_ttc_scaling(
    model: Any,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    k_values: Sequence[int] = (1, 2, 4, 8, 16, 32),
    temperature: float = 0.75,
    cal_temperature: float = 1.0,
    batch_size: int = 16,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "auto",
    seed: int = 42,
    measure_latency_per_k: bool = True,
) -> dict[str, Any]:
    """Measures exact TTC scaling curves & wall-clock latency across ``k_values``."""
    model.eval()
    k_sorted = sorted(set(int(k) for k in k_values))
    max_k = max(k_sorted)
    pad_id = get_pad_id(tokenizer, model)

    # Collect greedy (slot 0) + max_k - 1 sampled rollouts so K=1 is strictly greedy baseline!
    all_thinks: list[list[str]] = []
    all_answers: list[list[str]] = []
    all_confs: list[list[float]] = []
    all_vers: list[list[VerificationResult]] = []
    all_scs: list[list[tuple[bool, float]]] = []

    eff_bs = batch_size
    if str(device).startswith("mps") and max_k > 1:
        eff_bs = max(1, min(batch_size, 128 // max(1, max_k)))

    with torch.no_grad():
        for start in range(0, len(items), eff_bs):
            chunk = items[start : start + eff_bs]
            p_seqs: list[list[int]] = []
            pm_seqs: list[list[int] | None] = []
            for it in chunk:
                pb, pm = encode_text_compat(tokenizer, it["prompt"], add_bos=True, add_eos=False)
                p_seqs.append(pb)
                pm_seqs.append(pm)
            max_p = max(len(s) for s in p_seqs)
            p_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            p_mod = (
                torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
                if pm_seqs[0] is not None
                else None
            )
            for i, s in enumerate(p_seqs):
                p_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                if p_mod is not None and pm_seqs[i] is not None:
                    p_mod[i, : len(s)] = torch.tensor(pm_seqs[i], dtype=torch.long, device=device)

            g_greedy = model.generate(
                p_ids,
                prompt_mod_ids=p_mod,
                tokenizer=tokenizer,
                num_samples=1,
                temperature=0.0,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                return_logprobs=True,
                return_confidence=True,
            )
            g_samp = (
                model.generate(
                    p_ids,
                    prompt_mod_ids=p_mod,
                    tokenizer=tokenizer,
                    num_samples=max_k - 1,
                    temperature=temperature,
                    max_think_tokens=max_think_tokens,
                    max_ans_tokens=max_ans_tokens,
                    seed=seed + start,
                    return_logprobs=True,
                    return_confidence=True,
                )
                if max_k > 1
                else None
            )

            c_g = getattr(g_greedy, "conf_logits", None)
            c_s = getattr(g_samp, "conf_logits", None) if g_samp is not None else None

            for i, it in enumerate(chunk):
                th0, an0 = extract_think_ans_from_gen(g_greedy, tokenizer, i, 0)
                th_row = [th0]
                an_row = [an0]
                if c_g is not None:
                    raw = float(c_g[i, 0].item()) if c_g.dim() == 2 else float(c_g[i].item())
                    cf_row = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw / max(1e-4, cal_temperature)))))]
                else:
                    cf_row = [_extract_u1_confidence(g_greedy, i, 0)[0]]

                if g_samp is not None:
                    for k_i in range(max_k - 1):
                        thk, ank = extract_think_ans_from_gen(g_samp, tokenizer, i, k_i)
                        th_row.append(thk)
                        an_row.append(ank)
                        if c_s is not None:
                            raw = float(c_s[i, k_i].item())
                            cf_row.append(
                                1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw / max(1e-4, cal_temperature)))))
                            )
                        else:
                            cf_row.append(_extract_u1_confidence(g_samp, i, k_i)[0])

                vr_row = [
                    verify_trace(
                        it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict", trace_tier=trace_tier
                    )
                    for th, an in zip(th_row, an_row)
                ]
                sc_row = [
                    verify_prompt_only_self_consistency(it["prompt"], th, an)
                    for th, an in zip(th_row, an_row)
                ]
                all_thinks.append(th_row)
                all_answers.append(an_row)
                all_confs.append(cf_row)
                all_vers.append(vr_row)
                all_scs.append(sc_row)
            del g_greedy, g_samp, p_ids, p_mod
            if str(device).startswith("mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    # Exact wall-clock latency profiling per K on a representative batch
    latency_ms: dict[int, float] = {}
    if measure_latency_per_k and items:
        with torch.no_grad():
            for k_val in k_sorted:
                prof_n = min(len(items), batch_size)
                if str(device).startswith("mps") and k_val > 1:
                    prof_n = min(len(items), max(1, min(batch_size, 128 // max(1, k_val))))
                prof_items = items[:prof_n]
                p_seqs = [encode_text_compat(tokenizer, it["prompt"], add_bos=True, add_eos=False) for it in prof_items]
                max_p = max(len(s[0]) for s in p_seqs)
                p_ids = torch.full((len(prof_items), max_p), pad_id, dtype=torch.long, device=device)
                p_mod = (
                    torch.zeros((len(prof_items), max_p), dtype=torch.long, device=device)
                    if p_seqs[0][1] is not None
                    else None
                )
                for i, (pb, pm) in enumerate(p_seqs):
                    p_ids[i, : len(pb)] = torch.tensor(pb, dtype=torch.long, device=device)
                    if p_mod is not None and pm is not None:
                        p_mod[i, : len(pm)] = torch.tensor(pm, dtype=torch.long, device=device)
                _sync_device(device)
                t0 = time.perf_counter()
                _g_prof = model.generate(
                    p_ids,
                    prompt_mod_ids=p_mod,
                    tokenizer=tokenizer,
                    num_samples=k_val,
                    temperature=0.0 if k_val == 1 else temperature,
                    max_think_tokens=max_think_tokens,
                    max_ans_tokens=max_ans_tokens,
                    seed=seed,
                    return_logprobs=True,
                    return_confidence=True,
                )
                _sync_device(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latency_ms[k_val] = round(dt_ms / max(1, len(prof_items)), 3)
                del _g_prof, p_ids, p_mod
                if str(device).startswith("mps") and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

    # Aggregate accuracies for every K
    n = max(1, len(items))
    strategies = ("pass_at_k", "maj_at_k", "conf_maj_at_k", "self_verify_at_k", "sandbox_rerank_at_k")
    curve: dict[str, dict[str, Any]] = {}
    for k_val in k_sorted:
        hits_ans = {s: 0 for s in strategies}
        hits_strict = {s: 0 for s in strategies}
        for i in range(len(items)):
            agg = _aggregate_prefix_k(
                items[i],
                all_thinks[i][:k_val],
                all_answers[i][:k_val],
                all_confs[i][:k_val],
                all_vers[i][:k_val],
                all_scs[i][:k_val],
            )
            for s in strategies:
                hits_ans[s] += int(agg[s][0])
                hits_strict[s] += int(agg[s][1])
        curve[f"K={k_val}"] = {
            "K": k_val,
            "ms_per_prompt": latency_ms.get(k_val, 0.0),
            **{f"{s}_ans_pct": round(100.0 * hits_ans[s] / n, 2) for s in strategies},
            **{f"{s}_strict_pct": round(100.0 * hits_strict[s] / n, 2) for s in strategies},
        }

    return {
        "n_items": len(items),
        "temperature": temperature,
        "k_values": k_sorted,
        "curve": curve,
    }
