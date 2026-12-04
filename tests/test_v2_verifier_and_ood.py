"""Adversarial Phase 2 Foundation Suite: process_verifier, ood_benchmarks, RSI math, WSP & reliability."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import pytest
import torch

from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import (
    audit_zero_leakage,
    build_adversarial_stress_v2,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    compute_rule_signature,
    get_induce_partition,
    is_induce_ops_allowed_id,
    is_induce_ops_ood,
    load_fixed_exam_v1,
    normalize_prompt,
)
from philosopher_v2.process_verifier import (
    PRIMITIVE_KEYS,
    _format_program_think_tier2,
    apply_composed_rule,
    parse_induce_prompt,
    select_best_rollout,
    simulate_py_trace,
    verify_prompt_only_self_consistency,
    verify_trace,
)
from philosopher_v2.reliability import (
    compute_abstention_metrics,
    compute_auroc,
    compute_ece_and_brier,
    compute_risk_coverage,
    evaluate_ttc_scaling,
    evaluate_uncertainty_estimators,
    fit_temperature_scaler,
    train_confidence_head,
)
from philosopher_v2.rsi_algorithms import (
    DiagonalEWC,
    GoldilocksFrontierChallenger,
    RSISessionRunner,
    _student_t_two_sided_p,
    compute_group_advantages,
    make_preset_rsi_config,
    paired_rsi_vs_control_stats,
    schulman_reverse_kl,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer
from philosopher_v2.weight_space_prog import (
    MetaEpisode,
    WeightSpaceProgrammer,
    WSPConfig,
    run_grad_kstep_control,
    shuffle_fast_deltas_control,
)


_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Process Verifier Adversarial Checks
# ---------------------------------------------------------------------------


def test_process_verifier_induce_algebraic_equivalence_and_hack_rejection() -> None:
    # add1+add1 is algebraically equivalent to add2; verifier must accept either valid explanation
    p = "induce: [0,1,2] -> [2,3,4] ; [5,6,7] -> [7,0,1] ; [3,4,5] ->"
    r_equiv = verify_trace(p, "rule +2m8 -> 5,6,7", "5,6,7", known_gold="5,6,7", mode="process_strict")
    r_comp = verify_trace(p, "rule +1m8 then +1m8 -> 4,5,6", "5,6,7", known_gold="5,6,7", mode="process_strict")
    assert r_equiv.accepted is True and r_equiv.proc_ok is True
    assert r_comp.accepted is True and r_comp.proc_ok is True

    # Lucky correct answer with wrong rule / hallucinated intermediate must be REJECTED by process_strict
    p_cond = "induce: [4,1,2] -> [4,2,1] ; [3,5,6] -> [3,6,5] ; [2,0,7] ->"
    r_wrong_rule = verify_trace(
        p_cond, "rule if0ev_sw12 -> 2,7,0", "2,7,0", known_gold="2,7,0", mode="process_strict"
    )
    r_wrong_mid = verify_trace(
        p_cond, "rule swap12 -> 2,0,7", "2,7,0", known_gold="2,7,0", mode="process_strict"
    )
    r_gibberish = verify_trace(
        p_cond, "blah blah hallucination " * 5, "2,7,0", known_gold="2,7,0", mode="process_strict"
    )
    r_outcome = verify_trace(
        p_cond, "blah blah hallucination " * 5, "2,7,0", known_gold="2,7,0", mode="outcome_only"
    )
    assert r_wrong_rule.ans_ok is True and r_wrong_rule.proc_ok is False and r_wrong_rule.accepted is False
    assert r_wrong_mid.ans_ok is True and r_wrong_mid.proc_ok is False and r_wrong_mid.accepted is False
    assert r_gibberish.ans_ok is True and r_gibberish.proc_ok is False and r_gibberish.accepted is False
    assert r_outcome.accepted is True  # outcome_only ablation reproduces v1.0 weakness

    # Length-hacking selection vs verified parsimony selection
    results = [r_gibberish, r_equiv]
    assert select_best_rollout(results, allow_length_hack=True) == 0  # legacy picks longest gibberish
    assert select_best_rollout(results, allow_length_hack=False) == 1  # v2 picks verified trace


def test_process_verifier_py_story_tier1_tier2_and_prompt_legal_self_consistency() -> None:
    p_py = "py: set a= 2 ; set b= 5 ; set c= 1 ; set clk= 4 ; if clk even then swap a,b ; if a even then swap b,c ->"
    # After step 1 (clk=4 even): a=5,b=2,c=1,clk=4. After step 2 (a=5 odd, no swap): 5,2,1,4.
    r_t1 = verify_trace(p_py, "clk=4 even a=5 b=2 c=1", "5,2,1,4", mode="process_strict", trace_tier="tier1")
    r_t2_ok = verify_trace(
        p_py, "s1:5,2,1,4 ; s2:5,2,1,4 ; end:clk=4 even a=5 b=2 c=1", "5,2,1,4", mode="process_strict", trace_tier="tier2"
    )
    r_t2_bad_step = verify_trace(
        p_py, "s1:2,5,1,4 ; s2:5,2,1,4 ; end:clk=4 even a=5 b=2 c=1", "5,2,1,4", mode="process_strict", trace_tier="tier2"
    )
    r_parity_bad = verify_trace(p_py, "clk=4 odd a=5 b=2 c=1", "5,2,1,4", mode="process_strict", trace_tier="tier1")
    r_mismatch = verify_trace(p_py, "clk=4 even a=2 b=5 c=1", "5,2,1,4", mode="process_strict", trace_tier="tier1")

    assert r_t1.accepted is True
    assert r_t2_ok.accepted is True
    assert r_t2_bad_step.accepted is False and r_t2_bad_step.first_error_step == 0
    assert r_parity_bad.accepted is False
    assert r_mismatch.accepted is False and r_mismatch.error_type == "think_ans_mismatch"

    # Prompt-only self-consistency MUST NOT use a py/story simulator (checks internal consistency only)
    ok_consistent_wrong, _ = verify_prompt_only_self_consistency(p_py, "clk=4 even a=2 b=5 c=1", "2,5,1,4")
    ok_inconsistent, _ = verify_prompt_only_self_consistency(p_py, "clk=4 odd a=5 b=2 c=1", "5,2,1,4")
    assert ok_consistent_wrong is True  # internally consistent even though wrong -> proves zero oracle/simulator cheat
    assert ok_inconsistent is False


# ---------------------------------------------------------------------------
# 2. OOD Functional-Equivalence Partition & Zero-Leakage Benchmark Checks
# ---------------------------------------------------------------------------


def test_ood_induce_partition_zero_collisions_and_exact_disjointness() -> None:
    part = get_induce_partition()
    assert len(part.sig_to_1op) == 8
    assert len(part.id_2op_sigs) == 22
    assert len(part.ood_2op_sigs) == 12
    assert len(part.id_3op_sigs) == 94
    assert len(part.ood_3op_sigs) == 30

    # Strict disjointness across all equivalence class sets
    id_all = set(part.sig_to_1op.keys()) | set(part.id_2op_sigs) | set(part.id_3op_sigs) | {part.identity_sig}
    ood_all = set(part.ood_2op_sigs) | set(part.ood_3op_sigs)
    assert len(id_all & ood_all) == 0

    # Exhaustive check over FULL 512-input [0..7]^3 domain: _SIGNATURE_PROBES has ZERO collisions for d<=3
    all_512 = [(a, b, c) for a in range(8) for b in range(8) for c in range(8)]
    probe_to_full: dict[tuple, tuple] = {}
    for d in (0, 1, 2, 3):
        for ops in itertools.product(PRIMITIVE_KEYS, repeat=d):
            ps = compute_rule_signature(ops)
            fs = tuple(tuple(apply_composed_rule(x, ops)) for x in all_512)
            if ps in probe_to_full:
                assert probe_to_full[ps] == fs, f"Probe signature collision for {ops}"
            else:
                probe_to_full[ps] = fs

    # Every syntactic representative in OOD is flagged OOD and disallowed as ID
    for ops in part.ood_2op_reps + part.ood_3op_reps:
        assert is_induce_ops_ood(ops) is True
        assert is_induce_ops_allowed_id(ops) is False
    for ops in part.id_2op_reps + part.id_3op_reps:
        assert is_induce_ops_ood(ops) is False
        assert is_induce_ops_allowed_id(ops) is True


def test_ood_long_horizon_and_adversarial_suites_integrity() -> None:
    part = get_induce_partition()
    fixed_v1 = load_fixed_exam_v1(str(_REPO_ROOT))
    val_v2 = build_val_exam_v2(repo_root=str(_REPO_ROOT))
    ood_ind = build_ood_induce_v2()
    long_h = build_long_horizon_v2(n_per_horizon=20)
    adv_s = build_adversarial_stress_v2(n_per_probe=30)

    # 1. Zero prompt overlap between val_v2, fixed_v1, and ood_ind
    p_v1 = {normalize_prompt(it["prompt"]) for k in ("1", "2", "3") for it in fixed_v1[k]}
    p_val = {normalize_prompt(it["prompt"]) for k in ("1", "2", "3") for it in val_v2[k]}
    p_ood = {normalize_prompt(it["prompt"]) for items in ood_ind.values() for it in items}
    assert len(p_v1 & p_val) == 0
    assert len(p_val & p_ood) == 0
    assert len(p_v1 & p_ood) == 0

    # 2. Every OOD induce item (2-op, 3-op, 4-op) is unambiguous against <=3-op and strictly OOD
    for split_name, items in ood_ind.items():
        for it in items:
            if split_name in ("ood_2op", "ood_3op"):
                assert is_induce_ops_ood(it["ops"]) is True
            else:
                assert is_induce_ops_allowed_id(it["ops"]) is False
            parsed = parse_induce_prompt(it["prompt"])
            assert parsed is not None
            pairs, tst = parsed
            consistent = [c for c in part.all_le3_reps if all(apply_composed_rule(i, c) == o for i, o in pairs)]
            outs = {tuple(apply_composed_rule(tst, c)) for c in consistent}
            if split_name in ("ood_2op", "ood_3op"):
                assert len(outs) == 1
            else:
                # For 4-op, no <=3-op rule may disagree with gold answer
                gold_t = tuple(int(x) for x in it["ans"].split(","))
                assert all(o == gold_t for o in outs)

    # 3. Every 16/32/64-op long-horizon item verifies cleanly without known_gold & has multi-hop conditionals
    for name, items in long_h.items():
        assert len(items) == 20
        for it in items:
            r = verify_trace(it["prompt"], it["think"], it["ans"], known_gold=None, mode="process_strict")
            assert r.accepted is True, f"Failed gold verification in {name}"
            has_mh = (
                ("if clk even then swap a,b ; if a even then swap b,c" in it["prompt"])
                or ("if dial even then swap Ava,Ben. if Ava even then swap Ben,Zoe." in it["prompt"])
            )
            assert has_mh, f"Missing multi-hop conditional in {name}"

    # 4. Every contradictory stress item truly requires abstention (even without known_gold)
    for it in adv_s["contradictory_abstain"]:
        r_abs = verify_trace(it["prompt"], it["think"], "UNCERTAIN", known_gold=None, mode="process_strict")
        r_guess = verify_trace(it["prompt"], "clk=0 even a=0 b=0 c=0", "0,0,0,0", known_gold=None, mode="process_strict")
        assert r_abs.accepted is True and r_abs.abstained is True
        assert r_guess.accepted is False

    # 5. Leakage gate passes clean Challenger batches and catches injected OOD / prompt leaks
    ch = GoldilocksFrontierChallenger(seed=42)
    clean_batch = ch.sample_batch(60, use_goldilocks=True)
    rep_clean = audit_zero_leakage(clean_batch, {"fixed_L1": fixed_v1["1"], "ood_2op": ood_ind["ood_2op"]})
    assert rep_clean.clean is True
    rep_leak_prompt = audit_zero_leakage([fixed_v1["1"][0]], {"fixed_L1": fixed_v1["1"]})
    assert rep_leak_prompt.clean is False and rep_leak_prompt.exact_prompt_overlaps == 1
    rep_leak_ood = audit_zero_leakage([ood_ind["ood_2op"][0]], {"fixed_L1": fixed_v1["1"]})
    assert rep_leak_ood.clean is False and rep_leak_ood.ood_induce_class_leaks == 1


# ---------------------------------------------------------------------------
# 3. RSI Math, Weight-Space Programming & Reliability Calibration Checks
# ---------------------------------------------------------------------------


def test_rsi_math_invariants_kl_advantages_and_student_t() -> None:
    # Schulman reverse KL is strictly >= 0 and == 0 iff logp_cur == logp_ref
    lp = torch.tensor([-1.5, -0.2, -4.0])
    assert torch.allclose(schulman_reverse_kl(lp, lp), torch.zeros_like(lp), atol=1e-7)
    kl_diff = schulman_reverse_kl(lp, lp - 0.7)
    assert (kl_diff > 0.0).all()

    # Group advantages zero out constant-reward groups and sum to 0 per group
    rew = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, -0.2]])
    for atype in ("rloo", "grpo"):
        adv = compute_group_advantages(rew, advantage_type=atype)
        assert torch.allclose(adv[0], torch.zeros(4))
        assert abs(float(adv[1].sum().item())) < 1e-5

    # Pure-Python Student-t p-value accuracy against exact analytical critical points
    assert _student_t_two_sided_p(4.302653, df=2) == pytest.approx(0.05, abs=1e-5)
    assert _student_t_two_sided_p(2.776445, df=4) == pytest.approx(0.05, abs=1e-5)
    assert _student_t_two_sided_p(4.604095, df=4) == pytest.approx(0.01, abs=1e-5)

    # Paired stats rigorous gate requires n >= 5, all wins, and p < 0.05
    s_win = paired_rsi_vs_control_stats([65.0, 68.0, 66.0, 67.0, 69.0], [50.0, 51.0, 52.0, 50.0, 51.0])
    s_tie = paired_rsi_vs_control_stats([50.0, 51.0, 52.0, 50.0, 51.0], [50.0, 51.0, 52.0, 50.0, 51.0])
    assert s_win["beats_control_rigorously"] is True
    assert s_tie["beats_control_rigorously"] is False


def test_wsp_meta_grad_flow_and_base_weight_immutability_on_real_v2_model() -> None:
    torch.manual_seed(42)
    val_v2 = build_val_exam_v2(n_per_level=12, repo_root=str(_REPO_ROOT))
    tok = PhilosopherV2Tokenizer.from_corpus(
        [f"{it['prompt']} <think> {it['think']} </think> <ans> {it['ans']} </ans>" for it in val_v2["1"]],
        mode="superbpe_op_atomic",
        vocab_size=320,
    )
    cfg = PhilosopherV2Config(
        arch_type="ar",
        vocab_size=tok.vocab_size,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        d_model=48,
        n_heads=4,
        n_layers=4,
        enable_confidence_head=True,
        conf_detach_backbone=True,
    )
    model = PhilosopherV2Model(cfg)
    base_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    wsp = WeightSpaceProgrammer(model, WSPConfig(d_model=48, lora_rank=2, hidden_dim=48, bottleneck_dim=8))
    opt = torch.optim.AdamW(wsp.parameters(), lr=1e-3)
    err_recs = val_v2["1"][:2]
    ver_res = [verify_trace(r["prompt"], "bad", "9,9,9,9", known_gold=r["ans"]) for r in err_recs]
    ep = MetaEpisode(
        target_skill="swap_order",
        err_records=err_recs,
        ver_results=ver_res,
        eval_records=val_v2["1"][2:4],
        keep_records=val_v2["1"][4:6],
        win_records=val_v2["1"][6:8],
    )

    m1 = wsp.meta_train_step(model, [ep], tok, "cpu", opt)
    m2 = wsp.meta_train_step(model, [ep], tok, "cpu", opt)
    assert math.isfinite(m1["meta_loss"]) and math.isfinite(m2["meta_loss"])
    # On step 2 (after zero-init gate breaks symmetry), every editor param gets finite nonzero grad
    for name, p in wsp.editor.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad in editor.{name} on step 2"

    # Base weights must remain bit-for-bit unchanged after WSP meta-steps AND grad-kstep control
    _ = run_grad_kstep_control(model, err_recs, tok, "cpu", k_steps=2)
    for k, prev in base_before.items():
        assert torch.equal(prev, model.state_dict()[k]), f"Base weight mutated: {k}"

    # Shuffled-delta derangement never maps an episode to itself when n >= 2
    d0 = {"a": (torch.zeros(1), torch.zeros(1))}
    d1 = {"a": (torch.ones(1), torch.ones(1))}
    d2 = {"a": (torch.full((1,), 2.0), torch.full((1,), 2.0))}
    shuf = shuffle_fast_deltas_control([d0, d1, d2], seed=42)
    assert all(shuf[i] is not orig for i, orig in enumerate([d0, d1, d2]))


def test_reliability_metrics_and_temperature_scaling_invariants() -> None:
    # Perfect ranker -> AUROC=1.0; constant -> AUROC=0.5; reversed -> AUROC=0.0
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert compute_auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)
    assert compute_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)

    # Risk-coverage monotonic improvement for well-ranked scores
    rc = compute_risk_coverage([0.95, 0.90, 0.85, 0.40, 0.10], [1, 1, 1, 0, 0])
    assert rc["sel_acc_at_60"] == pytest.approx(100.0)
    assert rc["full_acc"] == pytest.approx(60.0)
    assert rc["aurc"] < 0.2

    # ECE/Brier & bounded temperature scaler
    cal = compute_ece_and_brier([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0])
    assert 0.0 <= cal["ece_width"] <= 0.11
    assert cal["brier"] == pytest.approx(0.01, abs=1e-6)
    t_fit = fit_temperature_scaler([6.0, 5.0, -5.0, -6.0, 4.0, -4.0], [1, 0, 0, 1, 1, 0])
    assert 0.25 <= t_fit <= 10.0

    # Abstention precision/recall
    ab = compute_abstention_metrics([0.1, 0.2, 0.8, 0.9], [True, True, False, False], threshold=0.5)
    assert ab["abstain_precision"] == 100.0 and ab["abstain_recall"] == 100.0
    assert ab["contradiction_hallucination_rate"] == 0.0

    # Diagonal EWC penalty is zero at anchor and strictly positive after perturbation
    lin = torch.nn.Linear(4, 2)
    ewc = DiagonalEWC(lin, lam=10.0)
    ewc.accumulate_fisher_step(lin, lin(torch.randn(2, 4)).pow(2).mean())
    ewc.finalize_fisher(1)
    assert float(ewc.penalty(lin).item()) == 0.0
    with torch.no_grad():
        lin.weight.add_(0.1)
    assert float(ewc.penalty(lin).item()) > 0.0


# ---------------------------------------------------------------------------
# 6. Live PhilosopherV2Model Regressions for All 6 Phase 2 Fixes (#20 -> #24)
# ---------------------------------------------------------------------------


def test_phase2_live_model_regressions_process_shaped_oor_confidence_and_6_rsi_arms() -> None:
    import copy

    id_exam = load_fixed_exam_v1()
    val_exam = build_val_exam_v2()
    lh = build_long_horizon_v2()
    adv = build_adversarial_stress_v2()

    # Regression #4: 60/60 out_of_range items are unambiguous and pass verify_trace(known_gold=None)
    oor = adv["out_of_range"]
    assert len(oor) == 60
    for idx, item in enumerate(oor):
        res = verify_trace(item["prompt"], item["think"], item["ans"], known_gold=None, mode="process_strict")
        assert res.accepted and res.ans_ok and res.proc_ok, f"out_of_range[{idx}] failed: {res}"

    # Regression #3: process_shaped NEVER accepts wrong induce rule or corrupted Tier-2 trace (even if process_score >= 0.85)
    p_cond = "induce: [4,1,2] -> [4,2,1] ; [3,5,6] -> [3,6,5] ; [2,0,7] ->"
    r_bad_ind = verify_trace(p_cond, "rule if0ev_sw12 -> 2,7,0", "2,7,0", known_gold="2,7,0", mode="process_shaped")
    assert r_bad_ind.ans_ok is True and r_bad_ind.proc_ok is False and r_bad_ind.accepted is False

    t2_item = lh["py_16op"][0]
    tr = simulate_py_trace(t2_item["prompt"])
    nf_states = [s.state_after for s in tr.steps if not s.is_filler]
    good_t2 = _format_program_think_tier2("py", nf_states, tr.final_state, max_checkpoints=16)
    parts = good_t2.split(" ; ")
    parts[-2] = parts[-2].split(":")[0] + ":99,99,99,99"
    bad_t2 = " ; ".join(parts)
    r_good_t2 = verify_trace(t2_item["prompt"], good_t2, t2_item["ans"], known_gold=t2_item["ans"], mode="process_shaped", trace_tier="tier2")
    r_bad_t2 = verify_trace(t2_item["prompt"], bad_t2, t2_item["ans"], known_gold=t2_item["ans"], mode="process_shaped", trace_tier="tier2")
    assert r_good_t2.accepted is True
    assert r_bad_t2.process_score >= 0.85 and r_bad_t2.accepted is False

    # Build real live PhilosopherV2Model with conf_head enabled
    sample_texts = [x["prompt"] + " " + x.get("think", "") + " " + x["ans"] for x in val_exam["1"][:20] + val_exam["2"][:20]]
    tok = PhilosopherV2Tokenizer(mode="superbpe_op_atomic").train(sample_texts, vocab_size=384)
    cfg = PhilosopherV2Config(
        arch_type="ar",
        d_model=64,
        n_layers=2,
        n_heads=4,
        clk_wreath_heads=2,
        swap_wreath_heads=2,
        attn_layers=(1,),
        wreath_clk_layers=(0,),
        wreath_swap_layers=(),
        vocab_size=tok.vocab_size,
        max_seq_len=192,
        think_start_id=tok.think_start_id,
        think_end_id=tok.think_end_id,
        ans_start_id=tok.ans_start_id,
        ans_end_id=tok.ans_end_id,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_end_id if hasattr(tok, "eos_end_id") else tok.eos_token_id,
        mask_token_id=tok.mask_token_id,
        enable_confidence_head=True,
    )
    model = PhilosopherV2Model(cfg).eval()

    # Regression #1 + #2 + #6b: train_confidence_head (0.0 backbone drift), uncertainty estimators, TTC scaling
    base_snap = {k: v.detach().clone() for k, v in model.named_parameters() if not k.startswith("conf_head.")}
    cal_items = val_exam["1"][:6]
    cal_hist = train_confidence_head(model, cal_items, [1, 0, 1, 0, 1, 0], tok, "cpu", epochs=2, batch_size=3, lr=1e-3)
    assert math.isfinite(cal_hist["final_cal_loss"])
    for k, prev in base_snap.items():
        assert torch.equal(prev, dict(model.named_parameters())[k]), f"Backbone drifted on {k}"

    unc = evaluate_uncertainty_estimators(model, tok, cal_items[:4], "cpu", k_consistency=2, batch_size=2, max_think_tokens=8, max_ans_tokens=6)
    assert "U1_mean_tok_prob" in unc and "U2_conf_head" in unc and "U3_k_consistency" in unc
    ttc = evaluate_ttc_scaling(model, tok, cal_items[:3], "cpu", k_values=(1, 2), batch_size=2, max_think_tokens=8, max_ans_tokens=6, seed=7)
    assert "curve" in ttc and "K=2" in ttc["curve"]

    # Regression #5 + #6a + all 6 RSI arms live step-count parity on real PhilosopherV2Model
    val_small = {k: v[:4] for k, v in val_exam.items()}
    boot_pool = val_exam["1"][4:12] + val_exam["2"][4:12]
    banned_id = {x["prompt"] for lv in id_exam.values() for x in lv if isinstance(x, dict) and "prompt" in x}
    val_all_prompts = {x["prompt"] for lv in val_small.values() for x in lv}

    step_counts: dict[str, int] = {}
    for arm in ("C0_fixed_data", "A1_sft_v1", "A1_sft_proc", "A2_goldilocks_sft", "A3_grpo_rloo", "A4_simpo_dpo"):
        acfg = make_preset_rsi_config(
            arm,
            n_sessions=1,
            steps_per_session=2,
            batch_size=2,
            k_rollouts=2,
            n_challenges=4,
            rollout_batch_size=4,
            seed=42,
            max_think_tokens=8,
            max_ans_tokens=6,
        )
        runner = RSISessionRunner(
            model=copy.deepcopy(model),
            tokenizer=tok,
            bootstrap_pool=boot_pool,
            val_exam=val_small,
            config=acfg,
            device="cpu",
            banned_prompts=banned_id,
        )
        if arm == "A3_grpo_rloo":
            for vp in val_all_prompts:
                assert normalize_prompt(vp) in runner.challenger.banned_prompts or vp in runner.challenger.banned_prompts
            lv4_batch = runner.challenger.sample_batch(12, use_goldilocks=False, fixed_level=4)
            for item in lv4_batch:
                assert normalize_prompt(item["prompt"]) not in runner.challenger.banned_prompts
        sessions = runner.run_all_sessions()
        assert len(sessions) == 1
        step_counts[arm] = int(sessions[0]["total_grad_steps"])

    assert step_counts == {arm: 2 for arm in step_counts}, f"Step parity broken across arms: {step_counts}"
