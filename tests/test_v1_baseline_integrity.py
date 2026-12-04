"""Phase 0 Baseline Integrity Suite: Philosopher v1.0 smoke, determinism, parity, verifier & baseline facts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from philosopher.brain import (
    ANS_LEN,
    BLOCK_LEN,
    ENGRAM_BUCKETS,
    SPECIALIST_NAMES,
    THINK_LEN,
    PhilosopherBrain,
    RecursiveEncoderKDAGroup,
)
from philosopher.rsi_engine import (
    PhilosopherRSIManager,
    collate_prompts_only,
    collate_records,
    decode_zones,
)
from philosopher.sandbox_verifier import (
    EvolutionaryChallenger,
    parse_and_verify_prompt,
)
from philosopher.tokenizer import SURFACE_MODIFIERS, PhilosopherTokenizer


_REPO_ROOT = Path(__file__).resolve().parents[1]
_BRAIN_PATH = _REPO_ROOT / "checkpoints" / "brain.pt"
_TOK_PATH = _REPO_ROOT / "checkpoints" / "tokenizer.json"
_EXAM_PATH = _REPO_ROOT / "vault" / "fixed_exam.json"
_STATE_PATH = _REPO_ROOT / "vault" / "rsi_state.json"

_EXPECTED_V1_PARAMS = 1_521_659
_EXPECTED_V1_BASE_VOCAB = 846
_EXPECTED_V1_MOD_VOCAB = 14


@pytest.fixture(scope="module")
def v1_bundle() -> tuple[PhilosopherBrain, PhilosopherTokenizer, dict, dict]:
    tok = PhilosopherTokenizer.load(str(_TOK_PATH))
    brain = PhilosopherBrain(
        base_vocab=len(tok.base_to_id),
        mod_vocab=len(tok.mod_to_id),
        mask_base_id=tok.base_to_id["<MASK>"],
    )
    sd = torch.load(str(_BRAIN_PATH), map_location="cpu", weights_only=True)
    brain.load_state_dict(sd)
    brain.eval()
    exam = json.loads(_EXAM_PATH.read_text(encoding="utf-8"))
    state = json.loads(_STATE_PATH.read_text(encoding="utf-8"))
    return brain, tok, exam, state


def test_v1_constants_tokenizer_and_parameter_count(
    v1_bundle: tuple[PhilosopherBrain, PhilosopherTokenizer, dict, dict],
) -> None:
    brain, tok, exam, state = v1_bundle

    assert THINK_LEN == 28
    assert ANS_LEN == 12
    assert BLOCK_LEN == 40
    assert ENGRAM_BUCKETS == 512
    assert len(SPECIALIST_NAMES) == 4
    assert len(SURFACE_MODIFIERS) == _EXPECTED_V1_MOD_VOCAB

    assert len(tok.base_to_id) == _EXPECTED_V1_BASE_VOCAB
    assert len(tok.mod_to_id) == _EXPECTED_V1_MOD_VOCAB
    assert "<MASK>" in tok.base_to_id
    assert "<think>" in tok.base_to_id and "</think>" in tok.base_to_id
    assert "<ans>" in tok.base_to_id and "</ans>" in tok.base_to_id

    total_params = sum(p.numel() for p in brain.parameters())
    assert total_params == _EXPECTED_V1_PARAMS
    for name, p in brain.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter in v1.0 brain.pt: {name}"

    assert {k: len(v) for k, v in exam.items()} == {"1": 90, "2": 90, "3": 90, "ai_think": 80}

    # Verify documented v1.0 rsi_state.json baseline facts
    assert state["session"] == 10
    assert state["current_level"] == 1
    assert state["snap_clk_ready"] is True
    assert state["snap_box_ready"] is False
    assert state["self_play_discoveries"] == 623
    assert state["vault_size"] == 7209
    assert len(state["history"]) == 10

    s0_pre = state["history"][0]["pre_scores"]
    s10_post = state["history"][-1]["post_scores"]
    assert s0_pre["L1_exact"] == pytest.approx(20.0, abs=1e-9)
    assert s0_pre["L2_exact"] == pytest.approx(10.0, abs=1e-9)
    assert s0_pre["L3_exact"] == pytest.approx(400.0 / 90.0, abs=1e-9)
    assert s10_post["L1_exact"] == pytest.approx(40.0, abs=1e-9)
    assert s10_post["L2_exact"] == pytest.approx(1300.0 / 90.0, abs=1e-9)
    assert s10_post["L3_exact"] == pytest.approx(300.0 / 90.0, abs=1e-9)


def test_v1_forward_smoke_algebraic_and_prose_and_backward(
    v1_bundle: tuple[PhilosopherBrain, PhilosopherTokenizer, dict, dict],
) -> None:
    brain, tok, exam, _ = v1_bundle

    # Algebraic forward smoke
    prompts = [exam["1"][0]["prompt"], exam["2"][0]["prompt"]]
    pb, pm = collate_prompts_only(prompts, tok, "cpu")
    with torch.no_grad():
        b_logs, m_logs, b_mag, c_mag = brain(pb, pm, explore_temp=0.0, prose_mode=False)
    assert len(b_logs) == 4 and len(m_logs) == 4
    for bl, ml in zip(b_logs, m_logs):
        assert bl.shape == (2, BLOCK_LEN, _EXPECTED_V1_BASE_VOCAB)
        assert ml.shape == (2, BLOCK_LEN, _EXPECTED_V1_MOD_VOCAB)
        assert torch.isfinite(bl).all() and torch.isfinite(ml).all()
    assert math.isfinite(float(b_mag.item())) and math.isfinite(float(c_mag.item()))

    # Prose forward smoke
    pb_a, pm_a, _, _, _, _ = collate_records(exam["ai_think"][:2], tok, "cpu")
    with torch.no_grad():
        ba_logs, ma_logs, b_mag_p, c_mag_p = brain(pb_a, pm_a, explore_temp=0.0, prose_mode=True)
    assert len(ba_logs) == 4 and len(ma_logs) == 4
    assert torch.isfinite(ba_logs[-1]).all() and torch.isfinite(ma_logs[-1]).all()
    assert float(b_mag_p.item()) == 0.0 and float(c_mag_p.item()) == 0.0

    # Fresh model backward smoke (do not touch loaded baseline weights)
    torch.manual_seed(42)
    fresh = PhilosopherBrain(
        base_vocab=len(tok.base_to_id),
        mod_vocab=len(tok.mod_to_id),
        mask_base_id=tok.base_to_id["<MASK>"],
    )
    fresh.train()
    fb, fm, fb_mag, fc_mag = fresh(pb, pm, explore_temp=0.0, prose_mode=False)
    loss = fb[-1].pow(2).mean() + fm[-1].pow(2).mean() + 0.1 * (fb_mag + fc_mag)
    loss.backward()
    for name, p in fresh.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"


def test_v1_recursive_encoder_group_is_strictly_pointwise() -> None:
    """Encodes the documented v1.0 defect: RecursiveEncoderKDAGroup has zero cross-token mixing."""
    torch.manual_seed(7)
    grp = RecursiveEncoderKDAGroup(d_model=32).eval()
    x1 = torch.randn(1, 8, 32)
    x2 = x1.clone()
    x2[:, 3, :] += 5.0  # Perturb ONLY token index 3
    depth_vec = torch.randn(1, 1, 32)
    mhc_scale = torch.tensor(0.2)
    not_pad = torch.ones(1, 8, 1)

    with torch.no_grad():
        y1 = grp(x1, depth_vec, mhc_scale, not_pad)
        y2 = grp(x2, depth_vec, mhc_scale, not_pad)

    # Every token j != 3 must be bit-for-bit identical (zero token-to-token mixing)
    for j in range(8):
        if j != 3:
            assert torch.equal(y1[:, j, :], y2[:, j, :]), f"Unexpected mixing into token {j}"


def test_v1_deterministic_decoding_and_no_weight_mutation(
    v1_bundle: tuple[PhilosopherBrain, PhilosopherTokenizer, dict, dict],
) -> None:
    brain, tok, exam, state = v1_bundle
    before_sd = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    mgr = PhilosopherRSIManager(str(_REPO_ROOT))
    clk_dz, box_dz, snap_s, snap_c = mgr.get_eval_flags(state)

    prompts = [exam["1"][i]["prompt"] for i in range(6)]
    pb, pm = collate_prompts_only(prompts, tok, "cpu")
    with torch.no_grad():
        b1, m1, _, _ = brain(
            pb, pm, clk_dz=clk_dz, box_dz=box_dz, snap_swap=snap_s, snap_clk=snap_c, explore_temp=0.0
        )
        b2, m2, _, _ = brain(
            pb, pm, clk_dz=clk_dz, box_dz=box_dz, snap_swap=snap_s, snap_clk=snap_c, explore_temp=0.0
        )

    for pass_i in range(4):
        assert torch.equal(b1[pass_i], b2[pass_i]), f"Non-deterministic base logits on pass {pass_i}"
        assert torch.equal(m1[pass_i], m2[pass_i]), f"Non-deterministic mod logits on pass {pass_i}"

    # Verify prose_mode determinism as well
    pb_a, pm_a, _, _, _, _ = collate_records(exam["ai_think"][:4], tok, "cpu")
    with torch.no_grad():
        ba1, ma1, _, _ = brain(pb_a, pm_a, explore_temp=0.0, prose_mode=True)
        ba2, ma2, _, _ = brain(pb_a, pm_a, explore_temp=0.0, prose_mode=True)
    assert torch.equal(ba1[-1], ba2[-1]) and torch.equal(ma1[-1], ma2[-1])

    # Verify forward did not mutate any weight/parameter
    after_sd = brain.state_dict()
    for k, prev in before_sd.items():
        assert torch.equal(prev, after_sd[k]), f"Parameter mutated during eval: {k}"


@pytest.mark.parametrize("snap_clk", [False, True])
def test_v1_batched_vs_unbatched_eval_parity(
    v1_bundle: tuple[PhilosopherBrain, PhilosopherTokenizer, dict, dict],
    snap_clk: bool,
) -> None:
    brain, tok, exam, _ = v1_bundle

    # Mix heterogeneous prompt lengths across L1, L2, and L3 in one batch
    mixed_items = exam["1"][:5] + exam["2"][:5] + exam["3"][:5]
    prompts = [it["prompt"] for it in mixed_items]
    pb_batch, pm_batch = collate_prompts_only(prompts, tok, "cpu")

    with torch.no_grad():
        b_batch, m_batch, _, _ = brain(
            pb_batch,
            pm_batch,
            clk_dz=0.05,
            box_dz=0.05,
            snap_swap=False,
            snap_clk=snap_clk,
            explore_temp=0.0,
        )

    pred_b_batch = b_batch[-1].argmax(-1).tolist()
    pred_m_batch = m_batch[-1].argmax(-1).tolist()

    for i, it in enumerate(mixed_items):
        pb1, pm1 = collate_prompts_only([it["prompt"]], tok, "cpu")
        with torch.no_grad():
            b1, m1, _, _ = brain(
                pb1,
                pm1,
                clk_dz=0.05,
                box_dz=0.05,
                snap_swap=False,
                snap_clk=snap_clk,
                explore_temp=0.0,
            )
        p_b1 = b1[-1][0].argmax(-1).tolist()
        p_m1 = m1[-1][0].argmax(-1).tolist()

        th_batch, ans_batch = decode_zones(pred_b_batch[i], pred_m_batch[i], tok)
        th_single, ans_single = decode_zones(p_b1, p_m1, tok)
        assert ans_batch == ans_single, f"Answer mismatch at item {i} (snap_clk={snap_clk})"
        assert th_batch == th_single, f"Think mismatch at item {i} (snap_clk={snap_clk})"
        assert pred_b_batch[i] == p_b1, f"Base token argmax mismatch at item {i}"


def test_v1_baseline_scoreboard_exact_reproduction(
    v1_bundle: tuple[PhilosopherBrain, PhilosopherTokenizer, dict, dict],
) -> None:
    brain, tok, _, state = v1_bundle
    mgr = PhilosopherRSIManager(str(_REPO_ROOT))
    mgr.device = "cpu"

    # 1. Pre-rollback S9/S10 flags (snap_clk_ready=False) reproduce rsi_state.json S10 to 1e-9
    pre_rollback_state = {
        "clk_dz_ready": True,
        "box_dz_ready": True,
        "snap_clk_ready": False,
        "snap_box_ready": False,
    }
    sc_s10 = mgr.evaluate_exam(brain, tok, pre_rollback_state)
    logged_s10 = state["history"][-1]["post_scores"]
    for key in (
        "L1_exact",
        "L1_slot",
        "L2_exact",
        "L2_slot",
        "L3_exact",
        "L3_slot",
        "ai_think_concept_pct",
    ):
        assert sc_s10[key] == pytest.approx(logged_s10[key], abs=1e-9), (
            f"Mismatch on {key}: got {sc_s10[key]} vs logged {logged_s10[key]}"
        )

    # 2. Evaluating with saved rsi_state.json directly (snap_clk_ready=True mutated before S10 rollback)
    sc_saved_flags = mgr.evaluate_exam(brain, tok, state)
    assert sc_saved_flags["L1_exact"] == pytest.approx(40.0, abs=1e-9)
    assert sc_saved_flags["L2_exact"] == pytest.approx(1300.0 / 90.0, abs=1e-9)
    assert sc_saved_flags["L3_exact"] == pytest.approx(400.0 / 90.0, abs=1e-9)
    assert sc_saved_flags["ai_think_concept_pct"] == pytest.approx(
        logged_s10["ai_think_concept_pct"], abs=1e-9
    )

    # 3. Forcing snap_box_ready=True on v1.0 severely degrades accuracy (proving Swap-Box never locked)
    snapped_box_state = dict(state, snap_box_ready=True)
    sc_snap_box = mgr.evaluate_exam(brain, tok, snapped_box_state)
    assert sc_snap_box["L1_exact"] < 15.0, (
        f"Expected v1.0 forced snap_swap=True to collapse L1 (<15%), got {sc_snap_box['L1_exact']}"
    )


def test_sandbox_verifier_determinism_and_fixed_exam_consistency(
    v1_bundle: tuple[PhilosopherBrain, PhilosopherTokenizer, dict, dict],
) -> None:
    _, _, exam, _ = v1_bundle

    for lv in ("1", "2", "3"):
        for idx, it in enumerate(exam[lv]):
            ok_gold, gold = parse_and_verify_prompt(it["prompt"], it["ans"], known_gold=it["ans"])
            assert ok_gold is True, f"L{lv}[{idx}] failed gold verification"
            assert gold == it["ans"].strip().replace(" ", "")

            # For py: and story:, independent execution without known_gold must match exact gold
            if it["domain"] in ("py", "story"):
                ok_indep, gold_indep = parse_and_verify_prompt(it["prompt"], it["ans"], known_gold=None)
                assert ok_indep is True and gold_indep == gold

            # Wrong answers must be rejected
            for wrong in ("99,99,99,99", "", "wrong"):
                ok_bad, _ = parse_and_verify_prompt(it["prompt"], wrong, known_gold=it["ans"])
                assert ok_bad is False, f"L{lv}[{idx}] wrongly accepted {wrong!r}"

    # EvolutionaryChallenger determinism across identical seeds
    c1 = EvolutionaryChallenger(seed=12345)
    c2 = EvolutionaryChallenger(seed=12345)
    for lv in (1, 2, 3):
        it1 = c1.propose_challenge(lv)
        it2 = c2.propose_challenge(lv)
        assert it1 == it2
        ok, gold = parse_and_verify_prompt(it1.prompt, it1.gold_ans, known_gold=it1.gold_ans)
        assert ok is True and gold == it1.gold_ans
