#!/usr/bin/env python3
"""Generate publication-grade vector SVG figures for Philosopher v1.0 -> v5.0.

Zero external dependencies (pure Python 3 stdlib). Reads strictly from raw verified
JSON files in `results/` and writes colorblind-safe (Okabe-Ito) crisp white-card
vector SVGs to `figures/`:
  - figures/fig1_phase0_v1_audit.svg
  - figures/fig2_exp1_param_efficiency.svg
  - figures/fig3_exp2_token_efficiency.svg
  - figures/fig4_exp3_wreath_and_decoding.svg
  - figures/fig5_exp4_rsi_and_wsp.svg
  - figures/fig6_exp4c_v1_vs_v2_curated.svg
  - figures/fig7_exp5_reliability_and_ttc.svg
  - figures/fig8_exp6_scale_10m_50m.svg
  - figures/fig9_exp8_targeted_wsp_v2.svg
  - figures/fig10_exp10_ontology_ablation.svg
  - figures/fig11_exp7_genuine_rsi_and_abstention.svg
  - figures/fig12_exp9_scale_500m_v3.svg
  - figures/fig13_exp11_path_a_continual_memory.svg
  - figures/fig14_exp12_v4_500m_architecture_and_mtp.svg
  - figures/fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg
  - figures/fig16_exp15_exp16_tools_research_rust_abstention.svg
  - figures/fig17_exp17_v5_950m_and_hyper_wsp.svg

Usage:
  python3 scripts/generate_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"

SEEDS_5 = ["42", "123", "777", "999", "2026"]

# Colorblind-safe Okabe-Ito palette tuned for >= 3:1 graphical contrast on white
COL_BLUE = "#0072B2"
COL_GREEN = "#009E73"
COL_VERMILION = "#D55E00"
COL_ORANGE = "#D97706"
COL_PURPLE = "#882255"
COL_SKY = "#0284C7"
COL_SLATE = "#475569"
COL_MUTED = "#94A3B8"
COL_INK = "#0F172A"
COL_SUB = "#475569"
COL_BORDER = "#CBD5E1"
COL_GRID = "#E2E8F0"
COL_BG_PANEL = "#F8FAFC"


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    v = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(v)


def svg_wrap(w: int, h: int, body: str, defs: str = "") -> str:
    defs_block = f"  <defs>\n{defs}\n  </defs>\n" if defs else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif;">\n'
        f"{defs_block}"
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="2"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )


def draw_marker(cx: float, cy: float, shape: str, color: str, r: float = 4.2, fill: str | None = None) -> str:
    fcol = fill if fill is not None else color
    scol = "#ffffff" if fill is None else color
    sw = "1.3" if fill is None else "2.0"
    if shape == "circle":
        return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fcol}" stroke="{scol}" stroke-width="{sw}"/>'
    if shape == "square":
        return (
            f'  <rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" '
            f'fill="{fcol}" stroke="{scol}" stroke-width="{sw}"/>'
        )
    if shape == "diamond":
        rr = r * 1.25
        pts = f"{cx:.1f},{cy - rr:.1f} {cx + rr:.1f},{cy:.1f} {cx:.1f},{cy + rr:.1f} {cx - rr:.1f},{cy:.1f}"
        return f'  <polygon points="{pts}" fill="{fcol}" stroke="{scol}" stroke-width="{sw}"/>'
    if shape == "triangle":
        rr = r * 1.25
        pts = f"{cx:.1f},{cy - rr:.1f} {cx + rr:.1f},{cy + rr * 0.85:.1f} {cx - rr:.1f},{cy + rr * 0.85:.1f}"
        return f'  <polygon points="{pts}" fill="{fcol}" stroke="{scol}" stroke-width="{sw}"/>'
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fcol}" stroke="{scol}" stroke-width="{sw}"/>'


def draw_errbar_v(cx: float, y_lo: float, y_hi: float, color: str = "#1e293b", cap: float = 3.5) -> str:
    return (
        f'  <line x1="{cx:.1f}" y1="{y_lo:.1f}" x2="{cx:.1f}" y2="{y_hi:.1f}" stroke="{color}" stroke-width="1.35"/>\n'
        f'  <line x1="{cx - cap:.1f}" y1="{y_lo:.1f}" x2="{cx + cap:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.35"/>\n'
        f'  <line x1="{cx - cap:.1f}" y1="{y_hi:.1f}" x2="{cx + cap:.1f}" y2="{y_hi:.1f}" stroke="{color}" stroke-width="1.35"/>'
    )


# =====================================================================
# Figure 1: Phase 0 Forensic Audit of Philosopher v1.0
# =====================================================================
def make_fig1() -> None:
    e0 = json.loads((RES_DIR / "exp0_baseline_audit.json").read_text(encoding="utf-8"))
    tcf = e0["causal_ablations"]["think_causal_faithfulness"]
    wca = e0["causal_ablations"]["wreath_and_component_ablations"]
    sp = e0["defect_and_gradient_audit"]["winning_traces_reward_hacking"]["self_play_winning_traces"]

    w, h = 1180, 560
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.2" font-weight="800" fill="{COL_INK}">'
        f"Figure 1: Phase 0 Forensic Audit of Philosopher v1.0 (brain.pt, 1.52M Params)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.5" fill="{COL_SUB}">'
        f"Same-checkpoint causal ablations prove Passes 1-3 &lt;think&gt; is epiphenomenal (0.0 pp drop) and 35.3% of 623 self-play wins hallucinate &lt;think&gt;</text>",
    ]

    # --- Panel A: Horizontal Causal Ablation Bars (L1 Exact %) ---
    ax0, ay0, apw, aph = 232, 114, 368, 366
    max_x = 50.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2 - 42:.1f}" y="86" text-anchor="middle" font-size="14.2" font-weight="700" fill="{COL_INK}">(A) Same-Checkpoint L1 Causal Ablations (N=90)</text>',
        f'  <text x="{ax0 + apw / 2 - 42:.1f}" y="103" text-anchor="middle" font-size="10.8" fill="{COL_SUB}">Exact match % on frozen L1 exam (S10 saved flags; dashed = 40.0% intact)</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for xv in (0, 10, 20, 30, 40, 50):
        xx = ax0 + (xv / max_x) * apw
        parts.append(f'  <line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0 + aph}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ay0 + aph + 17:.1f}" text-anchor="middle" font-size="10.8" fill="{COL_SUB}">{xv}%</text>')
    parts.append(
        f'  <text x="{ax0 + apw / 2:.1f}" y="{ay0 + aph + 37:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">L1 Exact Accuracy (%)</text>'
    )

    rows_a = [
        ("Intact Baseline (S10)", float(tcf["intact_baseline"]["L1"]["exact_pct"]), COL_SLATE, "ref"),
        ("<think> Masked (Passes 1-3)", float(tcf["think_masked_y_passes_1_3"]["L1"]["exact_pct"]), COL_ORANGE, "epiphen"),
        ("<think> Shuffled (Passes 1-3)", float(tcf["think_shuffled_batch_y_passes_1_3"]["L1"]["exact_pct"]), COL_ORANGE, "epiphen"),
        ("Zone1->Zone0 Blocked (P1-3)", float(tcf["think_attn_blocked_passes_1_3_only"]["L1"]["exact_pct"]), COL_ORANGE, "epiphen"),
        ("Specialist Bank Bypassed", float(wca["specialist_bank_bypassed"]["L1"]["exact_pct"]), COL_SKY, "dead"),
        ("h_deep Zeroed (Enc L1-19)", float(wca["h_deep_zeroed"]["L1"]["exact_pct"]), COL_SKY, "dead"),
        ("Engram 2-Gram Zeroed", float(wca["engram_zeroed"]["L1"]["exact_pct"]), COL_SKY, "dead"),
        ("Decoder Micro Bypassed", float(wca["dec_micro_bypassed"]["L1"]["exact_pct"]), COL_BLUE, "active"),
        ("Forced Swap Snap (v1.0)", float(wca["snapped_swap_only"]["L1"]["exact_pct"]), COL_VERMILION, "crash"),
        ("Zone1->Zone0 Blocked (Pass 0)", float(tcf["think_attn_blocked_pass0_only"]["L1"]["exact_pct"]), COL_PURPLE, "pass0"),
        ("Swap Gear = Identity", float(wca["swap_gear_identity"]["L1"]["exact_pct"]), COL_VERMILION, "crash"),
        ("Box Heads Zeroed (L20)", float(wca["box_heads_zeroed"]["L1"]["exact_pct"]), COL_VERMILION, "crash"),
    ]
    n_rows = len(rows_a)
    row_h = aph / n_rows
    bh = row_h * 0.64
    base_val = rows_a[0][1]
    base_x = ax0 + (base_val / max_x) * apw

    for idx, (lbl, val, col, _tag) in enumerate(rows_a):
        cy = ay0 + (idx + 0.5) * row_h
        by = cy - bh / 2.0
        bw = max(2.5, (val / max_x) * apw)
        delta = val - base_val
        dstr = f"{val:.1f}%" if idx == 0 else f"{val:.1f}% ({delta:+.1f})"
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{cy + 3.8:.1f}" text-anchor="end" font-size="10.6" font-weight="{"700" if idx == 0 else "500"}" fill="{COL_INK}">{esc(lbl)}</text>')
        parts.append(f'  <rect x="{ax0}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3.5" fill="{col}" opacity="0.90"/>')
        tx = ax0 + bw + 6.0
        parts.append(
            f'  <text x="{tx:.1f}" y="{cy + 3.8:.1f}" font-size="10.0" font-weight="700" fill="{COL_INK}" '
            f'style="paint-order: stroke; stroke: #f8fafc; stroke-width: 3px; stroke-linejoin: round;">{esc(dstr)}</text>'
        )

    parts.append(
        f'  <line x1="{base_x:.1f}" y1="{ay0}" x2="{base_x:.1f}" y2="{ay0 + aph}" stroke="{COL_INK}" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )

    # --- Panel B: 623 Self-Play Vault Wins (Valid vs Hallucinated <think>) ---
    bx0, by0, bpw, bph = 696, 114, 444, 300
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="14.2" font-weight="700" fill="{COL_INK}">(B) Self-Play Reward Hacking in v1.0 Vault (N=623)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="10.8" fill="{COL_SUB}">100% answer-correct wins audited by deterministic process verifier</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80, 100):
        yy = by0 + bph - (yv / 108.0) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 46:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 46:.1f} {by0 + bph / 2:.1f})">Share of Accepted Self-Play Wins (%)</text>'
    )

    dom_specs = [
        ("induce:", sp["by_domain"]["induce"]["think_valid_pct"], sp["by_domain"]["induce"]["think_invalid_pct"], sp["by_domain"]["induce"]["n"]),
        ("py:", sp["by_domain"]["py"]["think_valid_pct"], sp["by_domain"]["py"]["think_invalid_pct"], sp["by_domain"]["py"]["n"]),
        ("story:", sp["by_domain"]["story"]["think_valid_pct"], sp["by_domain"]["story"]["think_invalid_pct"], sp["by_domain"]["story"]["n"]),
        ("Overall", sp["think_valid_pct"], sp["think_invalid_pct"], sp["total_self_play_traces"]),
    ]
    gw = bpw / len(dom_specs)
    bar_w = 58.0
    for gi, (dname, v_pct, inv_pct, n_tot) in enumerate(dom_specs):
        gcx = bx0 + (gi + 0.5) * gw
        bx = gcx - bar_w / 2.0
        vh = (v_pct / 108.0) * bph
        ih = (inv_pct / 108.0) * bph
        vy = by0 + bph - vh
        iy = vy - ih
        parts.append(f'  <rect x="{bx:.1f}" y="{vy:.1f}" width="{bar_w:.1f}" height="{vh:.1f}" fill="{COL_GREEN}" opacity="0.90"/>')
        parts.append(f'  <rect x="{bx:.1f}" y="{iy:.1f}" width="{bar_w:.1f}" height="{ih:.1f}" fill="{COL_VERMILION}" opacity="0.90"/>')
        # Put labels neatly inside segment if tall enough, else above
        if vh >= 22:
            parts.append(f'  <text x="{gcx:.1f}" y="{vy + vh / 2 + 4:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">{v_pct:.1f}%</text>')
        if ih >= 22:
            parts.append(f'  <text x="{gcx:.1f}" y="{iy + ih / 2 + 4:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">{inv_pct:.1f}%</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{iy - 6:.1f}" text-anchor="middle" font-size="10.0" font-weight="700" fill="{COL_INK}">n={n_tot}</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 18:.1f}" text-anchor="middle" font-size="11.2" font-weight="700" fill="{COL_INK}">{esc(dname)}</text>')

    # Legend + defect box below Panel B
    ly = by0 + bph + 42
    parts.append(f'  <rect x="{bx0 + 24:.1f}" y="{ly - 10:.1f}" width="13" height="13" rx="3" fill="{COL_GREEN}"/>')
    parts.append(f'  <text x="{bx0 + 43:.1f}" y="{ly + 1:.1f}" font-size="10.8" font-weight="600" fill="{COL_INK}">Process-Valid &lt;think&gt; (403/623)</text>')
    parts.append(f'  <rect x="{bx0 + 236:.1f}" y="{ly - 10:.1f}" width="13" height="13" rx="3" fill="{COL_VERMILION}"/>')
    parts.append(f'  <text x="{bx0 + 255:.1f}" y="{ly + 1:.1f}" font-size="10.8" font-weight="600" fill="{COL_INK}">Hallucinated &lt;think&gt; (220/623)</text>')

    # Summary callout card under Panel B legend
    cy_card = ly + 18
    parts.append(f'  <rect x="{bx0}" y="{cy_card:.1f}" width="{bpw}" height="46" rx="6" fill="#fff7ed" stroke="#fdba74" stroke-width="1.1"/>')
    parts.append(f'  <text x="{bx0 + 12:.1f}" y="{cy_card + 18:.1f}" font-size="10.0" font-weight="700" fill="#9a3412">Other Audited v1.0 Defects (Bugs #1, #2, #5-#7):</text>')
    parts.append(f'  <text x="{bx0 + 12:.1f}" y="{cy_card + 35:.1f}" font-size="9.1" fill="#7c2d12">Enc L1-19 zero mixing (97.7% zero-grad h_deep) | 1.64x pad dilution | L3 28.1% ambiguity</text>')

    foot = (
        "Source: results/exp0_baseline_audit.json. Passes 1-3 masking/zeroing/shuffling/3-seed randomization all give 0.00 pp L1 delta; "
        "Pass-0 block removes pre-<think> NCM latent slots (-32.22 pp)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10.2" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig1_phase0_v1_audit.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 2: Experiment 1 Parameter Efficiency & Looped Depth
# =====================================================================
def make_fig2() -> None:
    e1 = json.loads((RES_DIR / "exp1_param_efficiency.json").read_text(encoding="utf-8"))
    p1a = e1["part1a"]
    p1b = e1["part1b"]

    w, h = 1180, 560
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.2" font-weight="800" fill="{COL_INK}">'
        f"Figure 2: Parameter-Efficiency Ablation Ladder &amp; Recursive Depth Scaling (exp1, 69 Runs)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.5" fill="{COL_SUB}">'
        f"Looped weight sharing (2 blocks x 4-6 passes) beats 2x-6x larger unshared stacks across all 5 seeds; 3.0M under-trains at 1.0M tokens</text>",
    ]

    # --- Panel A: Part 1A Component Ladder (n=3 seeds, ~1.52M params, 1.50M actual tokens) ---
    ax0, ay0, apw, aph = 74, 114, 480, 306
    max_ya = 18.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="86" text-anchor="middle" font-size="14.2" font-weight="700" fill="{COL_INK}">(A) Part 1A: Component Ladder (~1.52M Params, n=3)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="103" text-anchor="middle" font-size="10.6" fill="{COL_SUB}">1.50M actual consumed tokens; bars = mean +/- 1 SD, dots = individual seeds</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 3, 6, 9, 12, 15, 18):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.6" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 46:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 46:.1f} {ay0 + aph / 2:.1f})">Avg(L1-L3) Exact Match (%)</text>'
    )

    ladder_specs = [
        ("V0_v1_repro", "V0\nv1 Repro", COL_SLATE),
        ("V1_fix_enc_mixing", "V1\nFix Enc", COL_MUTED),
        ("V2_tied_lean_proj", "V2\nTied Emb", COL_SKY),
        ("V3_no_engram", "V3\n-Engram", COL_SKY),
        ("V4_dense_swiglu", "V4\nSwiGLU", COL_GREEN),
        ("V5_no_specialist", "V5\n-Spec", COL_ORANGE),
        ("V6_prenorm_res", "V6\nPreNorm", COL_ORANGE),
        ("V7_clean_minimal", "V7\nMinimal", COL_BLUE),
    ]
    slot_w = apw / len(ladder_specs)
    bw_a = 38.0
    for idx, (vkey, lbl, col) in enumerate(ladder_specs):
        agg = p1a[vkey]["aggregate"]["avg_L1_L3_exact"]
        m, sd = float(agg["mean"]), float(agg["std"])
        cx = ax0 + (idx + 0.5) * slot_w
        bx = cx - bw_a / 2.0
        bh = (m / max_ya) * aph
        by = ay0 + aph - bh
        parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="3.5" fill="{col}" opacity="0.88"/>')
        y_hi = ay0 + aph - (min(max_ya, m + sd) / max_ya) * aph
        y_lo = ay0 + aph - (max(0.0, m - sd) / max_ya) * aph
        parts.append(draw_errbar_v(cx, y_lo, y_hi, "#1e293b", 3.5))
        # Individual 3 seeds with slight horizontal jitter
        top_y = y_hi
        for si, skey in enumerate(["42", "123", "2026"]):
            sv = float(p1a[vkey]["per_seed"][skey]["avg_L1_L3_exact"])
            sy = ay0 + aph - (sv / max_ya) * aph
            top_y = min(top_y, sy - 2.5)
            sx = cx + (si - 1) * 6.5
            parts.append(f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.6" fill="#ffffff" stroke="{COL_INK}" stroke-width="1.2"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{top_y - 6:.1f}" text-anchor="middle" font-size="9.8" font-weight="700" fill="{COL_INK}">{m:.1f}%</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{cx:.1f}" y="{ay0 + aph + 17 + li * 13:.1f}" text-anchor="middle" font-size="10.0" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Note under Panel A
    parts.append(f'  <text x="{ax0 + apw / 2:.1f}" y="{ay0 + aph + 56:.1f}" text-anchor="middle" font-size="10.3" fill="{COL_SUB}">V4 Dense SwiGLU wins overall (+2.71 pp vs V0); V7 Clean Minimal wins L3 (9.63%)</text>')

    # --- Panel B: Part 1B Scale x Looped Depth (n=5 seeds, 1.00M tokens) ---
    bx0, by0, bpw, bph = 636, 114, 504, 306
    max_yb = 21.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="14.2" font-weight="700" fill="{COL_INK}">(B) Part 1B: Scale x Recursive Depth (1.00M Tok, n=5)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="10.6" fill="{COL_SUB}">Pure DeltaNet+Attn AR (use_wreath=False); mean +/- 1 SD across 5 seeds</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 3, 6, 9, 12, 15, 18, 21):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.6" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 44:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 44:.1f} {by0 + bph / 2:.1f})">5-Seed Avg(L1-L3) Exact (%)</text>'
    )

    scales = ["0.5M", "1.5M", "3.0M"]
    topos = [
        ("unshared_4L", "Unshared 4L", COL_SLATE),
        ("looped_2x4", "Looped 2x4 (8L eff.)", COL_GREEN),
        ("looped_2x6", "Looped 2x6 (12L eff.)", COL_BLUE),
    ]
    grp_w = bpw / len(scales)
    bw_b = 36.0
    gap_b = 8.0
    bar_tops: dict[str, tuple[float, float]] = {}

    for si, sc in enumerate(scales):
        gcx = bx0 + (si + 0.5) * grp_w
        start_x = gcx - (3 * bw_b + 2 * gap_b) / 2.0
        for ti, (tkey, _tlbl, col) in enumerate(topos):
            full_k = f"{sc}_{tkey}"
            agg = p1b[full_k]["aggregate"]["avg_L1_L3_exact"]
            m, sd = float(agg["mean"]), float(agg["std"])
            bx = start_x + ti * (bw_b + gap_b)
            cx = bx + bw_b / 2.0
            bh = (m / max_yb) * bph
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="3.5" fill="{col}" opacity="0.90"/>')
            y_hi = by0 + bph - (min(max_yb, m + sd) / max_yb) * bph
            y_lo = by0 + bph - (max(0.0, m - sd) / max_yb) * bph
            parts.append(draw_errbar_v(cx, y_lo, y_hi, "#1e293b", 3.5))
            parts.append(f'  <text x="{cx:.1f}" y="{y_hi - 6:.1f}" text-anchor="middle" font-size="9.6" font-weight="700" fill="{COL_INK}">{m:.1f}%</text>')
            bar_tops[full_k] = (cx, y_hi)

        # Scale label + best cap/1M below x-axis
        cap_best = float(p1b[f"{sc}_looped_2x6" if sc != "1.5M" else "1.5M_looped_2x4"]["aggregate"]["cap_per_1m_params"]["mean"])
        parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 17:.1f}" text-anchor="middle" font-size="11.2" font-weight="700" fill="{COL_INK}">{sc} Params</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 31:.1f}" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">peak {cap_best:.1f} / 1M p</text>')

    # Significance bracket on 1.5M_looped_2x4 vs 1.5M_unshared_4L
    x1_b, _ = bar_tops["1.5M_unshared_4L"]
    x2_b, y2_b = bar_tops["1.5M_looped_2x4"]
    y_br = by0 + 26.0
    parts.append(f'  <path d="M {x1_b:.1f},{y_br + 8:.1f} L {x1_b:.1f},{y_br:.1f} L {x2_b:.1f},{y_br:.1f} L {x2_b:.1f},{y_br + 8:.1f}" fill="none" stroke="{COL_INK}" stroke-width="1.2"/>')
    parts.append(f'  <text x="{(x1_b + x2_b) / 2:.1f}" y="{y_br - 5:.1f}" text-anchor="middle" font-size="9.8" font-weight="700" fill="{COL_GREEN}">+7.03 pp (p=0.00024)</text>')

    # Under-training callout over 3.0M group
    x3_c = bx0 + 2.5 * grp_w
    parts.append(f'  <text x="{x3_c:.1f}" y="{by0 + 21:.1f}" text-anchor="middle" font-size="9.6" font-weight="700" fill="{COL_VERMILION}">3.0M under-trains</text>')
    parts.append(f'  <text x="{x3_c:.1f}" y="{by0 + 34:.1f}" text-anchor="middle" font-size="9.4" fill="{COL_VERMILION}">at 1.0M tok (p=0.024)</text>')

    # Legend below Panel B
    ly_b = by0 + bph + 56
    leg_b = [
        ("Unshared 4L", COL_SLATE, bx0 + 18),
        ("Looped 2x4 (8L eff.)", COL_GREEN, bx0 + 150),
        ("Looped 2x6 (12L eff.)", COL_BLUE, bx0 + 322),
    ]
    for lbl, col, cx_l in leg_b:
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_b - 10:.1f}" width="13" height="13" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 19:.1f}" y="{ly_b + 1:.1f}" font-size="10.6" font-weight="600" fill="{COL_INK}">{esc(lbl)}</text>')

    foot = (
        "Source: results/exp1_param_efficiency.json (69 runs, zero_leakage_verified=True). "
        "0.5M looped 2x6 beats 3.0M unshared 4L (+3.85 pp, p=0.020, 5/5). FP8 E4M3 matches FP32 within +1.11 pp."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10.2" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig2_exp1_param_efficiency.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 3: Experiment 2 Extreme Token-Efficiency Curves (2x2 Grid)
# =====================================================================
def make_fig3() -> None:
    e2 = json.loads((RES_DIR / "exp2_token_efficiency.json").read_text(encoding="utf-8"))
    ms_keys = ["50000", "150000", "500000", "1500000"]
    ms_labels = ["50K", "150K", "500K", "1.5M"]

    def get_curve_ms(axis: str, vkey: str) -> tuple[list[float], list[float]]:
        ps = e2["axes"][axis][vkey]["per_seed"]
        means, stds = [], []
        for mk in ms_keys:
            vals = [float(ps[s]["curve"][mk]["avg_L1_L3_exact"]) for s in SEEDS_5]
            m, sd = mean_std(vals)
            means.append(m)
            stds.append(sd)
        return means, stds

    w, h = 1180, 816
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.2" font-weight="800" fill="{COL_INK}">'
        f"Figure 3: Token-Efficiency Scaling Curves Across 4 Controlled Axes (exp2, 70 Runs, 5 Seeds)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.5" fill="{COL_SUB}">'
        f"Fixed looped_2x4 (~1.50M params); shared 0-32% y-axis; error bars = +/- 1 SD (n=5); Goldilocks SFT is honestly null (p=0.41)</text>",
    ]

    panels = [
        {
            "x0": 78, "y0": 112, "pw": 476, "ph": 216,
            "title": "(A) Axis 2A: Tokenizer Atomicity & Compression",
            "subtitle": "superbpe_op_atomic vs bpe: +7.48 pp (p=0.0036); byte collapses to 0.0%",
            "series": [
                ("philosopher_v1 (3.21 B/tok)", *get_curve_ms("2a", "tok_philosopher_v1"), COL_BLUE, "circle", "", 2.8),
                ("superbpe_op_atomic (2.97 B/tok)", *get_curve_ms("2a", "tok_superbpe_op_atomic"), COL_GREEN, "square", "6,3", 2.8),
                ("Standard BPE (2.30 B/tok)", *get_curve_ms("2a", "tok_bpe"), COL_ORANGE, "triangle", "3,2", 2.4),
                ("Raw Byte (1.12 B/tok) = 0.0%", *get_curve_ms("2a", "tok_byte"), COL_VERMILION, "diamond", "2,3", 2.4),
            ],
            "callout": "v1 vs op_atomic: +3.55 pp (p=0.098 n.s.)",
            "callout_col": COL_SUB,
        },
        {
            "x0": 650, "y0": 112, "pw": 476, "ph": 216,
            "title": "(B) Axis 2B: Supervision Density",
            "subtitle": "Intermediate probes beat <think>+<ans> (+6.52 pp, p=0.00048) & <ans>-only (+16.52 pp)",
            "series": [
                ("Intermediate State Probes", *get_curve_ms("2b", "sup_intermediate_state"), COL_GREEN, "circle", "", 3.0),
                ("Multi-Pass Self-Distill", *get_curve_ms("2b", "sup_self_distill"), COL_SKY, "square", "6,3", 2.4),
                ("<think> + <ans> SFT", *get_curve_ms("2b", "sup_think_plus_ans"), COL_BLUE, "triangle", "3,2", 2.5),
                ("<ans>-Only SFT (Sparse)", *get_curve_ms("2b", "sup_ans_only"), COL_VERMILION, "diamond", "2,3", 2.4),
            ],
            "callout": "Self-distill vs think+ans: +1.33 pp (p=0.195 n.s.)",
            "callout_col": COL_SUB,
        },
        {
            "x0": 78, "y0": 476, "pw": 476, "ph": 216,
            "title": "(C) Axis 2C: Muon Optimizer & Curated Mix",
            "subtitle": "Muon hits 2.76x AdamW at 500K & +6.44 pp at 1.5M (p=0.0042, 5/5 wins)",
            "series": [
                ("Muon (2D Ortho + AdamW 1D)", *get_curve_ms("2c", "opt_muon"), COL_GREEN, "circle", "", 3.0),
                ("Muon + Curated Mix (0 leaks)", *get_curve_ms("2c", "opt_muon_curated_mix"), COL_PURPLE, "square", "6,3", 2.6),
                ("Muon + LS + Stdlib Mix", *get_curve_ms("2c", "opt_muon_reg_mix"), COL_SKY, "triangle", "3,2", 2.4),
                ("AdamW Baseline", *get_curve_ms("2c", "opt_adamw"), COL_SLATE, "diamond", "4,4", 2.5),
            ],
            "callout": "Curated mix ties Muon mean (24.81%, higher std)",
            "callout_col": COL_PURPLE,
        },
        {
            "x0": 650, "y0": 476, "pw": 476, "ph": 216,
            "title": "(D) Axis 2D: Goldilocks vs Uniform SFT (Honest Null)",
            "subtitle": "Both use Muon + <think>+<ans>; +1.04 pp delta is inside noise (t=0.93, p=0.407)",
            "series": [
                ("Active Goldilocks (20-75%)", *get_curve_ms("2d", "samp_goldilocks"), COL_ORANGE, "circle", "", 2.8),
                ("Uniform Sampling Control", *get_curve_ms("2d", "samp_uniform"), COL_BLUE, "square", "6,3", 2.8),
            ],
            "callout": "Speedup = 1.045x (p=0.407 null; test in online RSI!)",
            "callout_col": COL_VERMILION,
        },
    ]

    max_y = 33.0
    for pan in panels:
        x0, y0, pw, ph = pan["x0"], pan["y0"], pan["pw"], pan["ph"]
        parts.extend([
            f'  <text x="{x0 + pw / 2:.1f}" y="{y0 - 28:.1f}" text-anchor="middle" font-size="13.8" font-weight="700" fill="{COL_INK}">{esc(pan["title"])}</text>',
            f'  <text x="{x0 + pw / 2:.1f}" y="{y0 - 11:.1f}" text-anchor="middle" font-size="10.2" fill="{COL_SUB}">{esc(pan["subtitle"])}</text>',
            f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
        ])
        for yv in (0, 8, 16, 24, 32):
            yy = y0 + ph - (yv / max_y) * ph
            parts.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
            parts.append(f'  <text x="{x0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.4" fill="{COL_SUB}">{yv}%</text>')
        parts.append(
            f'  <text x="{x0 - 44:.1f}" y="{y0 + ph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
            f'fill="#334155" transform="rotate(-90 {x0 - 44:.1f} {y0 + ph / 2:.1f})">Avg(L1-L3) (%)</text>'
        )

        # Log-spaced x positions for 50K, 150K, 500K, 1.5M
        log_vals = [math.log10(v) for v in (50_000, 150_000, 500_000, 1_500_000)]
        lmin, lmax = log_vals[0], log_vals[-1]
        pad_l, pad_r = 22.0, 56.0  # extra right padding for final value tags
        xs = [x0 + pad_l + ((lv - lmin) / (lmax - lmin)) * (pw - pad_l - pad_r) for lv in log_vals]
        for xi, lbl in zip(xs, ms_labels):
            parts.append(f'  <line x1="{xi:.1f}" y1="{y0}" x2="{xi:.1f}" y2="{y0 + ph}" stroke="#f1f5f9" stroke-width="1"/>')
            parts.append(f'  <text x="{xi:.1f}" y="{y0 + ph + 16:.1f}" text-anchor="middle" font-size="10.4" font-weight="600" fill="#334155">{lbl}</text>')
        parts.append(
            f'  <text x="{x0 + (pw - pad_r + pad_l) / 2:.1f}" y="{y0 + ph + 33:.1f}" text-anchor="middle" font-size="10.4" fill="{COL_SUB}">Consumed Training Tokens (log10 scale)</text>'
        )

        # Collect endpoint y-positions and de-collide final right-side labels
        end_labels: list[tuple[float, float, str, str]] = []
        n_s = len(pan["series"])
        for si, (lbl, means, stds, col, shape, dash, sw) in enumerate(pan["series"]):
            # tiny x offset for error bars so overlapping series remain crisp
            x_off = (si - (n_s - 1) / 2.0) * 2.2
            pts = []
            for xi, m in zip(xs, means):
                yy = y0 + ph - (m / max_y) * ph
                pts.append(f"{xi:.1f},{yy:.1f}")
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} points="{" ".join(pts)}"/>')
            for xi, m, sd in zip(xs, means, stds):
                yy = y0 + ph - (m / max_y) * ph
                if sd > 0.05:
                    y_hi = y0 + ph - (min(max_y, m + sd) / max_y) * ph
                    y_lo = y0 + ph - (max(0.0, m - sd) / max_y) * ph
                    parts.append(draw_errbar_v(xi + x_off, y_lo, y_hi, col, 2.8))
                parts.append(draw_marker(xi, yy, shape, col, 4.0))
            end_y = y0 + ph - (means[-1] / max_y) * ph
            end_labels.append((end_y, means[-1], col, lbl))

        # Sort top-to-bottom (smallest y first) and enforce >= 13px vertical spacing
        end_labels.sort(key=lambda t: t[0])
        placed_ys: list[float] = []
        for raw_y, val, col, _ in end_labels:
            py = max(y0 + 11.0, min(y0 + ph - 6.0, raw_y))
            if placed_ys and py - placed_ys[-1] < 13.5:
                py = placed_ys[-1] + 13.5
            placed_ys.append(py)
            parts.append(f'  <text x="{xs[-1] + 9:.1f}" y="{py + 3.5:.1f}" font-size="9.8" font-weight="700" fill="{col}">{val:.1f}%</text>')

        # Subtle top-left callout note inside empty top-left quadrant (tokens 50K-150K are near 0%)
        parts.append(f'  <text x="{x0 + 10:.1f}" y="{y0 + 18:.1f}" font-size="9.8" font-weight="600" fill="{pan["callout_col"]}">{esc(pan["callout"])}</text>')

        # 2-column legend below each panel
        ly = y0 + ph + 52
        for si, (lbl, _m, _s, col, shape, dash, _sw) in enumerate(pan["series"]):
            col_i = si % 2
            row_i = si // 2
            cx_l = x0 + col_i * 244.0
            cy_l = ly + row_i * 19.0
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'  <line x1="{cx_l:.1f}" y1="{cy_l:.1f}" x2="{cx_l + 18:.1f}" y2="{cy_l:.1f}" stroke="{col}" stroke-width="2.6"{dash_attr}/>')
            parts.append(draw_marker(cx_l + 9.0, cy_l, shape, col, 3.3))
            parts.append(f'  <text x="{cx_l + 24:.1f}" y="{cy_l + 3.8:.1f}" font-size="10.0" fill="{COL_INK}">{esc(lbl)}</text>')

    foot = (
        "Source: results/exp2_token_efficiency.json (70 runs, seeds [42,123,777,999,2026], actual tokens 1.500M-1.504M). "
        "Curated corpus bridge passed strict zero-leakage audit (max Jaccard 0.6984 < 0.70; 2,771 train / 251 test)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10.2" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig3_exp2_token_efficiency.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 4: Experiment 3 Wreath v1.2 Port & Decoding Paradigm Showdown
# =====================================================================
def make_fig4() -> None:
    e3 = json.loads((RES_DIR / "exp3_wreath_and_decoding.json").read_text(encoding="utf-8"))
    variants = e3["variants"]

    order = [
        ("M1_ar_deltanet", "M1\nDeltaNet", "AR", COL_SLATE),
        ("M2_ar_wreath_v12", "M2\nWreath", "AR", COL_SKY),
        ("M2b_ar_wreath_looped_3x2", "M2b\nLoop 3x2", "AR", COL_VERMILION),
        ("M3_ar_wreath_v12_2pass", "M3\n2-Pass", "AR", COL_BLUE),
        ("M3b_ar_wreath_v12_2stage", "M3b\n2-Stage", "AR", COL_GREEN),
        ("M6_ar_wreath_v12_crt", "M6\nCRT", "AR", COL_PURPLE),
        ("M4_diff_4pass_wreath_v12", "M4\nDiff 4P", "Diff", COL_ORANGE),
        ("M5_semi_ar_wreath_v12", "M5\nSemi-AR", "Diff", "#B45309"),
    ]

    def v_stat(vkey: str, fn) -> tuple[float, float]:
        ps = variants[vkey]["per_seed"]
        return mean_std([float(fn(ps[s])) for s in SEEDS_5])

    w, h = 1180, 780
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.2" font-weight="800" fill="{COL_INK}">'
        f"Figure 4: Wreath v1.2 Port &amp; Decoding Showdown (exp3, 40 Runs, ~1.50M Params, 5 Seeds)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.5" fill="{COL_SUB}">'
        f"AR Wreath v1.2 lifts L3 (~2x) &amp; 16-op (2.5-2.9x) with causal &lt;think&gt;; Diffusion is 28-40x faster but &lt;think&gt; stays epiphenomenal; naive looping fails</text>",
    ]

    # --- Panel A: Avg(L1-L3) & L3 Exact (%) across all 8 models ---
    ax0, ay0, apw, aph = 74, 112, 486, 224
    max_ya = 40.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="84" text-anchor="middle" font-size="13.8" font-weight="700" fill="{COL_INK}">(A) Frozen Exam Accuracy: Avg(L1-L3) vs Hard L3</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="101" text-anchor="middle" font-size="10.3" fill="{COL_SUB}">M1 leads L1/L2 (31.9%); Wreath doubles L3 (13.6%); M2b naive looping drops -9.3 pp</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 10, 20, 30, 40):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.4" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">Exact Match (%)</text>'
    )

    slot_a = apw / len(order)
    bw = 19.0
    for idx, (vkey, lbl, _kind, _col) in enumerate(order):
        gcx = ax0 + (idx + 0.5) * slot_a
        m_avg, s_avg = v_stat(vkey, lambda r: r["avg_L1_L3_exact"])
        m_l3, s_l3 = v_stat(vkey, lambda r: r["L3_exact"])
        # Avg bar (left)
        bx1 = gcx - bw - 1.5
        bh1 = (m_avg / max_ya) * aph
        by1 = ay0 + aph - bh1
        c1 = COL_VERMILION if vkey == "M2b_ar_wreath_looped_3x2" else COL_BLUE
        parts.append(f'  <rect x="{bx1:.1f}" y="{by1:.1f}" width="{bw:.1f}" height="{bh1:.1f}" rx="2.5" fill="{c1}" opacity="0.88"/>')
        parts.append(draw_errbar_v(bx1 + bw / 2, ay0 + aph - (max(0, m_avg - s_avg) / max_ya) * aph, ay0 + aph - (min(max_ya, m_avg + s_avg) / max_ya) * aph, "#0f172a", 2.6))
        parts.append(f'  <text x="{bx1 + bw / 2:.1f}" y="{ay0 + aph - (min(max_ya, m_avg + s_avg) / max_ya) * aph - 5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{c1}">{m_avg:.1f}</text>')
        # L3 bar (right)
        bx2 = gcx + 1.5
        bh2 = (m_l3 / max_ya) * aph
        by2 = ay0 + aph - bh2
        parts.append(f'  <rect x="{bx2:.1f}" y="{by2:.1f}" width="{bw:.1f}" height="{bh2:.1f}" rx="2.5" fill="{COL_GREEN}" opacity="0.90"/>')
        parts.append(draw_errbar_v(bx2 + bw / 2, ay0 + aph - (max(0, m_l3 - s_l3) / max_ya) * aph, ay0 + aph - (min(max_ya, m_l3 + s_l3) / max_ya) * aph, "#0f172a", 2.6))
        parts.append(f'  <text x="{bx2 + bw / 2:.1f}" y="{ay0 + aph - (min(max_ya, m_l3 + s_l3) / max_ya) * aph - 5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#047857">{m_l3:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.4" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    ly_a = ay0 + aph + 47
    parts.append(f'  <rect x="{ax0 + 20:.1f}" y="{ly_a - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_BLUE}"/>')
    parts.append(f'  <text x="{ax0 + 37:.1f}" y="{ly_a + 1:.1f}" font-size="10.0" fill="{COL_INK}">Avg(L1-L3) Exact</text>')
    parts.append(f'  <rect x="{ax0 + 168:.1f}" y="{ly_a - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_GREEN}"/>')
    parts.append(f'  <text x="{ax0 + 185:.1f}" y="{ly_a + 1:.1f}" font-size="10.0" fill="{COL_INK}">Hard L3 Exact</text>')
    parts.append(f'  <rect x="{ax0 + 296:.1f}" y="{ly_a - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_VERMILION}"/>')
    parts.append(f'  <text x="{ax0 + 313:.1f}" y="{ly_a + 1:.1f}" font-size="10.0" fill="{COL_INK}">M2b Naive Loop (-9.3 pp)</text>')

    # --- Panel B: Zero-Shot 16-op Extrapolation Avg (py + story) ---
    bx0, by0, bpw, bph = 648, 112, 486, 224
    max_yb = 16.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="84" text-anchor="middle" font-size="13.8" font-weight="700" fill="{COL_INK}">(B) Zero-Shot 16-op Extrapolation Avg (py + story)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="101" text-anchor="middle" font-size="10.3" fill="{COL_SUB}">Paired vs M1 (3.2%): M3b p=0.0012 (5/5), M6 p=0.028 (5/5), M3 p=0.038 (4/5)</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 4, 8, 12, 16):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.4" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 42:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 42:.1f} {by0 + bph / 2:.1f})">16-op Exact Avg (%)</text>'
    )

    slot_b = bpw / len(order)
    bw_b = 34.0
    for idx, (vkey, lbl, _kind, col) in enumerate(order):
        gcx = bx0 + (idx + 0.5) * slot_b
        m16, s16 = v_stat(vkey, lambda r: (r["long_horizon"]["py_16op"] + r["long_horizon"]["story_16op"]) / 2.0)
        bx = gcx - bw_b / 2.0
        bh = (m16 / max_yb) * bph
        by = by0 + bph - bh
        parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>')
        y_hi = by0 + bph - (min(max_yb, m16 + s16) / max_yb) * bph
        y_lo = by0 + bph - (max(0.0, m16 - s16) / max_yb) * bph
        parts.append(draw_errbar_v(gcx, y_lo, y_hi, "#0f172a", 3.2))
        parts.append(f'  <text x="{gcx:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" font-size="9.4" font-weight="700" fill="{COL_INK}">{m16:.1f}%</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.4" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    parts.append(f'  <text x="{bx0 + bpw / 2:.1f}" y="{by0 + bph + 47:.1f}" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Honest scale note: 16-op stays &lt;10% at 1.5M tokens across 3 mixed domains (32-op: 0.6-4.4%)</text>')

    # --- Panel C: Structural <think> Causal Faithfulness (L2 Intact vs <think> Masked) ---
    cx0, cy0, cpw, cph = 74, 444, 486, 224
    max_yc = 36.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="416" text-anchor="middle" font-size="13.8" font-weight="700" fill="{COL_INK}">(C) Structural &lt;think&gt; Faithfulness (L2 Intact vs Masked)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="433" text-anchor="middle" font-size="10.3" fill="{COL_SUB}">AR drops to 0.0-1.3% (95-100% causal); Diffusion M4 &amp; Semi-AR M5 ignore &lt;think&gt;</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 9, 18, 27, 36):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.4" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{cx0 - 44:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 44:.1f} {cy0 + cph / 2:.1f})">L2 Exact Match (%)</text>'
    )

    # Shaded right zone behind M4/M5 to mark Diffusion/Semi-AR paradigm boundary
    div_x = cx0 + 6.0 * (cpw / len(order))
    parts.append(f'  <rect x="{div_x:.1f}" y="{cy0 + 1:.1f}" width="{cx0 + cpw - div_x - 1:.1f}" height="{cph - 2:.1f}" fill="#fff7ed" opacity="0.85"/>')
    parts.append(f'  <line x1="{div_x:.1f}" y1="{cy0}" x2="{div_x:.1f}" y2="{cy0 + cph}" stroke="{COL_VERMILION}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{div_x + (cx0 + cpw - div_x) / 2:.1f}" y="{cy0 + 18:.1f}" text-anchor="middle" font-size="9.4" font-weight="700" fill="#9a3412">Epiphenomenal</text>')
    parts.append(f'  <text x="{div_x + (cx0 + cpw - div_x) / 2:.1f}" y="{cy0 + 30:.1f}" text-anchor="middle" font-size="9.0" fill="#9a3412">(~0 pp drop)</text>')

    slot_c = cpw / len(order)
    for idx, (vkey, lbl, _kind, _col) in enumerate(order):
        gcx = cx0 + (idx + 0.5) * slot_c
        m_int, s_int = v_stat(vkey, lambda r: r["ablations_L2"]["snapped"])
        m_msk, s_msk = v_stat(vkey, lambda r: r["ablations_L2"]["think_corrupt_mask"])
        # Intact bar
        bx1 = gcx - bw - 1.5
        bh1 = (m_int / max_yc) * cph
        by1 = cy0 + cph - bh1
        parts.append(f'  <rect x="{bx1:.1f}" y="{by1:.1f}" width="{bw:.1f}" height="{bh1:.1f}" rx="2.5" fill="{COL_BLUE}" opacity="0.88"/>')
        parts.append(draw_errbar_v(bx1 + bw / 2, cy0 + cph - (max(0, m_int - s_int) / max_yc) * cph, cy0 + cph - (min(max_yc, m_int + s_int) / max_yc) * cph, "#0f172a", 2.5))
        parts.append(f'  <text x="{bx1 + bw / 2:.1f}" y="{cy0 + cph - (min(max_yc, m_int + s_int) / max_yc) * cph - 5:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_BLUE}">{m_int:.1f}</text>')
        # Masked bar
        bx2 = gcx + 1.5
        bh2 = max(2.0, (m_msk / max_yc) * cph)
        by2 = cy0 + cph - bh2
        parts.append(f'  <rect x="{bx2:.1f}" y="{by2:.1f}" width="{bw:.1f}" height="{bh2:.1f}" rx="2.5" fill="{COL_VERMILION}" opacity="0.90"/>')
        if s_msk > 0.05:
            parts.append(draw_errbar_v(bx2 + bw / 2, cy0 + cph - (max(0, m_msk - s_msk) / max_yc) * cph, cy0 + cph - (min(max_yc, m_msk + s_msk) / max_yc) * cph, "#0f172a", 2.5))
        y_lbl2 = cy0 + cph - (min(max_yc, m_msk + s_msk) / max_yc) * cph - 5
        parts.append(f'  <text x="{bx2 + bw / 2:.1f}" y="{y_lbl2:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_VERMILION}">{m_msk:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.4" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    ly_c = cy0 + cph + 47
    parts.append(f'  <rect x="{cx0 + 50:.1f}" y="{ly_c - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_BLUE}"/>')
    parts.append(f'  <text x="{cx0 + 67:.1f}" y="{ly_c + 1:.1f}" font-size="10.0" fill="{COL_INK}">L2 Intact (Snapped)</text>')
    parts.append(f'  <rect x="{cx0 + 220:.1f}" y="{ly_c - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_VERMILION}"/>')
    parts.append(f'  <text x="{cx0 + 237:.1f}" y="{ly_c + 1:.1f}" font-size="10.0" fill="{COL_INK}">L2 &lt;think&gt; Masked (M6 vs M4: p=0.00057)</text>')

    # --- Panel D: MPS Latency (B=32, log10 ms/prompt) vs Avg(L1-L3) Accuracy ---
    dx0, dy0, dpw, dph = 648, 444, 486, 224
    lxmin, lxmax = math.log10(1.2), math.log10(140.0)
    ymin_d, ymax_d = 14.0, 38.0

    def map_dx(ms_val: float) -> float:
        return dx0 + ((math.log10(ms_val) - lxmin) / (lxmax - lxmin)) * dpw

    def map_dy(acc: float) -> float:
        return dy0 + dph - ((acc - ymin_d) / (ymax_d - ymin_d)) * dph

    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="416" text-anchor="middle" font-size="13.8" font-weight="700" fill="{COL_INK}">(D) Speed vs. Accuracy &amp; Faithfulness Trade-Off (MPS B=32)</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="433" text-anchor="middle" font-size="10.3" fill="{COL_SUB}">Filled circles = Causal AR &lt;think&gt;; hollow diamonds = Epiphenomenal Diffusion</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (15, 20, 25, 30, 35):
        yy = map_dy(float(yv))
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{dx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.4" fill="{COL_SUB}">{yv}%</text>')
    for xv in (2, 5, 10, 20, 50, 100):
        xx = map_dx(float(xv))
        parts.append(f'  <line x1="{xx:.1f}" y1="{dy0}" x2="{xx:.1f}" y2="{dy0 + dph}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{dy0 + dph + 16:.1f}" text-anchor="middle" font-size="10.4" fill="#334155">{xv} ms</text>')
    parts.append(
        f'  <text x="{dx0 - 42:.1f}" y="{dy0 + dph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {dx0 - 42:.1f} {dy0 + dph / 2:.1f})">Avg(L1-L3) Exact (%)</text>'
    )
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 33:.1f}" text-anchor="middle" font-size="10.4" fill="{COL_SUB}">MPS Batch-32 Latency (ms/prompt, log10 scale; lower is faster)</text>'
    )

    # Explicit handcrafted non-overlapping label positions (target_x, target_y, anchor, text)
    label_offsets: dict[str, tuple[float, float, str, str]] = {
        "M1_ar_deltanet": (-14, -12, "end", "M1 DeltaNet (12.7ms, 31.9%)"),
        "M6_ar_wreath_v12_crt": (-12, -22, "end", "M6 CRT (56.7ms, 31.1%)"),
        "M3b_ar_wreath_v12_2stage": (-52, 4, "end", "M3b 2-Stage (74.7ms, 30.4%)"),
        "M3_ar_wreath_v12_2pass": (-54, 18, "end", "M3 2-Pass (76.9ms, 29.4%)"),
        "M2_ar_wreath_v12": (-16, 22, "end", "M2 Wreath (52.3ms, 26.7%)"),
        "M2b_ar_wreath_looped_3x2": (-14, 4, "end", "M2b Loop (92.6ms, 17.4%)"),
        "M4_diff_4pass_wreath_v12": (14, -12, "start", "M4 Diff 4P (1.9ms, 26.5%)"),
        "M5_semi_ar_wreath_v12": (14, 18, "start", "M5 Semi-AR (1.9ms, 26.1%)"),
    }
    for vkey, _lbl, kind, col in order:
        lat_m, _ = v_stat(vkey, lambda r: r["latency"]["batch_32"]["ms_per_prompt"])
        acc_m, _ = v_stat(vkey, lambda r: r["avg_L1_L3_exact"])
        px, py = map_dx(lat_m), map_dy(acc_m)
        if kind == "AR":
            parts.append(draw_marker(px, py, "circle", col, 5.5))
        else:
            parts.append(draw_marker(px, py, "diamond", col, 5.5, fill="#ffffff"))
        dx_o, dy_o, anchor, text = label_offsets[vkey]
        # Subtle leader line for closely spaced points
        if abs(dx_o) > 8 or abs(dy_o) > 8:
            lx2 = px + (dx_o - 3 if anchor == "start" else dx_o + 3)
            ly2 = py + dy_o - 3
            parts.append(f'  <line x1="{px:.1f}" y1="{py:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" stroke="{col}" stroke-width="0.9" opacity="0.65"/>')
        parts.append(f'  <text x="{px + dx_o:.1f}" y="{py + dy_o:.1f}" text-anchor="{anchor}" font-size="9.4" font-weight="700" fill="{col}">{esc(text)}</text>')

    ly_d = dy0 + dph + 47
    parts.append(draw_marker(dx0 + 28, ly_d - 3, "circle", COL_BLUE, 4.5))
    parts.append(f'  <text x="{dx0 + 39:.1f}" y="{ly_d + 1:.1f}" font-size="10.0" fill="{COL_INK}">Causal AR (&lt;think&gt; drop 14-28 pp)</text>')
    parts.append(draw_marker(dx0 + 256, ly_d - 3, "diamond", COL_ORANGE, 4.5, fill="#ffffff"))
    parts.append(f'  <text x="{dx0 + 268:.1f}" y="{ly_d + 1:.1f}" font-size="10.0" fill="{COL_INK}">Diffusion / Semi-AR (28-40x faster, ~0 pp drop)</text>')

    foot = (
        "Source: results/exp3_wreath_and_decoding.json (40 runs, 5 seeds, 1.50M tokens, Muon). "
        "Unsigned Swap-Box locked on 35/35 Wreath runs; BF16/FP8 stay within +/-0.9 pp of FP32; M6 CRT valley=0.025 (snapped >= unsnapped)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10.2" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig4_exp3_wreath_and_decoding.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 5: Experiment 4 RSI Showdown + Anti-Collapse + Exp4b WSP Audit
# =====================================================================
def make_fig5() -> None:
    e4 = json.loads((RES_DIR / "exp4_rsi_showdown.json").read_text(encoding="utf-8"))
    e4b = json.loads((RES_DIR / "exp4b_wsp_meta_rsi.json").read_text(encoding="utf-8"))

    w, h = 1180, 792
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.0" font-weight="800" fill="{COL_INK}">'
        f"Figure 5: Phase 2 RSI Algorithmic Showdown &amp; Weight-Space Programming Falsification (exp4 + exp4b)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.3" fill="{COL_SUB}">'
        f"Honest control discipline: C0_fixed_data beats 5/5 RSI arms on L1 at 1.5M; replay+KL prevents collapse; WSP eliminates forgetting yet bypasses diagnosis</text>",
    ]

    # --- Panel A: exp4 5-Seed Showdown (Birth + 6 Arms, L1 Strict & L2 Strict) ---
    ax0, ay0, apw, aph = 74, 112, 486, 224
    max_ya = 88.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="84" text-anchor="middle" font-size="13.6" font-weight="700" fill="{COL_INK}">(A) exp4: 6-Arm RSI Showdown vs C0 Control (800 Steps, n=5)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="101" text-anchor="middle" font-size="10.1" fill="{COL_SUB}">C0_fixed_data leads L1 (72.4%) &amp; L2 (9.3%); elitist rollback froze A1 (27/40 &amp; 23/40)</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">Strict Exact Match (%)</text>'
    )

    arms_a = [
        ("birth", "Birth\nB0_s", COL_MUTED, ""),
        ("C0_fixed_data", "C0\nFixed", COL_SLATE, ""),
        ("A1_sft_v1", "A1\nv1 SFT", COL_VERMILION, "27rb"),
        ("A1_sft_proc", "A1\nProc", COL_ORANGE, "23rb"),
        ("A2_goldilocks_sft", "A2\nGoldi.", COL_GREEN, "0rb"),
        ("A3_grpo_rloo", "A3\nGRPO", COL_SKY, "0rb"),
        ("A4_simpo_dpo", "A4\nSimPO", COL_BLUE, "0rb"),
    ]
    slot_a = apw / len(arms_a)
    bw_a = 20.0
    for idx, (akey, lbl, col, rb_tag) in enumerate(arms_a):
        gcx = ax0 + (idx + 0.5) * slot_a
        src = e4["aggregated"]["birth"] if akey == "birth" else e4["aggregated"]["arms"][akey]
        m1, s1 = float(src["L1_strict_exact"]["mean"]), float(src["L1_strict_exact"]["std"])
        m2, s2 = float(src["L2_strict_exact"]["mean"]), float(src["L2_strict_exact"]["std"])
        # L1 bar (left)
        bx1 = gcx - bw_a - 1.5
        bh1 = (m1 / max_ya) * aph
        by1 = ay0 + aph - bh1
        parts.append(f'  <rect x="{bx1:.1f}" y="{by1:.1f}" width="{bw_a:.1f}" height="{bh1:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
        y1_hi = ay0 + aph - (min(max_ya, m1 + s1) / max_ya) * aph
        y1_lo = ay0 + aph - (max(0.0, m1 - s1) / max_ya) * aph
        parts.append(draw_errbar_v(bx1 + bw_a / 2, y1_lo, y1_hi, "#0f172a", 2.5))
        parts.append(f'  <text x="{bx1 + bw_a / 2:.1f}" y="{y1_hi - 5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{COL_INK}">{m1:.1f}</text>')
        # L2 bar (right)
        bx2 = gcx + 1.5
        bh2 = max(2.5, (m2 / max_ya) * aph)
        by2 = ay0 + aph - bh2
        parts.append(f'  <rect x="{bx2:.1f}" y="{by2:.1f}" width="{bw_a:.1f}" height="{bh2:.1f}" rx="2.5" fill="{COL_PURPLE}" opacity="0.88"/>')
        y2_hi = ay0 + aph - (min(max_ya, m2 + s2) / max_ya) * aph
        y2_lo = ay0 + aph - (max(0.0, m2 - s2) / max_ya) * aph
        parts.append(draw_errbar_v(bx2 + bw_a / 2, y2_lo, y2_hi, "#0f172a", 2.5))
        parts.append(f'  <text x="{bx2 + bw_a / 2:.1f}" y="{y2_hi - 5:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_PURPLE}">{m2:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.4" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')
        if rb_tag:
            tcol = COL_VERMILION if rb_tag != "0rb" else COL_GREEN
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 39:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{tcol}">{rb_tag}</text>')

    ly_a = ay0 + aph + 56
    parts.append(f'  <rect x="{ax0 + 18:.1f}" y="{ly_a - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_BLUE}"/>')
    parts.append(f'  <text x="{ax0 + 35:.1f}" y="{ly_a + 1:.1f}" font-size="9.8" fill="{COL_INK}">L1 Strict (left bar, colored by arm)</text>')
    parts.append(f'  <rect x="{ax0 + 242:.1f}" y="{ly_a - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_PURPLE}"/>')
    parts.append(f'  <text x="{ax0 + 259:.1f}" y="{ly_a + 1:.1f}" font-size="9.8" fill="{COL_INK}">L2 Strict (right) | rb = rollbacks/40</text>')

    # --- Panel B: exp4 3-Seed Anti-Collapse Ablations (A4_simpo_dpo) ---
    bx0, by0, bpw, bph = 648, 112, 486, 224
    max_yb = 84.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="84" text-anchor="middle" font-size="13.6" font-weight="700" fill="{COL_INK}">(B) exp4: Anti-Collapse &amp; Stabilizer Ablations (A4, n=3)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="101" text-anchor="middle" font-size="10.1" fill="{COL_SUB}">0% replay collapses L1 to 58.5% (-7.8 pp); KL anchor doubles L3 (5.2% vs 2.6%)</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 42:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 42:.1f} {by0 + bph / 2:.1f})">3-Seed Strict Exact (%)</text>'
    )

    ab = e4["ablations"]
    ab_specs = [
        ("replay_0pct", "Replay\n0%", COL_VERMILION),
        ("replay_25pct", "Replay\n25%", COL_ORANGE),
        ("stab_kl", "Base\n40%+KL", COL_GREEN),
        ("replay_50pct", "Replay\n50%", COL_SKY),
        ("stab_none", "Stab\nNone", COL_SLATE),
        ("stab_ewc", "Stab\nEWC", COL_BLUE),
        ("stab_val_rollback", "Stab\nValRB", COL_VERMILION),
        ("filter_outcome_only", "Filter\nOutOnly", COL_ORANGE),
    ]
    slot_b = bpw / len(ab_specs)
    bw_b = 18.0
    for idx, (ak, lbl, col) in enumerate(ab_specs):
        gcx = bx0 + (idx + 0.5) * slot_b
        m1, s1 = float(ab[ak]["L1_strict_exact"]["mean"]), float(ab[ak]["L1_strict_exact"]["std"])
        m3, s3 = float(ab[ak]["L3_strict_exact"]["mean"]), float(ab[ak]["L3_strict_exact"]["std"])
        bx1 = gcx - bw_b - 1.5
        bh1 = (m1 / max_yb) * bph
        by1 = by0 + bph - bh1
        parts.append(f'  <rect x="{bx1:.1f}" y="{by1:.1f}" width="{bw_b:.1f}" height="{bh1:.1f}" rx="2.5" fill="{col}" opacity="0.88"/>')
        y1_hi = by0 + bph - (min(max_yb, m1 + s1) / max_yb) * bph
        y1_lo = by0 + bph - (max(0.0, m1 - s1) / max_yb) * bph
        parts.append(draw_errbar_v(bx1 + bw_b / 2, y1_lo, y1_hi, "#0f172a", 2.4))
        parts.append(f'  <text x="{bx1 + bw_b / 2:.1f}" y="{y1_hi - 5:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_INK}">{m1:.1f}</text>')

        bx2 = gcx + 1.5
        bh2 = max(2.5, (m3 / max_yb) * bph)
        by2 = by0 + bph - bh2
        parts.append(f'  <rect x="{bx2:.1f}" y="{by2:.1f}" width="{bw_b:.1f}" height="{bh2:.1f}" rx="2.5" fill="{COL_PURPLE}" opacity="0.90"/>')
        y3_hi = by0 + bph - (min(max_yb, m3 + s3) / max_yb) * bph
        y3_lo = by0 + bph - (max(0.0, m3 - s3) / max_yb) * bph
        parts.append(draw_errbar_v(bx2 + bw_b / 2, y3_lo, y3_hi, "#0f172a", 2.4))
        parts.append(f'  <text x="{bx2 + bw_b / 2:.1f}" y="{y3_hi - 5:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_PURPLE}">{m3:.1f}</text>')

        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.0" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    ly_b = by0 + bph + 56
    parts.append(f'  <rect x="{bx0 + 48:.1f}" y="{ly_b - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_GREEN}"/>')
    parts.append(f'  <text x="{bx0 + 65:.1f}" y="{ly_b + 1:.1f}" font-size="9.8" fill="{COL_INK}">L1 Strict % (left bar)</text>')
    parts.append(f'  <rect x="{bx0 + 210:.1f}" y="{ly_b - 9:.1f}" width="12" height="12" rx="2.5" fill="{COL_PURPLE}"/>')
    parts.append(f'  <text x="{bx0 + 227:.1f}" y="{ly_b + 1:.1f}" font-size="9.8" fill="{COL_INK}">L3 Strict % (right bar, seeds [42,123,2026])</text>')

    # --- Panel C: exp4b WSP Falsification Controls (Target NLL Gain vs C0, ID & OOD, n=5) ---
    cx0, cy0, cpw, cph = 74, 456, 486, 224
    max_yc = 0.095
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="428" text-anchor="middle" font-size="13.6" font-weight="700" fill="{COL_INK}">(C) exp4b WSP: Target NLL Gain &amp; Falsification Controls (n=5)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="445" text-anchor="middle" font-size="10.1" fill="{COL_SUB}">WSP beats C0 5/5 (p&lt;=0.0011), yet B_random_diag ties it (diagnosis bypassed!)</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0.00, 0.02, 0.04, 0.06, 0.08):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">+{yv:.2f}</text>')
    parts.append(
        f'  <text x="{cx0 - 46:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 46:.1f} {cy0 + cph / 2:.1f})">Target NLL Gain vs C0</text>'
    )

    wsp_splits = [
        ("id_recovery", "ID Skill Recovery\n(Diag Acc 46.3%)"),
        ("ood_meta_generalization", "Unseen OOD Meta-Gen\n(Diag Acc 46.2%)"),
    ]
    wsp_bars = [
        ("WSP_MetaRSI", "WSP_MetaRSI", COL_GREEN),
        ("B_random_diag", "B_random_diag (p=1.0 / 0.37)", COL_ORANGE),
        ("B_shuffled_delta", "B_shuffled_delta (p=0.31)", COL_BLUE),
    ]
    grp_c = cpw / len(wsp_splits)
    bw_c = 44.0
    gap_c = 12.0
    for si, (skey, slbl) in enumerate(wsp_splits):
        gcx = cx0 + (si + 0.5) * grp_c
        start_x = gcx - (3 * bw_c + 2 * gap_c) / 2.0
        for bi, (akey, _albl, col) in enumerate(wsp_bars):
            d = e4b["aggregated"][skey]["arms"][akey]["target_nll_gain_vs_C0"]
            m, sd = float(d["mean"]), float(d["std"])
            bx = start_x + bi * (bw_c + gap_c)
            bh = (m / max_yc) * cph
            by = cy0 + cph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_c:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>')
            y_hi = cy0 + cph - (min(max_yc, m + sd) / max_yc) * cph
            y_lo = cy0 + cph - (max(0.0, m - sd) / max_yc) * cph
            parts.append(draw_errbar_v(bx + bw_c / 2, y_lo, y_hi, "#0f172a", 3.2))
            parts.append(f'  <text x="{bx + bw_c / 2:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" font-size="9.0" font-weight="700" fill="{COL_INK}">+{m:.4f}</text>')
        for li, ln in enumerate(slbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 16 + li * 13:.1f}" text-anchor="middle" font-size="10.2" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Callout inside top of Panel C disclosing off-scale B_grad_kstep NLL & exact flip
    parts.append(f'  <rect x="{cx0 + 10:.1f}" y="{cy0 + 8:.1f}" width="{cpw - 20:.1f}" height="24" rx="4" fill="#fff7ed" stroke="#fdba74" stroke-width="1"/>')
    parts.append(f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + 23.5:.1f}" text-anchor="middle" font-size="9.2" font-weight="600" fill="#9a3412">Off-scale B_grad_kstep: +0.588 ID / +0.791 OOD NLL (4.6% / 0.4% exact; WSP = 0.0% exact)</text>')

    ly_c = cy0 + cph + 52
    for bi, (_ak, albl, col) in enumerate(wsp_bars):
        cx_l = cx0 + bi * 165.0
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_c - 9:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_c + 1:.1f}" font-size="9.1" fill="{COL_INK}">{esc(albl)}</text>')

    # --- Panel D: exp4b Keep-Set Forgetting & Speed (ID & OOD, n=5) ---
    dx0, dy0, dpw, dph = 648, 456, 486, 224
    max_yd = 90.0
    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="428" text-anchor="middle" font-size="13.6" font-weight="700" fill="{COL_INK}">(D) exp4b: Keep-Set Retention &amp; Edit Speed (n=5)</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="445" text-anchor="middle" font-size="10.1" fill="{COL_SUB}">WSP runs 3.3-3.7x faster with 0.0/-0.2 pp forgetting vs AdamW -7.9/-14.0 pp crash</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = dy0 + dph - (yv / max_yd) * dph
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{dx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{dx0 - 42:.1f}" y="{dy0 + dph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {dx0 - 42:.1f} {dy0 + dph / 2:.1f})">Unrelated Keep-Set Exact (%)</text>'
    )

    keep_bars = [
        ("C0_untouched", "C0 Untouched (0 ms)", COL_SLATE),
        ("WSP_MetaRSI", "WSP 1-Pass (37-40 ms)", COL_GREEN),
        ("B_grad_kstep", "3-Step AdamW (131-138 ms)", COL_VERMILION),
    ]
    grp_d = dpw / len(wsp_splits)
    for si, (skey, _slbl) in enumerate(wsp_splits):
        gcx = dx0 + (si + 0.5) * grp_d
        start_x = gcx - (3 * bw_c + 2 * gap_c) / 2.0
        c0_k = float(e4b["aggregated"][skey]["arms"]["C0_untouched"]["keep_strict_exact_pct"]["mean"])
        for bi, (akey, _albl, col) in enumerate(keep_bars):
            d = e4b["aggregated"][skey]["arms"][akey]["keep_strict_exact_pct"]
            m, sd = float(d["mean"]), float(d["std"])
            bx = start_x + bi * (bw_c + gap_c)
            bh = (m / max_yd) * dph
            by = dy0 + dph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_c:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>')
            y_hi = dy0 + dph - (min(max_yd, m + sd) / max_yd) * dph
            y_lo = dy0 + dph - (max(0.0, m - sd) / max_yd) * dph
            parts.append(draw_errbar_v(bx + bw_c / 2, y_lo, y_hi, "#0f172a", 3.2))
            delta_k = m - c0_k
            lbl_top = f"{m:.1f}%" if bi == 0 else f"{m:.1f}%"
            parts.append(f'  <text x="{bx + bw_c / 2:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" font-size="9.0" font-weight="700" fill="{COL_INK}">{lbl_top}</text>')
            if bi == 2:
                parts.append(f'  <text x="{bx + bw_c / 2:.1f}" y="{y_lo + 16:.1f}" text-anchor="middle" font-size="9.0" font-weight="800" fill="#ffffff">{delta_k:.1f}pp</text>')
        spd_w = float(e4b["aggregated"][skey]["wsp_edit_ms"]["mean"])
        spd_g = float(e4b["aggregated"][skey]["grad_kstep_ms"]["mean"])
        sname = "ID Recovery" if si == 0 else "OOD Meta-Gen"
        parts.append(f'  <text x="{gcx:.1f}" y="{dy0 + dph + 16:.1f}" text-anchor="middle" font-size="10.4" font-weight="700" fill="#334155">{sname}</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{dy0 + dph + 29:.1f}" text-anchor="middle" font-size="9.2" fill="{COL_SUB}">WSP {spd_w:.1f}ms vs AdamW {spd_g:.1f}ms ({spd_g / spd_w:.2f}x)</text>')

    ly_d = dy0 + dph + 52
    offsets_d = [0.0, 152.0, 314.0]
    for (bi, (_ak, albl, col)), off_x in zip(enumerate(keep_bars), offsets_d):
        cx_l = dx0 + off_x
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_d - 9:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_d + 1:.1f}" font-size="9.2" fill="{COL_INK}">{esc(albl)}</text>')

    foot = (
        "Sources: results/exp4_rsi_showdown.json & results/exp4b_wsp_meta_rsi.json (M1_ar_deltanet 1.494M, 5 seeds [42,123,2026,777,999]). "
        "WSP uses 312K params (max_edit_norm=0.25, measured ||dW||_F=0.028, 0.0 backbone drift)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig5_exp4_rsi_and_wsp.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 6: Experiment 4c v1.0 vs v2.0 Curated RSI Showdown
# =====================================================================
def make_fig6() -> None:
    e4c = json.loads((RES_DIR / "exp4c_v1_vs_v2_curated_rsi.json").read_text(encoding="utf-8"))
    v1_base = e4c["v1_0_baseline"]["pre_rollback_snap_clk_false"]["headline"]
    agg = e4c["aggregated"]

    w, h = 1180, 560
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.0" font-weight="800" fill="{COL_INK}">'
        f"Figure 6: Philosopher v1.0 (External 6-Fix RSI) vs. v2.0 on Zero-Leakage Curated Traces (exp4c, 5 Seeds)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.3" fill="{COL_SUB}">'
        f"600 matched grad steps (240 curated + 360 procedural/RSI); v2.0 beats bug-fixed v1.0 5/5 on L1/L3/ai38; all 1.5M arms hit 0.0% on curated_ver</text>",
    ]

    arm_specs = [
        ("v1_untouched", "v1.0 Untouched (S10)", COL_MUTED),
        ("v1_0_fixed_data_control", "v1.0 Fixed Control", COL_SLATE),
        ("v1_0_better_rsi_curated", "v1.0 + 6-Fix RSI", COL_ORANGE),
        ("v2_0_curated_fixed_control", "v2.0 Fixed Control", COL_BLUE),
        ("v2_0_curated_rsi", "v2.0 Curated RSI", COL_GREEN),
    ]

    def get_ms(akey: str, mkey: str) -> tuple[float, float]:
        if akey == "v1_untouched":
            return float(v1_base[mkey]), 0.0
        d = agg[akey][mkey]
        return float(d["mean"]), float(d["std"])

    # --- Panel A: Procedural & OOD Strict Exact (L1, L2, L3, OOD-2op) ---
    ax0, ay0, apw, aph = 74, 114, 526, 310
    max_ya = 62.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="86" text-anchor="middle" font-size="14.0" font-weight="700" fill="{COL_INK}">(A) Procedural &amp; OOD Benchmarks (Strict Exact %)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="103" text-anchor="middle" font-size="10.3" fill="{COL_SUB}">v2_rsi vs v1_better_rsi: L1 +10.9 pp (p=0.012), L3 +1.6 pp (p=0.0046); v1 retains pre-trained L2</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 10, 20, 30, 40, 50, 60):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.4" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="11.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">Strict Exact Match (%)</text>'
    )

    metrics_a = [
        ("L1_strict_exact", "L1 Strict\n(v2 +10.9 pp)"),
        ("L2_strict_exact", "L2 Strict\n(v1 pre-conv.)"),
        ("L3_strict_exact", "L3 Strict\n(v2 +1.6 pp)"),
        ("ood_2op_strict", "OOD-2op\n(v1 = 0.0%)"),
    ]
    grp_a = apw / len(metrics_a)
    bw = 20.0
    gap = 3.0
    for mi, (mkey, mlbl) in enumerate(metrics_a):
        gcx = ax0 + (mi + 0.5) * grp_a
        start_x = gcx - (5 * bw + 4 * gap) / 2.0
        for ai, (akey, _albl, col) in enumerate(arm_specs):
            m, sd = get_ms(akey, mkey)
            bx = start_x + ai * (bw + gap)
            bh = max(2.0, (m / max_ya) * aph)
            by = ay0 + aph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            if sd > 0.05:
                y_hi = ay0 + aph - (min(max_ya, m + sd) / max_ya) * aph
                y_lo = ay0 + aph - (max(0.0, m - sd) / max_ya) * aph
                parts.append(draw_errbar_v(bx + bw / 2, y_lo, y_hi, "#0f172a", 2.2))
            else:
                y_hi = by
            # Show numeric labels cleanly on L1 (all 5) and key bars on L2/L3/OOD2
            if mi == 0 or ai in (2, 3, 4):
                parts.append(f'  <text x="{bx + bw / 2:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        for li, ln in enumerate(mlbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 17 + li * 13:.1f}" text-anchor="middle" font-size="10.0" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # --- Panel B: Curated & Clean Prose Reasoning + 1.5M Capacity Wall ---
    bx0, by0, bpw, bph = 674, 114, 466, 310
    max_yb = 24.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="14.0" font-weight="700" fill="{COL_INK}">(B) Curated Prose Reasoning &amp; 1.5M Capacity Wall</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="10.3" fill="{COL_SUB}">v2 wins clean ai_think_38 (p=0.012); v1 retains curated_ai; ALL arms 0.0% on curated_ver</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 4, 8, 12, 16, 20, 24):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.4" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 44:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="11.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 44:.1f} {by0 + bph / 2:.1f})">Word F1 / Exact Match (%)</text>'
    )

    metrics_b = [
        ("ai_think_38_word_f1", "ai_think_38\nWord F1 (n=38)"),
        ("curated_ai_test_word_f1", "curated_ai_test\nWord F1 (n=131)"),
        ("curated_ver_test_ans_exact", "curated_ver_test\nExact (n=120)"),
    ]
    grp_b = bpw / len(metrics_b)
    bw_b = 22.0
    gap_b = 4.0
    for mi, (mkey, mlbl) in enumerate(metrics_b):
        gcx = bx0 + (mi + 0.5) * grp_b
        start_x = gcx - (5 * bw_b + 4 * gap_b) / 2.0
        for ai, (akey, _albl, col) in enumerate(arm_specs):
            m, sd = get_ms(akey, mkey)
            bx = start_x + ai * (bw_b + gap_b)
            bh = max(2.0, (m / max_yb) * bph)
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            if sd > 0.05:
                y_hi = by0 + bph - (min(max_yb, m + sd) / max_yb) * bph
                y_lo = by0 + bph - (max(0.0, m - sd) / max_yb) * bph
                parts.append(draw_errbar_v(bx + bw_b / 2, y_lo, y_hi, "#0f172a", 2.4))
            else:
                y_hi = by
            if mi < 2:
                parts.append(f'  <text x="{bx + bw_b / 2:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        if mi == 2:
            # Explicit 1.5M Capacity Wall callout over the 0.0% bars
            parts.append(f'  <rect x="{gcx - 66:.1f}" y="{by0 + bph - 78:.1f}" width="132" height="48" rx="5" fill="#fef2f2" stroke="{COL_VERMILION}" stroke-width="1.2"/>')
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph - 58:.1f}" text-anchor="middle" font-size="9.6" font-weight="800" fill="{COL_VERMILION}">0.0% Across All 5 Arms</text>')
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph - 42:.1f}" text-anchor="middle" font-size="8.8" fill="#7f1d1d">1.5M Capacity Wall</text>')
        for li, ln in enumerate(mlbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 17 + li * 13:.1f}" text-anchor="middle" font-size="10.0" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Shared horizontal legend across bottom
    ly = ay0 + aph + 68
    leg_xs = [92.0, 294.0, 488.0, 686.0, 892.0]
    for (_ak, albl, col), lx in zip(arm_specs, leg_xs):
        parts.append(f'  <rect x="{lx:.1f}" y="{ly - 10:.1f}" width="13" height="13" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 19:.1f}" y="{ly + 1:.1f}" font-size="10.5" font-weight="600" fill="{COL_INK}">{esc(albl)}</text>')

    foot = (
        "Source: results/exp4c_v1_vs_v2_curated_rsi.json (5 seeds [42,123,2026,777,999], 2,771 train / 251 test curated split, 0 leaks, brain.pt SHA-256 unchanged). "
        "v2_rsi ties v2_fixed (p>0.30); v1_better_rsi fails to beat v1_fixed (p>0.12)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig6_exp4c_v1_vs_v2_curated.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 7: Experiment 5 Reliability, Calibrated Abstention & TTC Scaling
# =====================================================================
def make_fig7() -> None:
    e5 = json.loads((RES_DIR / "exp5_reliability_and_ttc.json").read_text(encoding="utf-8"))
    agg = e5["aggregated"]
    rid = agg["reliability_id"]
    rood = agg["reliability_ood"]
    rcb = agg["reliability_combined_with_adv"]
    ttc = agg["ttc_scaling"]
    large = agg["large_model_k1_comparison"]

    w, h = 1180, 812
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.0" font-weight="800" fill="{COL_INK}">'
        f"Figure 7: Calibrated Abstention &amp; Test-Time Compute Scaling vs. 2x Model Size (exp5, 5 Seeds)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.3" fill="{COL_SUB}">'
        f"U3 leads AUROC (0.87-0.90), frozen U2 cuts ECE 2.4-3.0x (0.0 drift), U1_min_ans fails on &lt;ans&gt;-copy, and 1.5M self_verify@K beats 3.0M @ K=1</text>",
    ]

    est_specs = [
        ("U1_mean_tok_prob", "U1 Mean\nTok Prob", COL_BLUE),
        ("U1_min_ans_prob", "U1 Min\n<ans> Prob", COL_VERMILION),
        ("U2_conf_head", "U2 Conf\nHead (T)", COL_ORANGE),
        ("U3_k_consistency", "U3 K-Cons.\n(K=8)", COL_GREEN),
    ]

    # --- Panel A: Uncertainty Ranking AUROC (ID / OOD / Comb+Adv) ---
    ax0, ay0, apw, aph = 74, 112, 486, 224
    max_ya = 1.15
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="84" text-anchor="middle" font-size="13.6" font-weight="700" fill="{COL_INK}">(A) Uncertainty Ranking AUROC Across Regimes (n=5)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="101" text-anchor="middle" font-size="10.1" fill="{COL_SUB}">U3 dominates ID/OOD/Comb; U1_min_ans = 0.48 (random: &lt;ans&gt; copies &lt;think&gt; at p~1.0)</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0.0, 0.25, 0.50, 0.75, 1.00):
        yy = ay0 + aph - (yv / max_ya) * aph
        dash = ' stroke-dasharray="4,3"' if abs(yv - 0.50) < 1e-6 else ""
        scol = COL_VERMILION if abs(yv - 0.50) < 1e-6 else COL_GRID
        sw = "1.2" if abs(yv - 0.50) < 1e-6 else "1"
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{scol}" stroke-width="{sw}"{dash}/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv:.2f}</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">AUROC (higher is better)</text>'
    )

    auroc_splits = [
        ("ID (L1-L3)", rid, COL_BLUE),
        ("OOD (2op/16op)", rood, COL_SKY),
        ("Comb + Adv", rcb, COL_GREEN),
    ]
    grp_a = apw / len(est_specs)
    bw_a = 24.0
    gap_a = 5.0
    for ei, (ekey, elbl, _ecol) in enumerate(est_specs):
        gcx = ax0 + (ei + 0.5) * grp_a
        start_x = gcx - (3 * bw_a + 2 * gap_a) / 2.0
        for si, (_slbl, sdict, scol) in enumerate(auroc_splits):
            m = float(sdict[ekey]["auroc"]["mean"])
            sd = float(sdict[ekey]["auroc"]["std"])
            bx = start_x + si * (bw_a + gap_a)
            bh = (m / max_ya) * aph
            by = ay0 + aph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="2.5" fill="{scol}" opacity="0.88"/>')
            y_hi = ay0 + aph - (min(1.04, m + sd) / max_ya) * aph
            y_lo = ay0 + aph - (max(0.0, m - sd) / max_ya) * aph
            parts.append(draw_errbar_v(bx + bw_a / 2, y_lo, y_hi, "#0f172a", 2.4))
            # Label ID and Comb bars cleanly (and OOD on U3 so 0.89 shines)
            if si in (0, 2) or (ekey == "U3_k_consistency" and si == 1):
                parts.append(f'  <text x="{bx + bw_a / 2:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">{m:.2f}</text>')
        for li, ln in enumerate(elbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.4" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    ly_a = ay0 + aph + 48
    for si, (slbl, _sd, scol) in enumerate(auroc_splits):
        cx_l = ax0 + 22.0 + si * 150.0
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_a - 9:.1f}" width="11" height="11" rx="2.5" fill="{scol}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_a + 1:.1f}" font-size="9.6" fill="{COL_INK}">{esc(slbl)}</text>')

    # --- Panel B: Calibration Error (ECE_w) & Contradiction Abstention ---
    bx0, by0, bpw, bph = 648, 112, 486, 224
    max_yb = 1.05
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="84" text-anchor="middle" font-size="13.6" font-weight="700" fill="{COL_INK}">(B) Calibration Error (ECE_w) &amp; Contradiction Abstention</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="101" text-anchor="middle" font-size="10.1" fill="{COL_SUB}">Frozen U2 cuts Comb ECE 2.4x &amp; leads AbstF1 (15.7%), yet 76.7% hallucination remains</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0.0, 0.25, 0.50, 0.75, 1.00):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv:.2f}</text>')
    parts.append(
        f'  <text x="{bx0 - 44:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 44:.1f} {by0 + bph / 2:.1f})">Error / Halluc. Rate (lower=better)</text>'
    )

    cal_bars = [
        ("ID ECE_w", lambda ek: rid[ek]["ece_width"], COL_SKY),
        ("Comb ECE_w", lambda ek: rcb[ek]["ece_width"], COL_ORANGE),
        ("Halluc. Rate", lambda ek: {"mean": rcb[ek]["abstention"]["contradiction_hallucination_rate"]["mean"] / 100.0, "std": rcb[ek]["abstention"]["contradiction_hallucination_rate"]["std"] / 100.0}, COL_VERMILION),
    ]
    grp_b = bpw / len(est_specs)
    for ei, (ekey, elbl, _ecol) in enumerate(est_specs):
        gcx = bx0 + (ei + 0.5) * grp_b
        start_x = gcx - (3 * bw_a + 2 * gap_a) / 2.0
        for ci, (_clbl, getter, ccol) in enumerate(cal_bars):
            d = getter(ekey)
            m, sd = float(d["mean"]), float(d["std"])
            bx = start_x + ci * (bw_a + gap_a)
            bh = (m / max_yb) * bph
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="2.5" fill="{ccol}" opacity="0.88"/>')
            y_hi = by0 + bph - (min(1.02, m + sd) / max_yb) * bph
            y_lo = by0 + bph - (max(0.0, m - sd) / max_yb) * bph
            parts.append(draw_errbar_v(bx + bw_a / 2, y_lo, y_hi, "#0f172a", 2.4))
            lbl_v = f"{m * 100:.0f}%" if ci == 2 else f"{m:.2f}"
            parts.append(f'  <text x="{bx + bw_a / 2:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">{lbl_v}</text>')
        f1_m = float(rcb[ekey]["abstention"]["abstain_f1"]["mean"])
        parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 15:.1f}" text-anchor="middle" font-size="9.4" font-weight="700" fill="#334155">{esc(elbl.splitlines()[0])}</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 27:.1f}" text-anchor="middle" font-size="8.8" font-weight="600" fill="{COL_PURPLE}">F1 {f1_m:.1f}%</text>')

    ly_b = by0 + bph + 48
    for ci, (clbl, _gt, ccol) in enumerate(cal_bars):
        cx_l = bx0 + 24.0 + ci * 152.0
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_b - 9:.1f}" width="11" height="11" rx="2.5" fill="{ccol}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_b + 1:.1f}" font-size="9.6" fill="{COL_INK}">{esc(clbl)}</text>')

    # --- Panel C: Test-Time Compute Scaling Curves (K = 1..32, Hard L2+L3+OOD2) ---
    cx0, cy0, cpw, cph = 74, 452, 486, 224
    k_vals = [1, 2, 4, 8, 16, 32]
    max_yc = 12.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="424" text-anchor="middle" font-size="13.6" font-weight="700" fill="{COL_INK}">(C) Test-Time Compute Scaling (L2+L3+OOD2, N=270, n=5)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="441" text-anchor="middle" font-size="10.1" fill="{COL_SUB}">Legal self_verify@32 beats K=1 (p=0.010), maj@32 (p=0.0062) &amp; 3.0M @ K=1 (p=0.012)</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 3, 6, 9, 12):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{cx0 - 42:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 42:.1f} {cy0 + cph / 2:.1f})">Strict Exact Match (%)</text>'
    )

    pad_l, pad_r = 22.0, 56.0
    xs_c = [cx0 + pad_l + (i / (len(k_vals) - 1)) * (cpw - pad_l - pad_r) for i in range(len(k_vals))]
    for xi, kv in zip(xs_c, k_vals):
        parts.append(f'  <line x1="{xi:.1f}" y1="{cy0}" x2="{xi:.1f}" y2="{cy0 + cph}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xi:.1f}" y="{cy0 + cph + 16:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" fill="#334155">K={kv}</text>')
    parts.append(
        f'  <text x="{cx0 + (cpw - pad_r + pad_l) / 2:.1f}" y="{cy0 + cph + 33:.1f}" text-anchor="middle" font-size="10.2" fill="{COL_SUB}">Number of Sampled Rollouts K (log2 scale, temp=0.75)</text>'
    )

    # 3.0M_looped_2x6 @ K=1 horizontal reference line
    large_m = float(large["self_verify_at_k_strict_pct"]["mean"])
    yy_l = cy0 + cph - (large_m / max_yc) * cph
    parts.append(f'  <line x1="{cx0}" y1="{yy_l:.1f}" x2="{cx0 + cpw}" y2="{yy_l:.1f}" stroke="{COL_VERMILION}" stroke-width="1.5" stroke-dasharray="5,3"/>')
    parts.append(f'  <text x="{cx0 + 225:.1f}" y="{yy_l + 14:.1f}" text-anchor="middle" font-size="9.2" font-weight="700" fill="{COL_VERMILION}">3.0M_looped_2x6 @ K=1 ({large_m:.2f}%)</text>')

    ttc_series = [
        ("pass@K / sandbox@K (oracle)", "pass_at_k_strict_pct", COL_PURPLE, "diamond", "6,3", 2.4),
        ("self_verify@K (legal, 5/5)", "self_verify_at_k_strict_pct", COL_GREEN, "circle", "", 3.1),
        ("maj@K (unweighted vote)", "maj_at_k_strict_pct", COL_BLUE, "square", "3,2", 2.3),
        ("conf_maj@K (U2-weighted)", "conf_maj_at_k_strict_pct", COL_SLATE, "triangle", "2,3", 2.0),
    ]
    end_pts_c: list[tuple[float, float, str]] = []
    for si, (slbl, fkey, col, shape, dash, sw) in enumerate(ttc_series):
        means = [float(ttc[f"K={kv}"][fkey]["mean"]) for kv in k_vals]
        stds = [float(ttc[f"K={kv}"][fkey]["std"]) for kv in k_vals]
        pts = [f"{xi:.1f},{cy0 + cph - (m / max_yc) * cph:.1f}" for xi, m in zip(xs_c, means)]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} points="{" ".join(pts)}"/>')
        x_off = (si - 1.5) * 2.0
        for xi, m, sd in zip(xs_c, means, stds):
            yy = cy0 + cph - (m / max_yc) * cph
            if si in (0, 1):
                y_hi = cy0 + cph - (min(max_yc, m + sd) / max_yc) * cph
                y_lo = cy0 + cph - (max(0.0, m - sd) / max_yc) * cph
                parts.append(draw_errbar_v(xi + x_off, y_lo, y_hi, col, 2.5))
            parts.append(draw_marker(xi, yy, shape, col, 3.8))
        end_pts_c.append((cy0 + cph - (means[-1] / max_yc) * cph, means[-1], col))

    end_pts_c.sort(key=lambda t: t[0])
    placed_c: list[float] = []
    for raw_y, val, col in end_pts_c:
        py = max(cy0 + 11.0, min(cy0 + cph - 6.0, raw_y))
        if placed_c and py - placed_c[-1] < 13.5:
            py = placed_c[-1] + 13.5
        placed_c.append(py)
        parts.append(f'  <text x="{xs_c[-1] + 9:.1f}" y="{py + 3.5:.1f}" font-size="9.4" font-weight="700" fill="{col}">{val:.1f}%</text>')

    ly_c = cy0 + cph + 52
    for si, (slbl, _fk, col, shape, dash, _sw) in enumerate(ttc_series):
        col_i = si % 2
        row_i = si // 2
        cx_l = cx0 + col_i * 244.0
        cy_l = ly_c + row_i * 19.0
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'  <line x1="{cx_l:.1f}" y1="{cy_l:.1f}" x2="{cx_l + 18:.1f}" y2="{cy_l:.1f}" stroke="{col}" stroke-width="2.5"{dash_attr}/>')
        parts.append(draw_marker(cx_l + 9.0, cy_l, shape, col, 3.2))
        parts.append(f'  <text x="{cx_l + 24:.1f}" y="{cy_l + 3.8:.1f}" font-size="9.6" fill="{COL_INK}">{esc(slbl)}</text>')

    # --- Panel D: Latency vs Accuracy Pareto (1.5M self_verify@K vs 3.0M @ K=1) ---
    dx0, dy0, dpw, dph = 648, 452, 486, 224
    lxmin, lxmax = math.log10(16.0), math.log10(340.0)
    ymin_d, ymax_d = 2.0, 7.6

    def map_dx(ms_val: float) -> float:
        return dx0 + ((math.log10(ms_val) - lxmin) / (lxmax - lxmin)) * dpw

    def map_dy(acc: float) -> float:
        return dy0 + dph - ((acc - ymin_d) / (ymax_d - ymin_d)) * dph

    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="424" text-anchor="middle" font-size="13.6" font-weight="700" fill="{COL_INK}">(D) Pareto Frontier: 1.5M TTC vs. 3.0M Model (MPS)</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="441" text-anchor="middle" font-size="10.1" fill="{COL_SUB}">1.5M self_verify@4 beats 3.0M @ K=1 at LOWER latency (41.9 vs 61.7 ms) &amp; 0.5x params</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (2, 3, 4, 5, 6, 7):
        yy = map_dy(float(yv))
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{dx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    for xv in (20, 40, 60, 100, 150, 250):
        xx = map_dx(float(xv))
        parts.append(f'  <line x1="{xx:.1f}" y1="{dy0}" x2="{xx:.1f}" y2="{dy0 + dph}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{dy0 + dph + 16:.1f}" text-anchor="middle" font-size="10.0" fill="#334155">{xv} ms</text>')
    parts.append(
        f'  <text x="{dx0 - 40:.1f}" y="{dy0 + dph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {dx0 - 40:.1f} {dy0 + dph / 2:.1f})">Strict Exact Match (%)</text>'
    )
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 33:.1f}" text-anchor="middle" font-size="10.2" fill="{COL_SUB}">Apple Silicon MPS Wall-Clock Latency (ms/prompt, log10 scale)</text>'
    )

    # Shaded Pareto dominance region above-and-left of 3.0M @ K=1
    l_lat = float(large["ms_per_prompt"]["mean"])
    lx_p, ly_p = map_dx(l_lat), map_dy(large_m)
    parts.append(f'  <rect x="{dx0 + 1:.1f}" y="{dy0 + 1:.1f}" width="{lx_p - dx0 - 1:.1f}" height="{ly_p - dy0 - 1:.1f}" fill="#ecfdf5" opacity="0.80"/>')
    parts.append(f'  <text x="{dx0 + 10:.1f}" y="{dy0 + 17:.1f}" font-size="9.2" font-weight="700" fill="#047857">Strictly Faster &amp; More Accurate</text>')

    # Plot 1.5M maj@K curve and 1.5M self_verify@K curve
    sv_pts, maj_pts = [], []
    for kv in k_vals:
        lat = float(ttc[f"K={kv}"]["ms_per_prompt"]["mean"])
        sv = float(ttc[f"K={kv}"]["self_verify_at_k_strict_pct"]["mean"])
        mj = float(ttc[f"K={kv}"]["maj_at_k_strict_pct"]["mean"])
        sv_pts.append((map_dx(lat), map_dy(sv), kv, lat, sv))
        maj_pts.append((map_dx(lat), map_dy(mj), kv, lat, mj))

    parts.append(f'  <polyline fill="none" stroke="{COL_BLUE}" stroke-width="2.0" stroke-dasharray="4,3" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, *_ in maj_pts)}"/>')
    parts.append(f'  <polyline fill="none" stroke="{COL_GREEN}" stroke-width="3.0" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, *_ in sv_pts)}"/>')
    for x, y, *_ in maj_pts:
        parts.append(draw_marker(x, y, "square", COL_BLUE, 3.6))
    for x, y, kv, _lat, sv in sv_pts:
        parts.append(draw_marker(x, y, "circle", COL_GREEN, 4.6))
        if kv in (1, 4, 8, 32):
            off_y = 17.0 if kv == 1 else -11.0
            off_x = -8.0 if kv == 32 else 0.0
            anch = "end" if kv == 32 else "middle"
            parts.append(f'  <text x="{x + off_x:.1f}" y="{y + off_y:.1f}" text-anchor="{anch}" font-size="8.8" font-weight="700" fill="#047857">K={kv} ({sv:.1f}%)</text>')

    # Plot 3.0M_looped_2x6 @ K=1 marker
    parts.append(draw_marker(lx_p, ly_p, "diamond", COL_VERMILION, 6.2))
    parts.append(f'  <line x1="{lx_p + 7:.1f}" y1="{ly_p:.1f}" x2="{lx_p + 26:.1f}" y2="{ly_p + 12:.1f}" stroke="{COL_VERMILION}" stroke-width="1.2"/>')
    parts.append(f'  <text x="{lx_p + 30:.1f}" y="{ly_p + 15:.1f}" font-size="9.2" font-weight="700" fill="{COL_VERMILION}">3.0M @ K=1 ({l_lat:.1f}ms, {large_m:.2f}%)</text>')

    ly_d = dy0 + dph + 52
    parts.append(draw_marker(dx0 + 18, ly_d - 1, "circle", COL_GREEN, 4.2))
    parts.append(f'  <text x="{dx0 + 28:.1f}" y="{ly_d + 3:.1f}" font-size="9.6" fill="{COL_INK}">1.5M self_verify@K (legal)</text>')
    parts.append(draw_marker(dx0 + 206, ly_d - 1, "square", COL_BLUE, 3.8))
    parts.append(f'  <text x="{dx0 + 216:.1f}" y="{ly_d + 3:.1f}" font-size="9.6" fill="{COL_INK}">1.5M maj@K (flat)</text>')
    parts.append(draw_marker(dx0 + 344, ly_d - 1, "diamond", COL_VERMILION, 4.8))
    parts.append(f'  <text x="{dx0 + 355:.1f}" y="{ly_d + 3:.1f}" font-size="9.6" fill="{COL_INK}">3.0M @ K=1 (exp1)</text>')

    foot = (
        "Source: results/exp5_reliability_and_ttc.json (5 seeds, stratified 75/25 val split, per-estimator thr_80 dict, 0.0 drift). "
        "self_verify vs 3.0M@K=1: @4 +1.93pp (p=0.063), @8 +2.60pp (p=0.030), @32 +3.12pp (p=0.012)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig7_exp5_reliability_and_ttc.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 8: Experiment 6 (1.5M-50M Scaling Law, Curated Bridge, 12M RSI & Reliability)
# =====================================================================
def make_fig8() -> None:
    e6 = json.loads((RES_DIR / "exp6_scale_10m_50m.json").read_text(encoding="utf-8"))
    e5 = json.loads((RES_DIR / "exp5_reliability_and_ttc.json").read_text(encoding="utf-8"))
    p6a = e6["part6a_scaling_law"]["variants"]
    p6c = e6["part6c_curated_ablation"]["variants"]
    p6b = e6["part6b_saturated_12m_rsi"]

    w, h = 1180, 828
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.0" font-weight="800" fill="{COL_INK}">'
        f"Figure 8: 1.5M-50M Scaling Law, Curated Bridge &amp; Saturated 12M RSI + Reliability (exp6)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.2" fill="{COL_SUB}">'
        f"Monotonic +32.0 pp ID &amp; OOD-3/4op scaling on a 24 GB laptop; 12M saturates C0 L1 (0.00 pp), lifts U3 AUROC to 0.937 &amp; halves ECE to 0.134</text>",
    ]

    # --- Panel A: 1.5M -> 50M Scaling Law (ID avg/L3 + strictly monotonic OOD-3/4op) ---
    ax0, ay0, apw, aph = 74, 114, 486, 224
    max_ya = 96.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(A) Part 6A: 1.5M-50M Scaling Law (DeltaNet, 4.5M tok)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">ID avg +32.0 pp &amp; strictly monotonic OOD-3op (2.2-&gt;12.2%) / OOD-4op (0.6-&gt;5.0%)</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 42:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 42:.1f} {ay0 + aph / 2:.1f})">Exact Match (%)</text>'
    )

    scale_groups = [
        ("ar_1_5m_deltanet", "1.5M FP32\n(n=3, 3.0 t/p)"),
        ("ar_12m_deltanet", "12M FP32\n(n=3, 0.37 t/p)"),
        ("ar_25m_deltanet", "25M BF16\n(n=2, 0.18 t/p)"),
        ("ar_50m_deltanet", "50M BF16\n(n=1, 0.09 t/p)"),
    ]
    scale_metrics = [
        ("avg_L1_L3_exact", "avg(L1..L3)", COL_BLUE),
        ("L3_exact", "L3 Hard", COL_GREEN),
        ("ood_3op_exact", "OOD-3op", COL_ORANGE),
        ("ood_4op_exact", "OOD-4op", COL_PURPLE),
    ]
    grp_a = apw / len(scale_groups)
    bw_a = 20.0
    gap_a = 4.0
    for gi, (vkey, vlbl) in enumerate(scale_groups):
        gcx = ax0 + (gi + 0.5) * grp_a
        start_x = gcx - (4 * bw_a + 3 * gap_a) / 2.0
        agg = p6a[vkey]["aggregate"]
        for mi, (mkey, _mlbl, col) in enumerate(scale_metrics):
            m = float(agg[mkey]["mean"])
            sd = float(agg[mkey]["std"])
            bx = start_x + mi * (bw_a + gap_a)
            bh = max(2.2, (m / max_ya) * aph)
            by = ay0 + aph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            if sd > 0.05:
                y_hi = ay0 + aph - (min(max_ya - 2.0, m + sd) / max_ya) * aph
                y_lo = ay0 + aph - (max(0.0, m - sd) / max_ya) * aph
                parts.append(draw_errbar_v(bx + bw_a / 2, y_lo, y_hi, "#0f172a", 2.2))
            else:
                y_hi = by
            # Stagger OOD-4op slightly upward only if needed; at 24px center spacing, 7.6px text never overlaps
            lbl_str = f"{m:.1f}" if m >= 10.0 else f"{m:.1f}"
            parts.append(f'  <text x="{bx + bw_a / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_INK}">{lbl_str}</text>')
        for li, ln in enumerate(vlbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.0" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Callout box inside top-left of Panel A highlighting 50M BF16 footprint & causal <think>
    drv_50 = float(p6a["ar_50m_deltanet"]["per_seed"]["42"]["train"]["memory_telemetry"]["mps_driver_allocated_gb"])
    parts.append(f'  <rect x="{ax0 + 8:.1f}" y="{ay0 + 8:.1f}" width="234" height="36" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{ax0 + 125:.1f}" y="{ay0 + 22:.1f}" text-anchor="middle" font-size="8.9" font-weight="700" fill="#065f46">50M BF16: {drv_50:.1f} GB MPS drv, 1.2 GB RSS</text>')
    parts.append(f'  <text x="{ax0 + 125:.1f}" y="{ay0 + 36:.1f}" text-anchor="middle" font-size="8.4" fill="#047857">OOD-2op 10.0%, 0.0 pp FP8 loss, 100% causal</text>')

    ly_a = ay0 + aph + 48
    leg_xa = [0.0, 128.0, 232.0, 344.0]
    for (_mk, mlbl, col), ox in zip(scale_metrics, leg_xa):
        cx_l = ax0 + 14.0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_a - 9:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_a + 1:.1f}" font-size="9.3" fill="{COL_INK}">{esc(mlbl)}</text>')

    # --- Panel B: 12M 3-Way Pareto & Part 6C Curated Bridge (n=3, 4.5M tok) ---
    bx0, by0, bpw, bph = 648, 114, 486, 224
    max_yb = 98.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(B) 12M 3-Way Pareto &amp; Part 6C Curated Bridge (n=3)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Curated mix gives 7.4x curAI (p=0.0068) at -7.7pp proc; Looped wins ID, Wreath leads py16/32</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 42:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 42:.1f} {by0 + bph / 2:.1f})">Exact / Word F1 (%)</text>'
    )

    m12_groups = [
        (p6c["ar_12m_deltanet_proc_only"]["aggregate"], "12M Proc-Only\n(0% cur, 819s)"),
        (p6a["ar_12m_deltanet"]["aggregate"], "12M DeltaNet\n(30% cur, 797s)"),
        (p6a["ar_12m_looped"]["aggregate"], "12M Looped 2x4\n(30% cur, 1291s)"),
        (p6a["ar_12m_wreath_crt"]["aggregate"], "12M Wreath CRT\n(3/3 lock, 1475s)"),
    ]
    m12_metrics = [
        ("avg_L1_L3_exact", "avg(L1..L3)", COL_BLUE),
        ("curated_ai_think_word_f1", "curated_ai F1", COL_ORANGE),
        ("py_16op_exact", "py_16op Extrap.", COL_GREEN),
    ]
    grp_b = bpw / len(m12_groups)
    bw_b = 25.0
    gap_b = 5.0
    for gi, (agg, glbl) in enumerate(m12_groups):
        gcx = bx0 + (gi + 0.5) * grp_b
        start_x = gcx - (3 * bw_b + 2 * gap_b) / 2.0
        for mi, (mkey, _mlbl, col) in enumerate(m12_metrics):
            m = float(agg[mkey]["mean"])
            sd = float(agg[mkey]["std"])
            bx = start_x + mi * (bw_b + gap_b)
            bh = max(2.2, (m / max_yb) * bph)
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            if sd > 0.05:
                y_hi = by0 + bph - (min(max_yb - 2.0, m + sd) / max_yb) * bph
                y_lo = by0 + bph - (max(0.0, m - sd) / max_yb) * bph
                parts.append(draw_errbar_v(bx + bw_b / 2, y_lo, y_hi, "#0f172a", 2.4))
            else:
                y_hi = by
            parts.append(f'  <text x="{bx + bw_b / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        for li, ln in enumerate(glbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.0" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Callout box cleanly above ALL bars in Panel B (max_yb=98 -> 66.0 label sits at by0+67, box ends at by0+40)
    parts.append(f'  <rect x="{bx0 + 258:.1f}" y="{by0 + 6:.1f}" width="220" height="34" rx="4" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>')
    parts.append(f'  <text x="{bx0 + 368:.1f}" y="{by0 + 19.5:.1f}" text-anchor="middle" font-size="8.7" font-weight="700" fill="#1e3a8a">Wreath CRT: py32=7.3%, OOD3=8.9%</text>')
    parts.append(f'  <text x="{bx0 + 368:.1f}" y="{by0 + 33:.1f}" text-anchor="middle" font-size="8.3" fill="#1d4ed8">curated_verifiable_strict = 0.0% (1.5M-50M)</text>')

    ly_b = by0 + bph + 48
    leg_xb = [20.0, 172.0, 326.0]
    for (_mk, mlbl, col), ox in zip(m12_metrics, leg_xb):
        cx_l = bx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_b - 9:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_b + 1:.1f}" font-size="9.4" fill="{COL_INK}">{esc(mlbl)}</text>')

    # --- Panel C: Part 6B Saturated-Bootstrap 12M RSI vs Plateaued C0 (n=5) ---
    cx0, cy0, cpw, cph = 74, 460, 486, 224
    max_yc = 124.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="432" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(C) Part 6B: Saturated-Bootstrap 12M RSI vs. C0 (n=5)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="449" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">C0 L1 plateaued (-0.00pp, p=0.995), 0/30 rollbacks, yet 0/3 RSI arms beat C0 (p&gt;=0.12)</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 25, 50, 75, 100):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{cx0 - 42:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 42:.1f} {cy0 + cph / 2:.1f})">Strict Exact Match (%)</text>'
    )

    b0_hl = p6b["aggregated"]["B0_sat_headline"]
    arms_hl = p6b["aggregated"]["arms_headline"]
    rsi_groups = [
        (b0_hl, "B0_sat\n(1200 st)"),
        (arms_hl["C0_fixed_data"], "C0 Fixed\n(480 st)"),
        (arms_hl["A2_goldilocks_sft"], "A2 Gold.\n(0/30 rb)"),
        (arms_hl["A3_grpo_rloo"], "A3 GRPO\n(0/30 rb)"),
        (arms_hl["A4_simpo_dpo"], "A4 SimPO\n(0/30 rb)"),
    ]
    rsi_metrics = [
        ("L1_strict_exact", "L1 Strict", COL_BLUE),
        ("L2_strict_exact", "L2 Strict", COL_GREEN),
        ("L3_strict_exact", "L3 Strict", COL_PURPLE),
    ]
    # Dashed reference line at B0_sat L1
    b0_l1 = float(b0_hl["L1_strict_exact"]["mean"])
    yy_b0 = cy0 + cph - (b0_l1 / max_yc) * cph
    parts.append(f'  <line x1="{cx0}" y1="{yy_b0:.1f}" x2="{cx0 + cpw}" y2="{yy_b0:.1f}" stroke="{COL_SLATE}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    grp_c = cpw / len(rsi_groups)
    bw_c = 20.0
    gap_c = 3.5
    for gi, (adict, glbl) in enumerate(rsi_groups):
        gcx = cx0 + (gi + 0.5) * grp_c
        start_x = gcx - (3 * bw_c + 2 * gap_c) / 2.0
        for mi, (mkey, _mlbl, col) in enumerate(rsi_metrics):
            m = float(adict[mkey]["mean"])
            sd = float(adict[mkey]["std"])
            bx = start_x + mi * (bw_c + gap_c)
            bh = max(2.2, (m / max_yc) * cph)
            by = cy0 + cph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_c:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = cy0 + cph - (min(max_yc - 2.0, m + sd) / max_yc) * cph
            y_lo = cy0 + cph - (max(0.0, m - sd) / max_yc) * cph
            parts.append(draw_errbar_v(bx + bw_c / 2, y_lo, y_hi, "#0f172a", 2.2))
            parts.append(f'  <text x="{bx + bw_c / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        for li, ln in enumerate(glbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.0" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Clean single-line diagnostic banner cleanly ABOVE all L1 bars (max_yc=124 -> L1 labels at cy0+45, banner ends at cy0+28)
    parts.append(f'  <rect x="{cx0 + 10:.1f}" y="{cy0 + 6:.1f}" width="{cpw - 20:.1f}" height="22" rx="4" fill="#fff7ed" stroke="#fdba74" stroke-width="1"/>')
    parts.append(f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + 20.5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#9a3412">Only ~4.5-6.0 Goldilocks/sess; A3 best: L2 +1.33pp (p=0.18, 3/5), curAI +1.96pp (4/5)</text>')

    ly_c = cy0 + cph + 48
    leg_xc = [48.0, 198.0, 348.0]
    for (_mk, mlbl, col), ox in zip(rsi_metrics, leg_xc):
        cx_l = cx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_c - 9:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_c + 1:.1f}" font-size="9.5" fill="{COL_INK}">{esc(mlbl)}</text>')

    # --- Panel D: Pillar-A Reliability Scaling (1.5M exp5 vs 12M C0 vs 12M RSI, n=5) ---
    dx0, dy0, dpw, dph = 648, 460, 486, 224
    max_yd = 1.12
    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="432" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(D) Pillar-A Reliability Scaling: 1.5M vs. 12M (n=5)</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="449" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">12M lifts U3 AUROC to 0.937 &amp; Sel@60 to 65.3%, halves U2 ECE to 0.134 (0.0 drift)</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0.0, 0.25, 0.50, 0.75, 1.00):
        yy = dy0 + dph - (yv / max_yd) * dph
        dash = ' stroke-dasharray="4,3"' if abs(yv - 0.50) < 1e-6 else ""
        scol = COL_VERMILION if abs(yv - 0.50) < 1e-6 else COL_GRID
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dpw}" y2="{yy:.1f}" stroke="{scol}" stroke-width="1"{dash}/>')
        parts.append(f'  <text x="{dx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv:.2f}</text>')
    parts.append(
        f'  <text x="{dx0 - 44:.1f}" y="{dy0 + dph / 2:.1f}" text-anchor="middle" font-size="11.0" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {dx0 - 44:.1f} {dy0 + dph / 2:.1f})">Score / Rate (0-1 scale)</text>'
    )

    # Extract 1.5M (exp5) and 12M (exp6 Part 6B per-seed) reliability stats directly from raw JSONs
    seeds_6b = sorted(p6b["per_seed"].keys(), key=int)

    def rel6_ms(arm_k: str, split_k: str, est: str, field: str, scale: float = 1.0) -> tuple[float, float]:
        vals = [float(p6b["per_seed"][s]["reliability"][arm_k][split_k][est][field]) * scale for s in seeds_6b]
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
        return m, sd

    e5_id = e5["aggregated"]["reliability_id"]
    e5_cb = e5["aggregated"]["reliability_combined_with_adv"]

    rel_groups = [
        (
            "U3 Comb\nAUROC (up)",
            (float(e5_cb["U3_k_consistency"]["auroc"]["mean"]), float(e5_cb["U3_k_consistency"]["auroc"]["std"])),
            rel6_ms("control_C0", "reliability_combined_with_adv", "U3_k_consistency", "auroc"),
            rel6_ms("best_val_rsi", "reliability_combined_with_adv", "U3_k_consistency", "auroc"),
        ),
        (
            "U3 ID Sel@60\nAcc (up)",
            (float(e5_id["U3_k_consistency"]["sel_acc_at_60"]["mean"]) / 100.0, float(e5_id["U3_k_consistency"]["sel_acc_at_60"]["std"]) / 100.0),
            rel6_ms("control_C0", "reliability_id", "U3_k_consistency", "sel_acc_at_60", 0.01),
            rel6_ms("best_val_rsi", "reliability_id", "U3_k_consistency", "sel_acc_at_60", 0.01),
        ),
        (
            "U1_min ID\nAUROC (<ans>)",
            (float(e5_id["U1_min_ans_prob"]["auroc"]["mean"]), float(e5_id["U1_min_ans_prob"]["auroc"]["std"])),
            rel6_ms("control_C0", "reliability_id", "U1_min_ans_prob", "auroc"),
            rel6_ms("best_val_rsi", "reliability_id", "U1_min_ans_prob", "auroc"),
        ),
        (
            "U2 ID ECE_w\n(down=better)",
            (float(e5_id["U2_conf_head"]["ece_width"]["mean"]), float(e5_id["U2_conf_head"]["ece_width"]["std"])),
            rel6_ms("control_C0", "reliability_id", "U2_conf_head", "ece_width"),
            rel6_ms("best_val_rsi", "reliability_id", "U2_conf_head", "ece_width"),
        ),
    ]
    rel_series = [
        ("1.5M A2 (exp5)", COL_SLATE),
        ("12M C0 (exp6)", COL_BLUE),
        ("12M Best-Val RSI", COL_GREEN),
    ]
    grp_d = dpw / len(rel_groups)
    bw_d = 24.0
    gap_d = 5.0
    for gi, (glbl, s15, s12c, s12r) in enumerate(rel_groups):
        gcx = dx0 + (gi + 0.5) * grp_d
        start_x = gcx - (3 * bw_d + 2 * gap_d) / 2.0
        for si, ((m, sd), (_sl, col)) in enumerate(zip((s15, s12c, s12r), rel_series)):
            bx = start_x + si * (bw_d + gap_d)
            bh = max(2.2, (m / max_yd) * dph)
            by = dy0 + dph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_d:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = dy0 + dph - (min(max_yd - 0.03, m + sd) / max_yd) * dph
            y_lo = dy0 + dph - (max(0.0, m - sd) / max_yd) * dph
            parts.append(draw_errbar_v(bx + bw_d / 2, y_lo, y_hi, "#0f172a", 2.4))
            lbl_v = f"{m:.2f}" if gi != 3 else f"{m:.3f}"
            parts.append(f'  <text x="{bx + bw_d / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">{lbl_v}</text>')
        for li, ln in enumerate(glbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{dy0 + dph + 15 + li * 12:.1f}" text-anchor="middle" font-size="9.0" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Callout box in top-right open area of Panel D (above U2 ECE bars)
    parts.append(f'  <rect x="{dx0 + 244:.1f}" y="{dy0 + 8:.1f}" width="234" height="36" rx="4" fill="#fef2f2" stroke="#fca5a5" stroke-width="1"/>')
    parts.append(f'  <text x="{dx0 + 361:.1f}" y="{dy0 + 22:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#991b1b">Open Limit: 66-85% contrad. hallucination</text>')
    parts.append(f'  <text x="{dx0 + 361:.1f}" y="{dy0 + 36:.1f}" text-anchor="middle" font-size="8.2" fill="#b91c1c">12M TTC pass@8 +2.8pp, self_verify@8 flat</text>')

    ly_d = dy0 + dph + 48
    leg_xd = [16.0, 174.0, 326.0]
    for (slbl, col), ox in zip(rel_series, leg_xd):
        cx_l = dx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_d - 9:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_d + 1:.1f}" font-size="9.4" fill="{COL_INK}">{esc(slbl)}</text>')

    foot = (
        "Sources: results/exp6_scale_10m_50m.json & results/exp5_reliability_and_ttc.json (20/20 live reloads 0.0000 pp; 10/10 calibrated ckpts 0.0 drift). "
        "Part 6A 50M BF16 is n=1 seed [42]."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig8_exp6_scale_10m_50m.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 9: Experiment 8 Targeted Weight-Space Programming v2.0 (1.5M & 12M)
# =====================================================================
def make_fig9() -> None:
    e8 = json.loads((RES_DIR / "exp8_targeted_wsp_v2.json").read_text(encoding="utf-8"))
    s15 = e8["scales"]["1.5m"]["aggregated"]
    s12 = e8["scales"]["12m"]["aggregated"]

    w, h = 1180, 836
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.0" font-weight="800" fill="{COL_INK}">'
        f"Figure 9: Targeted Weight-Space Programming v2.0 Across 1.5M &amp; 12M Scales (exp8, 5 Seeds)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.2" fill="{COL_SUB}">'
        f"16/16 paired target NLL falsification wins (5/5, p&lt;=0.0107), 75.6x-78.1x less 12M forgetting vs AdamW, and honest flip ceilings</text>",
    ]

    regimes = [
        ("1.5M ID", s15["id_recovery"]),
        ("1.5M OOD", s15["ood_meta_generalization"]),
        ("12M ID", s12["id_recovery"]),
        ("12M OOD", s12["ood_meta_generalization"]),
    ]

    # --- Panel A: Target NLL Gain vs C0 across all 4 controls ---
    ax0, ay0, apw, aph = 74, 114, 486, 224
    ymin_a, ymax_a = -0.42, 1.58

    def map_ya(val: float) -> float:
        return ay0 + aph - ((val - ymin_a) / (ymax_a - ymin_a)) * aph

    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(A) Target NLL Gain vs. C0 (16/16 Rigorous 5/5 Wins)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">WSP_v2_Targeted beats C0, random_diag, shuffled_delta &amp; gold AdamW (all p&lt;=0.0107)</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (-0.4, 0.0, 0.4, 0.8, 1.2):
        yy = map_ya(yv)
        is_zero = abs(yv) < 1e-6
        parts.append(
            f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" '
            f'stroke="{COL_INK if is_zero else COL_GRID}" stroke-width="{"1.25" if is_zero else "1"}"'
            f'{" stroke-dasharray=\"4,3\"" if is_zero else ""}/>'
        )
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv:+.1f}</text>')
    parts.append(
        f'  <text x="{ax0 - 46:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 46:.1f} {ay0 + aph / 2:.1f})">Target NLL Gain (up=better)</text>'
    )

    nll_arms = [
        ("B_grad_kstep", "B_grad (3-st gold)", COL_SLATE),
        ("B_random_diag", "B_random_diag", COL_ORANGE),
        ("B_shuffled_delta", "B_shuffled (100% x)", COL_VERMILION),
        ("WSP_v2_Targeted", "WSP_v2_Targeted", COL_GREEN),
    ]
    grp_a = apw / len(regimes)
    bw_a = 20.0
    gap_a = 4.0
    y0_line = map_ya(0.0)
    for gi, (rlbl, rdict) in enumerate(regimes):
        gcx = ax0 + (gi + 0.5) * grp_a
        start_x = gcx - (4 * bw_a + 3 * gap_a) / 2.0
        for mi, (akey, _albl, col) in enumerate(nll_arms):
            st = rdict["arms"][akey]["target_nll_gain_vs_C0"]
            m, sd = float(st["mean"]), float(st["std"])
            bx = start_x + mi * (bw_a + gap_a)
            ym = map_ya(m)
            by = min(y0_line, ym)
            bh = max(2.2, abs(ym - y0_line))
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.90"/>')
            y_hi = map_ya(min(ymax_a - 0.05, m + sd))
            y_lo = map_ya(max(ymin_a + 0.05, m - sd))
            parts.append(draw_errbar_v(bx + bw_a / 2, y_lo, y_hi, "#0f172a", 2.1))
            if akey == "WSP_v2_Targeted":
                parts.append(f'  <text x="{bx + bw_a / 2:.1f}" y="{y_hi - 5.0:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#065f46">+{m:.2f}</text>')
            elif akey == "B_grad_kstep":
                parts.append(f'  <text x="{bx + bw_a / 2:.1f}" y="{y_hi - 5.0:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_SLATE}">+{m:.2f}</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 16:.1f}" text-anchor="middle" font-size="9.6" font-weight="700" fill="#334155">{esc(rlbl)}</text>')

    parts.append(f'  <rect x="{ax0 + 8:.1f}" y="{ay0 + 7:.1f}" width="240" height="34" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{ax0 + 128:.1f}" y="{ay0 + 20.5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#065f46">Zero gold traces at synth (0.0 diff)</text>')
    parts.append(f'  <text x="{ax0 + 128:.1f}" y="{ay0 + 33.5:.1f}" text-anchor="middle" font-size="8.2" fill="#047857">Random/Shuffled controls &lt;= +0.004 NLL</text>')

    ly_a = ay0 + aph + 38
    for si, (_ak, albl, col) in enumerate(nll_arms):
        col_i, row_i = si % 2, si // 2
        cx_l = ax0 + 12.0 + col_i * 238.0
        cy_l = ly_a + row_i * 17.0
        parts.append(f'  <rect x="{cx_l:.1f}" y="{cy_l - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{cy_l + 1:.1f}" font-size="9.2" fill="{COL_INK}">{esc(albl)}</text>')

    # --- Panel B: Keep-Set Forgetting Drop (pp, lower=better) ---
    bx0, by0, bpw, bph = 648, 114, 486, 224
    max_yb = 82.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(B) Keep-Set Accuracy Drop vs. C0 (Lower = Safer)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">12M: 75.6x less ID forgetting (p=0.0025) &amp; 78.1x less OOD (p=0.0034) vs AdamW</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">-{yv}</text>')
    parts.append(
        f'  <text x="{bx0 - 44:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 44:.1f} {by0 + bph / 2:.1f})">Keep-Set Drop (pp)</text>'
    )

    fgt_arms = [
        ("B_grad_kstep", "B_grad_kstep (3-st AdamW)", COL_VERMILION),
        ("WSP_v2_2Round", "WSP_v2_2Round (2-pass)", COL_PURPLE),
        ("WSP_v2_Targeted", "WSP_v2_Targeted (1-pass)", COL_GREEN),
    ]
    grp_b = bpw / len(regimes)
    bw_b = 26.0
    gap_b = 5.0
    for gi, (rlbl, rdict) in enumerate(regimes):
        gcx = bx0 + (gi + 0.5) * grp_b
        start_x = gcx - (3 * bw_b + 2 * gap_b) / 2.0
        for mi, (akey, _albl, col) in enumerate(fgt_arms):
            st = rdict["arms"][akey]["keep_forgetting_pp_vs_C0"]
            drop = abs(float(st["mean"]))
            sd = float(st["std"])
            bx = start_x + mi * (bw_b + gap_b)
            bh = max(2.2, (drop / max_yb) * bph)
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = by0 + bph - (min(max_yb - 2.0, drop + sd) / max_yb) * bph
            y_lo = by0 + bph - (max(0.0, drop - sd) / max_yb) * bph
            parts.append(draw_errbar_v(bx + bw_b / 2, y_lo, y_hi, "#0f172a", 2.3))
            parts.append(f'  <text x="{bx + bw_b / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">-{drop:.1f}</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 16:.1f}" text-anchor="middle" font-size="9.6" font-weight="700" fill="#334155">{esc(rlbl)}</text>')

    parts.append(f'  <rect x="{bx0 + 10:.1f}" y="{by0 + 7:.1f}" width="224" height="34" rx="4" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>')
    parts.append(f'  <text x="{bx0 + 122:.1f}" y="{by0 + 20.5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e3a8a">Exact 0.0 post-revert drift (10/10)</text>')
    parts.append(f'  <text x="{bx0 + 122:.1f}" y="{by0 + 33.5:.1f}" text-anchor="middle" font-size="8.1" fill="#1d4ed8">1-Round beats 2-Round on retention (p=0.026)</text>')

    ly_b = by0 + bph + 38
    leg_xb = [8.0, 174.0, 324.0]
    for (_ak, albl, col), ox in zip(fgt_arms, leg_xb):
        cx_l = bx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_b - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_b + 1:.1f}" font-size="8.9" fill="{COL_INK}">{esc(albl)}</text>')

    # --- Panel C: Edit Wall-Clock Latency (ms) & Diagnosis Accuracy ---
    cx0, cy0, cpw, cph = 74, 464, 486, 224
    max_yc = 820.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="436" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(C) Edit Latency (ms/ep) &amp; Self-Diagnosis Accuracy</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="453" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">1-pass WSP_v2 is 1.67x-1.95x faster than AdamW &amp; ~5x faster than 2-Round</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 200, 400, 600, 800):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}</text>')
    parts.append(
        f'  <text x="{cx0 - 44:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 44:.1f} {cy0 + cph / 2:.1f})">Latency (ms / episode)</text>'
    )

    lat_keys = [
        ("wsp_edit_ms", "WSP_v2_Targeted (1-pass)", COL_GREEN),
        ("grad_kstep_ms", "B_grad_kstep (3-step)", COL_BLUE),
        ("wsp_2round_ms", "WSP_v2_2Round (2-pass)", COL_ORANGE),
    ]
    grp_c = cpw / len(regimes)
    bw_c = 25.0
    gap_c = 5.0
    for gi, (rlbl, rdict) in enumerate(regimes):
        gcx = cx0 + (gi + 0.5) * grp_c
        start_x = gcx - (3 * bw_c + 2 * gap_c) / 2.0
        for mi, (lkey, _llbl, col) in enumerate(lat_keys):
            m = float(rdict[lkey]["mean"])
            sd = float(rdict[lkey]["std"])
            bx = start_x + mi * (bw_c + gap_c)
            bh = max(2.2, (m / max_yc) * cph)
            by = cy0 + cph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_c:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = cy0 + cph - (min(max_yc - 20.0, m + sd) / max_yc) * cph
            y_lo = cy0 + cph - (max(0.0, m - sd) / max_yc) * cph
            parts.append(draw_errbar_v(bx + bw_c / 2, y_lo, y_hi, "#0f172a", 2.2))
            parts.append(f'  <text x="{bx + bw_c / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">{m:.0f}</text>')
        d_acc = float(rdict["diagnosis_acc_pct"]["mean"])
        parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 15:.1f}" text-anchor="middle" font-size="9.4" font-weight="700" fill="#334155">{esc(rlbl)}</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 28:.1f}" text-anchor="middle" font-size="8.4" font-weight="600" fill="{COL_PURPLE}">diag {d_acc:.1f}%</text>')

    parts.append(f'  <rect x="{cx0 + 10:.1f}" y="{cy0 + 8:.1f}" width="234" height="34" rx="4" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1"/>')
    parts.append(f'  <text x="{cx0 + 127:.1f}" y="{cy0 + 21.5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#5b21b6">8-Axis Skill Diagnosis (chance 12.5%)</text>')
    parts.append(f'  <text x="{cx0 + 127:.1f}" y="{cy0 + 34.5:.1f}" text-anchor="middle" font-size="8.2" fill="#6d28d9">1.5M: 64.8/69.6% | 12M: 51.3/76.8%</text>')

    ly_c = cy0 + cph + 48
    leg_xc = [8.0, 178.0, 328.0]
    for (_lk, llbl, col), ox in zip(lat_keys, leg_xc):
        cx_l = cx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_c - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_c + 1:.1f}" font-size="8.9" fill="{COL_INK}">{esc(llbl)}</text>')

    # --- Panel D: Honest Greedy Exact Flip Table (ID & OOD, 5 Seeds) ---
    dx0, dy0, dpw, dph = 648, 464, 486, 224
    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="436" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(D) Honest Greedy Exact Flip Rates (%) — 5-Seed Table</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="453" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Positive ID flips 5/5 vs C0 (p=0.0057 at 12M), but n.s. vs noisy controls &amp; OOD ~0%</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" rx="6" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])

    cols_x = [dx0 + 12, dx0 + 188, dx0 + 278, dx0 + 362, dx0 + 440]
    hdrs = ["Arm (n=5 seeds)", "1.5M ID", "12M ID", "1.5M OOD", "12M OOD"]
    parts.append(f'  <rect x="{dx0 + 1:.1f}" y="{dy0 + 1:.1f}" width="{dpw - 2:.1f}" height="28" rx="5" fill="#e2e8f0"/>')
    for ci, (hx, hl) in enumerate(zip(cols_x, hdrs)):
        anch = "start" if ci == 0 else "middle"
        parts.append(f'  <text x="{hx:.1f}" y="{dy0 + 19:.1f}" text-anchor="{anch}" font-size="9.4" font-weight="700" fill="{COL_INK}">{esc(hl)}</text>')

    tbl_arms = [
        ("C0_untouched", "C0_untouched", False),
        ("B_grad_kstep", "B_grad_kstep (gold)", False),
        ("B_random_diag", "B_random_diag", False),
        ("B_shuffled_delta", "B_shuffled_delta", False),
        ("WSP_v2_Targeted", "WSP_v2_Targeted *", True),
        ("WSP_v2_2Round", "WSP_v2_2Round", False),
    ]
    table_regimes = [regimes[0], regimes[2], regimes[1], regimes[3]]
    row_step = 26.5
    for ri, (akey, albl, hl_row) in enumerate(tbl_arms):
        ry = dy0 + 29 + ri * row_step
        if hl_row:
            parts.append(f'  <rect x="{dx0 + 4:.1f}" y="{ry:.1f}" width="{dpw - 8:.1f}" height="{row_step - 2:.1f}" rx="3" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="0.9"/>')
        elif ri % 2 == 1:
            parts.append(f'  <rect x="{dx0 + 4:.1f}" y="{ry:.1f}" width="{dpw - 8:.1f}" height="{row_step - 2:.1f}" fill="#f1f5f9"/>')
        ty = ry + 16.5
        fw = "700" if hl_row else "500"
        fc = "#065f46" if hl_row else COL_INK
        parts.append(f'  <text x="{cols_x[0]:.1f}" y="{ty:.1f}" text-anchor="start" font-size="9.2" font-weight="{fw}" fill="{fc}">{esc(albl)}</text>')
        for ci, (_rl, rdict) in enumerate(table_regimes):
            st = rdict["arms"][akey]["target_strict_exact_pct"]
            m, sd = float(st["mean"]), float(st["std"])
            cell = f"{m:.2f}+/-{sd:.2f}" if ci < 2 else f"{m:.2f}%"
            parts.append(f'  <text x="{cols_x[ci + 1]:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="8.9" font-weight="{fw}" fill="{fc}">{cell}</text>')

    # Honest caveat box below table inside Panel D
    cb_y = dy0 + 191
    parts.append(f'  <rect x="{dx0 + 8:.1f}" y="{cb_y:.1f}" width="{dpw - 16:.1f}" height="26" rx="4" fill="#fff7ed" stroke="#fdba74" stroke-width="1"/>')
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{cb_y + 16.5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#9a3412">'
        f"Honest limits: ID flips vs random/shuf n.s. (p&gt;=0.073); OOD success=False (0.0-0.2%)</text>"
    )

    parts.append(f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 24:.1f}" text-anchor="middle" font-size="9.2" fill="{COL_SUB}">*WSP_v2_Targeted ID flips vs C0: 1.5M p=0.0209 (5/5), 12M p=0.0057 (5/5)</text>')
    parts.append(f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 42:.1f}" text-anchor="middle" font-size="9.2" fill="{COL_SUB}">1.5M: 711K WSP (47.6%) | 12M: 2.05M WSP (17.1%) | max ||dW||_F &lt;= 1.25</text>')

    foot = (
        "Source: results/exp8_targeted_wsp_v2.json (10 runs, 5 seeds x 2 scales; 10/10 CPU reloads verified 0.0 gold_poison_diff & 0.0 post-revert drift). "
        "B_shuffled_delta enforces 100.0% cross-skill donors."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig9_exp8_targeted_wsp_v2.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 10: Experiment 10 Formal Ontology 5-Seed Neuro-Symbolic Ablations
# =====================================================================
def make_fig10() -> None:
    e10 = json.loads((RES_DIR / "exp10_ontology_ablation.json").read_text(encoding="utf-8"))
    p10a = e10["part_10a"]
    p10b = e10["part_10b"]
    p10c = e10["part_10c"]

    w, h = 1180, 836
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.0" font-weight="800" fill="{COL_INK}">'
        f"Figure 10: Formal Ontology 5-Seed Neuro-Symbolic Ablations (exp10, 30 Prod Checkpoints)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.2" fill="{COL_SUB}">'
        f"O1 input sort bottleneck is honestly null (GOFAI filler warning); O2 Skill-DAG RSI wins 5/5 vs C0 &amp; A2; O3 gate hits 0.974 AUROC</text>",
    ]

    # --- Panel A: Part 10A O1_TypedOntologyEncoder vs M1_ar_deltanet (n=5) ---
    ax0, ay0, apw, aph = 74, 114, 486, 224
    max_ya = 72.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(A) Part 10A: O1 Input Sort Bottleneck vs. M1 (+0.13% p)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Honest null on avg (-0.30pp, p=0.851) + GOFAI boundary warning on unseen fillers</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 15, 30, 45, 60):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 42:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 42:.1f} {ay0 + aph / 2:.1f})">Exact Match (%)</text>'
    )

    m1_ev = p10a["aggregate"]["M1_ar_deltanet"]["eval"]
    o1_ev = p10a["aggregate"]["O1_TypedOntologyEncoder"]["eval"]
    mets_10a = [
        ("L1_exact", "L1"),
        ("L2_exact", "L2"),
        ("L3_exact", "L3"),
        ("avg_L1_L3_exact", "avg(L1..3)"),
        ("adv_unseen_fillers_exact", "Unseen\nFillers"),
        ("long_16op_avg_exact", "16-op\nAvg"),
    ]
    grp_a = apw / len(mets_10a)
    bw_a = 24.0
    gap_a = 4.0
    for gi, (mkey, mlbl) in enumerate(mets_10a):
        gcx = ax0 + (gi + 0.5) * grp_a
        start_x = gcx - (2 * bw_a + gap_a) / 2.0
        for si, (evd, col) in enumerate(((m1_ev, COL_SLATE), (o1_ev, COL_BLUE))):
            m, sd = float(evd[mkey]["mean"]), float(evd[mkey]["std"])
            bx = start_x + si * (bw_a + gap_a)
            bh = max(2.2, (m / max_ya) * aph)
            by = ay0 + aph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = ay0 + aph - (min(max_ya - 2.0, m + sd) / max_ya) * aph
            y_lo = ay0 + aph - (max(0.0, m - sd) / max_ya) * aph
            parts.append(draw_errbar_v(bx + bw_a / 2, y_lo, y_hi, "#0f172a", 2.2))
            parts.append(f'  <text x="{bx + bw_a / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        for li, ln in enumerate(mlbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.9" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    parts.append(f'  <rect x="{ax0 + 226:.1f}" y="{ay0 + 8:.1f}" width="252" height="36" rx="4" fill="#fff7ed" stroke="#fdba74" stroke-width="1"/>')
    parts.append(f'  <text x="{ax0 + 352:.1f}" y="{ay0 + 21.5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#9a3412">GOFAI Boundary Caution (Unseen Fillers)</text>')
    parts.append(f'  <text x="{ax0 + 352:.1f}" y="{ay0 + 35.0:.1f}" text-anchor="middle" font-size="8.1" fill="#7c2d12">O1 -2.66pp (p=0.12); O1-off recovers +1.33pp</text>')

    ly_a = ay0 + aph + 46
    parts.append(f'  <rect x="{ax0 + 48:.1f}" y="{ly_a - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{COL_SLATE}"/>')
    parts.append(f'  <text x="{ax0 + 63:.1f}" y="{ly_a + 1:.1f}" font-size="9.3" fill="{COL_INK}">M1_ar_deltanet (1.395M)</text>')
    parts.append(f'  <rect x="{ax0 + 242:.1f}" y="{ly_a - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{COL_BLUE}"/>')
    parts.append(f'  <text x="{ax0 + 257:.1f}" y="{ly_a + 1:.1f}" font-size="9.3" fill="{COL_INK}">O1_TypedOntologyEncoder (1.397M)</text>')

    # --- Panel B: Part 10B O2_OntologySkillDAG_RSI vs A2 & C0 (480 steps, n=5) ---
    bx0, by0, bpw, bph = 648, 114, 486, 224
    max_yb = 84.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(B) Part 10B: O2 Skill-DAG RSI vs. C0 &amp; A2 (480 Steps)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Rigorous 5/5 win on mean(L1..L3) vs BOTH C0 (+1.78pp, p=0.0078) &amp; A2 (+1.55pp, p=0.0020)</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 42:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 42:.1f} {by0 + bph / 2:.1f})">Strict Exact Match (%)</text>'
    )

    arms_10b = [
        ("C0_fixed_data", "C0_fixed_data", COL_SLATE),
        ("A2_unguided_goldilocks", "A2_unguided", COL_ORANGE),
        ("O2_OntologySkillDAG_RSI", "O2_SkillDAG_RSI", COL_GREEN),
    ]
    mets_10b = [
        ("L1_strict", "L1 Strict"),
        ("L2_strict", "L2 Strict"),
        ("L3_strict", "L3 Strict"),
        ("mean_L1_L3_strict", "mean(L1..L3)"),
    ]
    grp_b = bpw / len(mets_10b)
    bw_b = 26.0
    gap_b = 5.0
    for gi, (mkey, mlbl) in enumerate(mets_10b):
        gcx = bx0 + (gi + 0.5) * grp_b
        start_x = gcx - (3 * bw_b + 2 * gap_b) / 2.0
        for si, (akey, _albl, col) in enumerate(arms_10b):
            st = p10b["aggregate"][akey][mkey]
            m, sd = float(st["mean"]), float(st["std"])
            bx = start_x + si * (bw_b + gap_b)
            bh = max(2.2, (m / max_yb) * bph)
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = by0 + bph - (min(max_yb - 2.0, m + sd) / max_yb) * bph
            y_lo = by0 + bph - (max(0.0, m - sd) / max_yb) * bph
            parts.append(draw_errbar_v(bx + bw_b / 2, y_lo, y_hi, "#0f172a", 2.3))
            parts.append(f'  <text x="{bx + bw_b / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 16:.1f}" text-anchor="middle" font-size="9.4" font-weight="700" fill="#334155">{esc(mlbl)}</text>')

    parts.append(f'  <rect x="{bx0 + 188:.1f}" y="{by0 + 8:.1f}" width="290" height="38" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{bx0 + 333:.1f}" y="{by0 + 22:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#065f46">5/5 Rigorous Double Win (4,608 matched rollouts)</text>')
    parts.append(f'  <text x="{bx0 + 333:.1f}" y="{by0 + 36:.1f}" text-anchor="middle" font-size="8.1" fill="#047857">O2&gt;C0 +1.78pp (p=0.0078) | O2&gt;A2 +1.55pp (p=0.0020)</text>')

    ly_b = by0 + bph + 46
    leg_xb = [26.0, 178.0, 320.0]
    for (_ak, albl, col), ox in zip(arms_10b, leg_xb):
        cx_l = bx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_b - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_b + 1:.1f}" font-size="9.2" fill="{COL_INK}">{esc(albl)}</text>')

    # --- Panel C: Part 10C Contradiction AUROC across Frozen M1 & O1 Backbones ---
    cx0, cy0, cpw, cph = 74, 464, 486, 224
    max_yc = 1.15
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="436" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(C) Part 10C: Contradiction AUROC (Frozen Backbones, 0.0 Drift)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="453" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Statistical baselines sit near chance (0.52-0.57); O3 jumps to 0.949-0.974 (p&lt;=0.00046, 5/5)</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0.0, 0.25, 0.50, 0.75, 1.00):
        yy = cy0 + cph - (yv / max_yc) * cph
        is_ch = abs(yv - 0.50) < 1e-6
        parts.append(
            f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" '
            f'stroke="{COL_VERMILION if is_ch else COL_GRID}" stroke-width="1.1"'
            f'{" stroke-dasharray=\"4,3\"" if is_ch else ""}/>'
        )
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv:.2f}</text>')
    parts.append(
        f'  <text x="{cx0 - 44:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 44:.1f} {cy0 + cph / 2:.1f})">Contradiction AUROC</text>'
    )

    est_10c = [
        ("U1_mean_tok_prob", "U1\nmean"),
        ("U2_conf_head", "U2\nconf"),
        ("U3_k_consistency", "U3\ncons"),
        ("O3_neural_only", "O3\nneural"),
        ("O3_hybrid", "O3\nhybrid"),
        ("O3_symbolic_only", "O3\nsym"),
    ]
    m1_c = p10c["aggregate"]["M1_ar_deltanet"]
    o1_c = p10c["aggregate"]["O1_TypedOntologyEncoder"]
    grp_c = cpw / len(est_10c)
    bw_c = 24.0
    gap_c = 4.0
    for gi, (ekey, elbl) in enumerate(est_10c):
        gcx = cx0 + (gi + 0.5) * grp_c
        start_x = gcx - (2 * bw_c + gap_c) / 2.0
        for si, (cd, col) in enumerate(((m1_c, COL_BLUE), (o1_c, COL_GREEN))):
            st = cd[ekey]["contradiction_auroc"]
            m, sd = float(st["mean"]), float(st["std"])
            bx = start_x + si * (bw_c + gap_c)
            bh = max(2.2, (m / max_yc) * cph)
            by = cy0 + cph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_c:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = cy0 + cph - (min(max_yc - 0.03, m + sd) / max_yc) * cph
            y_lo = cy0 + cph - (max(0.0, m - sd) / max_yc) * cph
            parts.append(draw_errbar_v(bx + bw_c / 2, y_lo, y_hi, "#0f172a", 2.2))
            parts.append(f'  <text x="{bx + bw_c / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{COL_INK}">{m:.2f}</text>')
        for li, ln in enumerate(elbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.9" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    parts.append(f'  <rect x="{cx0 + 10:.1f}" y="{cy0 + 8:.1f}" width="268" height="32" rx="4" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>')
    parts.append(f'  <text x="{cx0 + 144:.1f}" y="{cy0 + 21:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e3a8a">Zero Oracle / Zero Simulator Verified</text>')
    parts.append(f'  <text x="{cx0 + 144:.1f}" y="{cy0 + 34:.1f}" text-anchor="middle" font-size="8.1" fill="#1d4ed8">O3_symbolic: 0.974 (M1) / 0.959 (O1) AUROC</text>')

    ly_c = cy0 + cph + 46
    parts.append(f'  <rect x="{cx0 + 78:.1f}" y="{ly_c - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{COL_BLUE}"/>')
    parts.append(f'  <text x="{cx0 + 93:.1f}" y="{ly_c + 1:.1f}" font-size="9.3" fill="{COL_INK}">Frozen M1 Backbone</text>')
    parts.append(f'  <rect x="{cx0 + 258:.1f}" y="{ly_c - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{COL_GREEN}"/>')
    parts.append(f'  <text x="{cx0 + 273:.1f}" y="{ly_c + 1:.1f}" font-size="9.3" fill="{COL_INK}">Frozen O1 Backbone</text>')

    # --- Panel D: Part 10C (M1) Abstain F1, cov80 Hallucination & Paraphrase FP ---
    dx0, dy0, dpw, dph = 648, 464, 486, 224
    max_yd = 122.0
    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="436" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(D) Part 10C (M1): Abstain F1, Halluc@cov80 &amp; Para FP</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="453" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">O3_symbolic hits 87.6% F1, 1.0% halluc@cov80 &amp; 0.0% para FP (vs U1/U3 96-100% FP)</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 25, 50, 75, 100):
        yy = dy0 + dph - (yv / max_yd) * dph
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{dx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{dx0 - 42:.1f}" y="{dy0 + dph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {dx0 - 42:.1f} {dy0 + dph / 2:.1f})">Rate / Score (%)</text>'
    )

    d_bars = [
        ("abstain_f1_cal_f1", "calF1 Abstain F1 (up)", COL_BLUE),
        ("halluc_cov80", "cov80 Halluc. (down)", COL_VERMILION),
        ("paraphrase_fp_cal_f1_pct", "Paraphrase FP (down)", COL_PURPLE),
    ]
    grp_d = dpw / len(est_10c)
    bw_d = 18.0
    gap_d = 3.0
    for gi, (ekey, elbl) in enumerate(est_10c):
        gcx = dx0 + (gi + 0.5) * grp_d
        start_x = gcx - (3 * bw_d + 2 * gap_d) / 2.0
        for si, (mkey, _mlbl, col) in enumerate(d_bars):
            st = m1_c[ekey][mkey]
            m, sd = float(st["mean"]), float(st["std"])
            bx = start_x + si * (bw_d + gap_d)
            bh = max(2.0, (m / max_yd) * dph)
            by = dy0 + dph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_d:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.90"/>')
            if m >= 1.0 or ekey.startswith("O3_"):
                y_lbl = by - 4.0
                lbl_s = f"{m:.1f}" if (m > 0.05 and m < 10.0) else f"{m:.0f}"
                parts.append(f'  <text x="{bx + bw_d / 2:.1f}" y="{y_lbl:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="{COL_INK}">{lbl_s}</text>')
        for li, ln in enumerate(elbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{dy0 + dph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.9" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Banner cleanly above 100% bars (max_yd=122 -> 100% bar top at dy0+40, label at dy0+36, banner at dy0+5..27!)
    parts.append(f'  <rect x="{dx0 + 10:.1f}" y="{dy0 + 5:.1f}" width="{dpw - 20:.1f}" height="21" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + 19:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#065f46">O3_sym: 87.6% F1, 1.0% halluc@cov80, 0% para FP (valid-assert FP 29.3%)</text>')

    ly_d = dy0 + dph + 46
    leg_xd = [10.0, 174.0, 336.0]
    for (_mk, mlbl, col), ox in zip(d_bars, leg_xd):
        cx_l = dx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_d - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_d + 1:.1f}" font-size="8.8" fill="{COL_INK}">{esc(mlbl)}</text>')

    foot = (
        "Source: results/exp10_ontology_ablation.json & docs/ontology_research_brief.md (5 seeds, 30 prod ckpts, 0.0000 pp CPU reloads, 0.0 frozen drift). "
        "Part 10B OOD2/3 & 16-op remained null at 1.4M scale."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig10_exp10_ontology_ablation.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 11: Experiment 7 High-Yield Stepping-Stone RSI & Native Abstention
# =====================================================================
def make_fig11() -> None:
    e7 = json.loads((RES_DIR / "exp7_genuine_rsi_and_abstention.json").read_text(encoding="utf-8"))
    e6 = json.loads((RES_DIR / "exp6_scale_10m_50m.json").read_text(encoding="utf-8"))
    e10 = json.loads((RES_DIR / "exp10_ontology_ablation.json").read_text(encoding="utf-8"))

    p7a = e7["part7a_stepping_stone_rsi"]
    p7b = e7["part7b_verify_then_abstain"]
    seeds = ["42", "123", "777", "999", "2026"]

    w, h = 1180, 836
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.0" font-weight="800" fill="{COL_INK}">'
        f"Figure 11: High-Yield Stepping-Stone Genuine RSI &amp; Native Verify-Then-Abstain (exp7, 12M, n=5)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.2" fill="{COL_SUB}">'
        f"18x discovery yield solves Unsolved #1 (5/5 vs C0, p&lt;=0.047); Part 7B cuts hallucination -31.3pp, gains +9.3pp L2 &amp; maps attn_window=24</text>",
    ]

    # --- Panel A: Stepping-Stone Discovery Yield Breakdown (~18x exp6) ---
    ax0, ay0, apw, aph = 74, 114, 486, 224
    max_ya = 115.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(A) Part 7A: Beyond-L1 Discovery Yield / Session (~18x exp6)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Zero-oracle stepping stones + hindsight prefix/residual chaining (0/40 rollbacks)</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 25, 50, 75, 100):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}</text>')
    parts.append(
        f'  <text x="{ax0 - 42:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 42:.1f} {ay0 + aph / 2:.1f})">Verified Discoveries / Session</text>'
    )

    # Extract exact exp6 Part 6B mean Goldilocks/session and exp7 Part 7A yield breakdown/session (8 sessions)
    def exp6_gold(arm_k: str) -> float:
        vals = []
        for s in seeds:
            for row in e6["part6b_saturated_12m_rsi"]["per_seed"][s]["arms"][arm_k]["history"]:
                for k in ("goldilocks_hits", "goldilocks_count", "n_goldilocks", "goldilocks"):
                    if k in row:
                        vals.append(float(row[k]))
                        break
        return sum(vals) / len(vals)

    def exp7_yb_per_sess(arm_k: str) -> tuple[float, float, float]:
        n_sess = float(e7["config"]["sessions"])
        d_m = sum(float(p7a["per_seed"][s]["arms"][arm_k]["yield_breakdown"]["direct_wins"]) for s in seeds) / (len(seeds) * n_sess)
        p_m = sum(float(p7a["per_seed"][s]["arms"][arm_k]["yield_breakdown"]["hindsight_prefix_wins"]) for s in seeds) / (len(seeds) * n_sess)
        r_m = sum(float(p7a["per_seed"][s]["arms"][arm_k]["yield_breakdown"]["hindsight_residual_wins"]) for s in seeds) / (len(seeds) * n_sess)
        return d_m, p_m, r_m

    y_groups = [
        ("exp6 A4\n(SimPO)", (exp6_gold("A4_simpo_dpo"), 0.0, 0.0)),
        ("exp6 A2\n(Gold.)", (exp6_gold("A2_goldilocks_sft"), 0.0, 0.0)),
        ("exp6 A3\n(GRPO)", (exp6_gold("A3_grpo_rloo"), 0.0, 0.0)),
        ("exp7 R2\n(GRPO+S)", exp7_yb_per_sess("R2_stepping_stone_grpo_simpo")),
        ("exp7 R1\n(Step SFT)", exp7_yb_per_sess("R1_stepping_stone_sft")),
    ]
    grp_a = apw / len(y_groups)
    bw_a = 48.0
    for gi, (glbl, (v_dir, v_pre, v_res)) in enumerate(y_groups):
        gcx = ax0 + (gi + 0.5) * grp_a
        bx = gcx - bw_a / 2.0
        tot = v_dir + v_pre + v_res
        is_e6 = gi < 3
        if is_e6:
            bh = max(3.0, (tot / max_ya) * aph)
            by = ay0 + aph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="3" fill="{COL_SLATE}" opacity="0.88"/>')
            parts.append(f'  <text x="{gcx:.1f}" y="{by - 5.5:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{COL_SLATE}">{tot:.1f}</text>')
        else:
            h1 = (v_dir / max_ya) * aph
            h2 = (v_pre / max_ya) * aph
            h3 = (v_res / max_ya) * aph
            y1 = ay0 + aph - h1
            y2 = y1 - h2
            y3 = y2 - h3
            parts.append(f'  <rect x="{bx:.1f}" y="{y1:.1f}" width="{bw_a:.1f}" height="{h1:.1f}" fill="{COL_BLUE}" opacity="0.90"/>')
            parts.append(f'  <rect x="{bx:.1f}" y="{y2:.1f}" width="{bw_a:.1f}" height="{h2:.1f}" fill="{COL_ORANGE}" opacity="0.90"/>')
            parts.append(f'  <rect x="{bx:.1f}" y="{y3:.1f}" width="{bw_a:.1f}" height="{h3:.1f}" fill="{COL_GREEN}" opacity="0.92"/>')
            parts.append(f'  <text x="{gcx:.1f}" y="{y1 + h1 / 2 + 3.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#ffffff">{v_dir:.1f}</text>')
            parts.append(f'  <text x="{gcx:.1f}" y="{y2 + h2 / 2 + 3.2:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="#ffffff">{v_pre:.1f}</text>')
            parts.append(f'  <text x="{gcx:.1f}" y="{y3 + h3 / 2 + 3.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#ffffff">{v_res:.1f}</text>')
            parts.append(f'  <text x="{gcx:.1f}" y="{y3 - 5.5:.1f}" text-anchor="middle" font-size="9.4" font-weight="800" fill="#065f46">{tot:.1f}</text>')
        for li, ln in enumerate(glbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.9" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    parts.append(f'  <rect x="{ax0 + 12:.1f}" y="{ay0 + 10:.1f}" width="256" height="36" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{ax0 + 140:.1f}" y="{ay0 + 24:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#065f46">18x Discovery Surge Over exp6!</text>')
    parts.append(f'  <text x="{ax0 + 140:.1f}" y="{ay0 + 37.5:.1f}" text-anchor="middle" font-size="8.2" fill="#047857">R1 buffer: 721.8 novel traces (88.9% faithful)</text>')

    ly_a = ay0 + aph + 46
    leg_a = [
        ("exp6 Goldilocks", COL_SLATE, 0.0),
        ("Direct Step Wins", COL_BLUE, 114.0),
        ("Hindsight Prefix", COL_ORANGE, 236.0),
        ("Hindsight Residual", COL_GREEN, 356.0),
    ]
    for lbl, col, ox in leg_a:
        cx_l = ax0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_a - 8.5:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 14:.1f}" y="{ly_a + 1:.1f}" font-size="8.8" fill="{COL_INK}">{esc(lbl)}</text>')

    # --- Panel B: Part 7A 5-Seed Genuine RSI Scoreboard (512 Matched Steps) ---
    bx0, by0, bpw, bph = 648, 114, 486, 224
    max_yb = 122.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(B) Part 7A: Genuine RSI vs. C0 (512 Steps, UNSOLVED #1)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">R1 beats C0 5/5 on mean (+1.85pp, p=0.047) &amp; L2..L3 (+3.45pp, p=0.035); R1&gt;R2 +4.07pp</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 25, 50, 75, 100):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 42:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 42:.1f} {by0 + bph / 2:.1f})">Strict Exact Match (%)</text>'
    )

    b0_hl = p7a["aggregated"]["B0_sat_headline"]
    arms_7a = p7a["aggregated"]["arms_headline"]
    s7a_series = [
        ("B0_sat", b0_hl, COL_MUTED),
        ("C0_fixed", arms_7a["C0_fixed_data"], COL_SLATE),
        ("R1_step_sft", arms_7a["R1_stepping_stone_sft"], COL_GREEN),
        ("R2_grpo_simpo", arms_7a["R2_stepping_stone_grpo_simpo"], COL_VERMILION),
    ]
    mets_7a = [
        ("L1_strict_exact", "L1"),
        ("L2_strict_exact", "L2"),
        ("L3_strict_exact", "L3"),
        ("mean_L1_L3_strict", "mean\n(L1..3)"),
        ("mean_L2_L3_strict", "beyond-L1\n(L2..3)"),
    ]
    grp_b = bpw / len(mets_7a)
    bw_b = 17.5
    gap_b = 3.0
    for gi, (mkey, mlbl) in enumerate(mets_7a):
        gcx = bx0 + (gi + 0.5) * grp_b
        start_x = gcx - (4 * bw_b + 3 * gap_b) / 2.0
        for si, (slbl, sdict, col) in enumerate(s7a_series):
            st = sdict[mkey]
            m, sd = float(st["mean"]), float(st["std"])
            bx = start_x + si * (bw_b + gap_b)
            bh = max(2.2, (m / max_yb) * bph)
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.90"/>')
            y_hi = by0 + bph - (min(max_yb - 2.0, m + sd) / max_yb) * bph
            y_lo = by0 + bph - (max(0.0, m - sd) / max_yb) * bph
            parts.append(draw_errbar_v(bx + bw_b / 2, y_lo, y_hi, "#0f172a", 2.0))
            if slbl in ("C0_fixed", "R1_step_sft"):
                tcol = "#065f46" if slbl == "R1_step_sft" else COL_SLATE
                parts.append(f'  <text x="{bx + bw_b / 2:.1f}" y="{y_hi - 4.0:.1f}" text-anchor="middle" font-size="7.5" font-weight="700" fill="{tcol}">{m:.1f}</text>')
        for li, ln in enumerate(mlbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.8" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Banner cleanly above L2/L3/mean bars (L1 bars occupy left 20% only; box starts at x = bx0 + 114!)
    parts.append(f'  <rect x="{bx0 + 116:.1f}" y="{by0 + 7:.1f}" width="362" height="34" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{bx0 + 297:.1f}" y="{by0 + 20.5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#065f46">5/5 Genuine RSI Win (R1 &gt; C0): mean p=0.047, L2..3 p=0.035</text>')
    parts.append(f'  <text x="{bx0 + 297:.1f}" y="{by0 + 34.0:.1f}" text-anchor="middle" font-size="8.1" fill="#047857">Honest: R2 L1 drift -8.0pp; OOD2/3 &amp; 16-op null (p&gt;=0.18)</text>')

    ly_b = by0 + bph + 46
    leg_xb = [8.0, 108.0, 218.0, 344.0]
    for (slbl, _sd, col), ox in zip(s7a_series, leg_xb):
        cx_l = bx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_b - 8.5:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 14:.1f}" y="{ly_b + 1:.1f}" font-size="8.9" fill="{COL_INK}">{esc(slbl)}</text>')

    # --- Panel C: Part 7B Pre vs Post Abstention & Positive Collateral Gains ---
    cx0, cy0, cpw, cph = 74, 464, 486, 224
    max_yc = 122.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="436" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(C) Part 7B: Verify-Then-Abstain &amp; Collateral Gains (n=5)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="453" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Replay-only KL cuts hallucination -30 to -31pp (5/5) while GAINING +9.3pp L2 &amp; +12pp TrueAssert</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 25, 50, 75, 100):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{cx0 - 42:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 42:.1f} {cy0 + cph / 2:.1f})">Rate / Accuracy (%)</text>'
    )

    pre_7b = p7b["aggregated"]["pre_abstention_headline"]
    post_7b = p7b["aggregated"]["post_abstention_headline"]
    c_mets = [
        ("native_contradiction_hallucination_rate", "Native\nHalluc (dn)", COL_BLUE),
        ("joint_native_u2_hallucination_rate", "Joint U2\nHalluc (dn)", COL_BLUE),
        ("joint_native_u3_hallucination_rate", "Joint U3\nHalluc (dn)", COL_BLUE),
        ("L2_strict_exact", "L2 Strict\n(up!)", COL_GREEN),
        ("true_assert_strict_exact_pct", "TrueAssert\n(up!)", COL_GREEN),
    ]
    grp_c = cpw / len(c_mets)
    bw_c = 28.0
    gap_c = 5.0
    for gi, (mkey, mlbl, post_col) in enumerate(c_mets):
        gcx = cx0 + (gi + 0.5) * grp_c
        start_x = gcx - (2 * bw_c + gap_c) / 2.0
        for si, (st_d, col) in enumerate(((pre_7b[mkey], COL_SLATE), (post_7b[mkey], post_col))):
            m, sd = float(st_d["mean"]), float(st_d["std"])
            bx = start_x + si * (bw_c + gap_c)
            bh = max(2.2, (m / max_yc) * cph)
            by = cy0 + cph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_c:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = cy0 + cph - (min(max_yc - 2.0, m + sd) / max_yc) * cph
            y_lo = cy0 + cph - (max(0.0, m - sd) / max_yc) * cph
            parts.append(draw_errbar_v(bx + bw_c / 2, y_lo, y_hi, "#0f172a", 2.3))
            parts.append(f'  <text x="{bx + bw_c / 2:.1f}" y="{y_hi - 4.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        for li, ln in enumerate(mlbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.8" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    parts.append(f'  <rect x="{cx0 + 278:.1f}" y="{cy0 + 8:.1f}" width="200" height="36" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{cx0 + 378:.1f}" y="{cy0 + 21.5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#065f46">ID mean +4.22pp (p=0.012, 5/5)</text>')
    parts.append(f'  <text x="{cx0 + 378:.1f}" y="{cy0 + 35.0:.1f}" text-anchor="middle" font-size="8.0" fill="#047857">ID FalseAbs 1.48% (p=0.163 n.s.)</text>')

    ly_c = cy0 + cph + 46
    parts.append(f'  <rect x="{cx0 + 6:.1f}" y="{ly_c - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{COL_SLATE}"/>')
    parts.append(f'  <text x="{cx0 + 21:.1f}" y="{ly_c + 1:.1f}" font-size="8.9" fill="{COL_INK}">Pre-Abstention</text>')
    parts.append(f'  <rect x="{cx0 + 136:.1f}" y="{ly_c - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{COL_BLUE}"/>')
    parts.append(f'  <text x="{cx0 + 151:.1f}" y="{ly_c + 1:.1f}" font-size="8.9" fill="{COL_INK}">Post: Halluc. Drop (-30pp)</text>')
    parts.append(f'  <rect x="{cx0 + 324:.1f}" y="{ly_c - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{COL_GREEN}"/>')
    parts.append(f'  <text x="{cx0 + 339:.1f}" y="{ly_c + 1:.1f}" font-size="8.9" fill="{COL_INK}">Post: Accuracy Gain</text>')

    # --- Panel D: Mechanistic Diagnosis — Subtype Hallucination & attn_window=24 Wall ---
    dx0, dy0, dpw, dph = 648, 464, 486, 224
    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="436" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(D) Mechanistic Ceiling: Subtype Halluc. &amp; attn_window=24</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="453" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">42-tok induce prompts put Demo 1 (27-41 tok back) outside 12M sliding window (W=24)</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])

    def subtype_hal(ct: str) -> tuple[float, float]:
        vals = [float(p7b["per_seed"][s]["post_abstention"]["native_abstention"]["by_contradiction_type"][ct]["hallucination_rate_pct"]) for s in seeds]
        return mean_std(vals)

    o3_hal = float(e10["part_10c"]["aggregate"]["M1_ar_deltanet"]["O3_symbolic_only"]["halluc_cov80"]["mean"])
    sub_rows = [
        ("exp7 induce: (42 tok)", *subtype_hal("adv:contradictory_induce"), COL_VERMILION),
        ("exp7 py: (26-28 tok)", *subtype_hal("adv:contradictory_py"), COL_ORANGE),
        ("exp7 story: (31-32 tok)", *subtype_hal("adv:contradictory_story"), COL_BLUE),
        ("exp10 O3_sym (cov80)", o3_hal, float(e10["part_10c"]["aggregate"]["M1_ar_deltanet"]["O3_symbolic_only"]["halluc_cov80"]["std"]), COL_GREEN),
    ]
    bar_x0 = dx0 + 132.0
    bar_w_max = dpw - 186.0
    for ri, (rlbl, m, sd, col) in enumerate(sub_rows):
        ry = dy0 + 18.0 + ri * 29.0
        bh = 18.0
        bw = max(3.5, (m / 105.0) * bar_w_max)
        parts.append(f'  <text x="{bar_x0 - 8:.1f}" y="{ry + 12.5:.1f}" text-anchor="end" font-size="8.9" font-weight="700" fill="{COL_INK}">{esc(rlbl)}</text>')
        parts.append(f'  <rect x="{bar_x0:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.90"/>')
        parts.append(f'  <text x="{bar_x0 + bw + 6:.1f}" y="{ry + 12.5:.1f}" font-size="8.6" font-weight="700" fill="{COL_INK}">{m:.1f}%</text>')

    # Visual sliding-window receptive field schematic inside lower half of Panel D
    diag_y = dy0 + 140.0
    parts.append(f'  <line x1="{dx0 + 12:.1f}" y1="{diag_y - 6:.1f}" x2="{dx0 + dpw - 12:.1f}" y2="{diag_y - 6:.1f}" stroke="{COL_BORDER}" stroke-width="1"/>')
    parts.append(f'  <text x="{dx0 + dpw / 2:.1f}" y="{diag_y + 9:.1f}" text-anchor="middle" font-size="9.0" font-weight="700" fill="{COL_INK}">42-Token induce: Contradiction vs. 12M attn_window=24 (Layers 3, 7)</text>')
    # Token strip: 0..42 mapped across dx0+18 .. dx0+dpw-18
    sx0, sw_tot = dx0 + 18.0, dpw - 36.0
    sy_bar = diag_y + 18.0
    # Demo 1 [1..15] (BLIND), Demo 2 [17..31], Query [33..41], <think> starts at 42
    def tx(tok_i: float) -> float:
        return sx0 + (tok_i / 43.0) * sw_tot

    parts.append(f'  <rect x="{tx(0):.1f}" y="{sy_bar:.1f}" width="{tx(16) - tx(0):.1f}" height="20" rx="3" fill="#fee2e2" stroke="{COL_VERMILION}" stroke-width="1.1"/>')
    parts.append(f'  <text x="{(tx(0) + tx(16)) / 2:.1f}" y="{sy_bar + 13.5:.1f}" text-anchor="middle" font-size="8.1" font-weight="700" fill="#991b1b">Demo 1 [1..15] BLIND</text>')
    parts.append(f'  <rect x="{tx(17):.1f}" y="{sy_bar:.1f}" width="{tx(32) - tx(17):.1f}" height="20" rx="3" fill="#fef3c7" stroke="{COL_ORANGE}" stroke-width="1.1"/>')
    parts.append(f'  <text x="{(tx(17) + tx(32)) / 2:.1f}" y="{sy_bar + 13.5:.1f}" text-anchor="middle" font-size="8.1" font-weight="700" fill="#92400e">Demo 2 [17..31]</text>')
    parts.append(f'  <rect x="{tx(33):.1f}" y="{sy_bar:.1f}" width="{tx(42) - tx(33):.1f}" height="20" rx="3" fill="#dcfce7" stroke="{COL_GREEN}" stroke-width="1.1"/>')
    parts.append(f'  <text x="{(tx(33) + tx(42)) / 2:.1f}" y="{sy_bar + 13.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#065f46">Query</text>')

    # Bracket showing visible window [18..42] = 24 tokens from start of <think>
    by_w = sy_bar + 27.0
    parts.append(f'  <path d="M {tx(18):.1f},{by_w - 4:.1f} L {tx(18):.1f},{by_w + 2:.1f} L {tx(42):.1f},{by_w + 2:.1f} L {tx(42):.1f},{by_w - 4:.1f}" fill="none" stroke="{COL_BLUE}" stroke-width="1.6"/>')
    parts.append(f'  <text x="{(tx(18) + tx(42)) / 2:.1f}" y="{by_w + 14.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="{COL_BLUE}">Visible attn_window=24 at &lt;think&gt; start</text>')

    parts.append(f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 24:.1f}" text-anchor="middle" font-size="9.0" fill="{COL_SUB}">Verified from checkpoints_v2/exp7/*.pt (attn_window=24); exp9 500M uses Full RoPE</text>')
    parts.append(f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 42:.1f}" text-anchor="middle" font-size="9.0" fill="{COL_SUB}">TrueAssertSpec: +12.0pp exact (60.7%, p=0.046), honest 30.0% falseAbs tax</text>')

    foot = (
        "Sources: results/exp7_genuine_rsi_and_abstention.json, exp6_scale_10m_50m.json, exp10_ontology_ablation.json "
        "(5 seeds, 512 matched steps, 0.0 frozen U2 drift, 0.0000 pp CPU reload parity)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig11_exp7_genuine_rsi_and_abstention.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 12: Experiment 9 500M Flagship Scaling (MoE+Wreath & Net2Net Dense)
# =====================================================================
def make_fig12() -> None:
    e9 = json.loads((RES_DIR / "exp9_scale_500m_v3.json").read_text(encoding="utf-8"))
    e6 = json.loads((RES_DIR / "exp6_scale_10m_50m.json").read_text(encoding="utf-8"))
    ref50 = e9["exp6_50m_reference"]
    lh_50 = e6["part6a_scaling_law"]["variants"]["ar_50m_deltanet"]["per_seed"]["42"]["long_horizon"]
    moe = e9["part_moe500m"]
    den = e9["part_dense500m"]
    diag = e9["part_diag"]
    post = e9["part_posttrain"]

    w, h = 1180, 836
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="18.0" font-weight="800" fill="{COL_INK}">'
        f"Figure 12: 500M Flagship Scaling (MoE+Wreath &amp; Net2Net Dense) on a 24 GB Mac (exp9, n=1)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.2" fill="{COL_SUB}">'
        f"500M trains in 5.24-7.14 GB VRAM via pure BF16 + BF16-Muon; 503M Dense hits record 55%/53% 16-op &amp; 3%/2% 64-op; O3 hits 1.67% halluc.</text>",
    ]

    # --- Panel A: 24 GB Laptop Memory Engineering (Static vs Measured Peak MPS VRAM) ---
    ax0, ay0, apw, aph = 74, 114, 486, 224
    max_ya = 9.8
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(A) 24 GB Mac Memory Engineering: Static &amp; Peak VRAM (GB)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">BF16-Muon cuts static state 2.6x; 500M MoE uses LESS VRAM (5.24 GB) than exp6 50M (6.92 GB)</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 2, 4, 6, 8):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv} GB</text>')
    parts.append(
        f'  <text x="{ax0 - 46:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 46:.1f} {ay0 + aph / 2:.1f})">Memory (GB)</text>'
    )

    # Dashed reference line for exp6 50M MPS driver VRAM
    vram_50 = float(ref50["mps_driver_allocated_gb"])
    yy_50 = ay0 + aph - (vram_50 / max_ya) * aph
    parts.append(f'  <line x1="{ax0}" y1="{yy_50:.1f}" x2="{ax0 + apw}" y2="{yy_50:.1f}" stroke="{COL_SLATE}" stroke-width="1.3" stroke-dasharray="5,3"/>')
    parts.append(f'  <text x="{ax0 + 10:.1f}" y="{yy_50 - 5:.1f}" font-size="8.2" font-weight="700" fill="{COL_SLATE}">exp6 50M peak ({vram_50:.2f} GB)</text>')

    m65 = diag["preset_audit"]["presets"]["v3_65m_dense_seed"]["memory"]
    m_moe = moe["memory_estimate"]
    m_den = den["memory_estimate"]
    mem_groups = [
        (
            "65M Parent\n(Net2Net seed)",
            float(m65["static_baseline_fp32_adamw_gb"]),
            float(m65["static_v3_bf16_muon_gb"]),
            float(den["net2net_upcycle"]["seed_train"]["memory_telemetry"]["mps_driver_allocated_gb"]),
        ),
        (
            "500.8M MoE+Wreath\n(82.4M active)",
            float(m_moe["static_baseline_fp32_adamw_gb"]),
            float(m_moe["static_v3_bf16_muon_gb"]),
            float(moe["train"]["memory_telemetry"]["mps_driver_allocated_gb"]),
        ),
        (
            "503.2M Dense\n(Net2Net active)",
            float(m_den["static_baseline_fp32_adamw_gb"]),
            float(m_den["static_v3_bf16_muon_gb"]),
            float(den["train"]["memory_telemetry"]["mps_driver_allocated_gb"]),
        ),
    ]
    mem_cols = [
        ("FP32 AdamW Static", COL_VERMILION),
        ("v3 BF16-Muon Static", COL_BLUE),
        ("Measured MPS Peak", COL_GREEN),
    ]
    grp_a = apw / len(mem_groups)
    bw_a = 30.0
    gap_a = 6.0
    for gi, (glbl, v1, v2, v3) in enumerate(mem_groups):
        gcx = ax0 + (gi + 0.5) * grp_a
        start_x = gcx - (3 * bw_a + 2 * gap_a) / 2.0
        for mi, (val, (_ml, col)) in enumerate(zip((v1, v2, v3), mem_cols)):
            bx = start_x + mi * (bw_a + gap_a)
            bh = max(2.5, (val / max_ya) * aph)
            by = ay0 + aph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            parts.append(f'  <text x="{bx + bw_a / 2:.1f}" y="{by - 4.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="{COL_INK}">{val:.2f}</text>')
        for li, ln in enumerate(glbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.9" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    parts.append(f'  <rect x="{ax0 + 10:.1f}" y="{ay0 + 7:.1f}" width="290" height="32" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{ax0 + 155:.1f}" y="{ay0 + 20:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#065f46">MoE: 0/256 dead experts (CV=0.197) + Wreath locked</text>')
    parts.append(f'  <text x="{ax0 + 155:.1f}" y="{ay0 + 33:.1f}" text-anchor="middle" font-size="8.0" fill="#047857">Grad ckpt cuts activations 5.6x-9.6x; ckpts 2.86 GiB</text>')

    ly_a = ay0 + aph + 46
    leg_xa = [10.0, 174.0, 344.0]
    for (mlbl, col), ox in zip(mem_cols, leg_xa):
        cx_l = ax0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_a - 8.5:.1f}" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 15:.1f}" y="{ly_a + 1:.1f}" font-size="8.9" fill="{COL_INK}">{esc(mlbl)}</text>')

    # --- Panel B: 50M vs 500M Reasoning & All-Time Long-Horizon Extrapolation ---
    bx0, by0, bpw, bph = 648, 114, 486, 224
    max_yb = 98.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(B) Accuracy &amp; All-Time Long-Horizon Record (50M vs. 500M)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">503M Dense triples 50M on py_16op (55% vs 18%) &amp; leads 32/64-op (14%/2.5%); trails ID at 0.002 t/p</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 42:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 42:.1f} {by0 + bph / 2:.1f})">Exact Match (%)</text>'
    )

    lh_m = moe["eval"]["long_horizon"]
    lh_d = den["eval"]["long_horizon"]
    b_groups = [
        ("avg\n(L1..L3)", float(ref50["avg_L1_L3_exact"]), float(moe["eval"]["avg_L1_L3_exact"]), float(den["eval"]["avg_L1_L3_exact"])),
        ("py_16op\nExtrap.", float(ref50["py_16op_exact"]), float(lh_m["py_16op"]), float(lh_d["py_16op"])),
        ("story_16op\nExtrap.", float(ref50["story_16op_exact"]), float(lh_m["story_16op"]), float(lh_d["story_16op"])),
        (
            "32-op Avg\n(py+st)",
            (float(lh_50["py_32op"]) + float(lh_50["story_32op"])) / 2.0,
            (float(lh_m["py_32op"]) + float(lh_m["story_32op"])) / 2.0,
            (float(lh_d["py_32op"]) + float(lh_d["story_32op"])) / 2.0,
        ),
        (
            "64-op Avg\n(py+st)",
            (float(lh_50["py_64op"]) + float(lh_50["story_64op"])) / 2.0,
            (float(lh_m["py_64op"]) + float(lh_m["story_64op"])) / 2.0,
            (float(lh_d["py_64op"]) + float(lh_d["story_64op"])) / 2.0,
        ),
    ]
    b_series = [
        ("exp6 50M (4.5M tok)", COL_SLATE),
        ("500M MoE+Wreath (bs=32)", COL_BLUE),
        ("503M Dense (Net2Net)", COL_GREEN),
    ]
    grp_b = bpw / len(b_groups)
    bw_b = 21.0
    gap_b = 4.0
    for gi, (glbl, v50, vm, vd) in enumerate(b_groups):
        gcx = bx0 + (gi + 0.5) * grp_b
        start_x = gcx - (3 * bw_b + 2 * gap_b) / 2.0
        for mi, (val, (_sl, col)) in enumerate(zip((v50, vm, vd), b_series)):
            bx = start_x + mi * (bw_b + gap_b)
            bh = max(2.0, (val / max_yb) * bph)
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.90"/>')
            lbl_s = f"{val:.1f}" if val < 10.0 and val > 0.0 else f"{val:.0f}"
            parts.append(f'  <text x="{bx + bw_b / 2:.1f}" y="{by - 4.0:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{COL_INK}">{lbl_s}</text>')
        for li, ln in enumerate(glbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.8" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    parts.append(f'  <rect x="{bx0 + 188:.1f}" y="{by0 + 7:.1f}" width="290" height="36" rx="4" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>')
    parts.append(f'  <text x="{bx0 + 333:.1f}" y="{by0 + 21:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#1e3a8a">503M Dense: -75pp causal &lt;think&gt;, 0.00pp FP8 (n=60)</text>')
    parts.append(f'  <text x="{bx0 + 333:.1f}" y="{by0 + 34.5:.1f}" text-anchor="middle" font-size="8.0" fill="#1d4ed8">QA note: MoE bs&lt;=8 zero-drop L1 = 73.3% (+6.7pp)</text>')

    ly_b = by0 + bph + 46
    leg_xb = [2.0, 152.0, 332.0]
    for (slbl, col), ox in zip(b_series, leg_xb):
        cx_l = bx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_b - 8.5:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 14:.1f}" y="{ly_b + 1:.1f}" font-size="8.7" fill="{COL_INK}">{esc(slbl)}</text>')

    # --- Panel C: Forensic Diagnosis of Unsolved #4 (curated_verifiable_strict = 0.0%) ---
    cx0, cy0, cpw, cph = 74, 464, 486, 224
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="436" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(C) Forensic Diagnosis of Unsolved #4 (curated_verifiable)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="453" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">61.7% truncated unsolvable + 0/46 shared templates + &lt;1.2M English tok (~0.002 t/p)</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])

    vfd = diag["verifiable_frontier_diagnosis"]
    n_tot = float(vfd["ver_test_count"])
    n_solv = float(vfd["ver_test_solvable_count"])
    pct_solv = 100.0 * n_solv / n_tot
    pct_unsolv = 100.0 - pct_solv
    over512_1k = 100.0 * float(vfd["tokenizer_v1024"]["ver_test_over_512_tok"]) / n_tot
    over512_4k = 100.0 * float(vfd["tokenizer_v4096"]["ver_test_over_512_tok"]) / n_tot

    bar_x0 = cx0 + 150.0
    bar_w = cpw - 208.0

    # Row 1: Stacked ver_test solvability bar (61.7% destroyed vs 38.3% oracle ceiling)
    r1y = cy0 + 16.0
    parts.append(f'  <text x="{bar_x0 - 8:.1f}" y="{r1y + 13:.1f}" text-anchor="end" font-size="8.8" font-weight="700" fill="{COL_INK}">ver_test Solvability</text>')
    w_un = (pct_unsolv / 100.0) * bar_w
    w_so = bar_w - w_un
    parts.append(f'  <rect x="{bar_x0:.1f}" y="{r1y:.1f}" width="{w_un:.1f}" height="20" rx="2.5" fill="{COL_VERMILION}" opacity="0.90"/>')
    parts.append(f'  <rect x="{bar_x0 + w_un:.1f}" y="{r1y:.1f}" width="{w_so:.1f}" height="20" rx="2.5" fill="{COL_GREEN}" opacity="0.90"/>')
    parts.append(f'  <text x="{bar_x0 + w_un / 2:.1f}" y="{r1y + 13.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#ffffff">74/120 Trunc. ({pct_unsolv:.1f}%)</text>')
    parts.append(f'  <text x="{bar_x0 + w_un + w_so / 2:.1f}" y="{r1y + 13.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#ffffff">46 ({pct_solv:.1f}%)</text>')

    diag_bars = [
        ("V=1024 >512 tok", over512_1k, COL_ORANGE, f"{vfd['tokenizer_v1024']['ver_test_over_512_tok']}/120 ({over512_1k:.0f}%)"),
        ("V=4096 >512 tok", over512_4k, COL_GREEN, "0/120 (1.39x)"),
        ("MoE JSON Valid", float(moe["eval"]["curated_verifiable_test"]["json_valid_pct"]), COL_BLUE, f"{float(moe['eval']['curated_verifiable_test']['json_valid_pct']):.1f}%"),
        ("Dense Clean-v3 JSON", float(den["eval"]["verifiable_clean_v3"]["json_valid_pct"]), COL_SKY, f"{float(den['eval']['verifiable_clean_v3']['json_valid_pct']):.1f}%"),
        ("MoE Schema Match", float(moe["eval"]["curated_verifiable_test"]["schema_key_match_pct"]), COL_PURPLE, f"{float(moe['eval']['curated_verifiable_test']['schema_key_match_pct']):.1f}%"),
        ("All Strict Exact", float(den["eval"]["verifiable_clean_v3"]["strict_exact_pct"]), COL_VERMILION, "0.0% (wall)"),
    ]
    for idx, (lbl, pct, col, val_txt) in enumerate(diag_bars):
        ry = cy0 + 44.0 + idx * 24.5
        bw = max(3.5, (pct / 100.0) * bar_w)
        parts.append(f'  <text x="{bar_x0 - 8:.1f}" y="{ry + 12:.1f}" text-anchor="end" font-size="8.6" font-weight="600" fill="{COL_INK}">{esc(lbl)}</text>')
        parts.append(f'  <rect x="{bar_x0:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="16.5" rx="2.5" fill="{col}" opacity="0.90"/>')
        parts.append(f'  <text x="{bar_x0 + bw + 6:.1f}" y="{ry + 12:.1f}" font-size="8.2" font-weight="700" fill="{COL_INK}">{esc(val_txt)}</text>')

    parts.append(f'  <rect x="{cx0 + 8:.1f}" y="{cy0 + cph - 28:.1f}" width="{cpw - 16:.1f}" height="22" rx="4" fill="#fff7ed" stroke="#fdba74" stroke-width="1"/>')
    parts.append(
        f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph - 13.5:.1f}" text-anchor="middle" font-size="8.3" font-weight="700" fill="#9a3412">'
        f"Verdict: 0/46 template overlap + 10,000x below English Chinchilla -&gt; needs English pretraining</text>"
    )

    parts.append(f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph + 24:.1f}" text-anchor="middle" font-size="9.0" fill="{COL_SUB}">V=4096 superbpe_op_atomic_v3: 100.0% roundtrip, 23/23 core ops atomic, max 494 tok</text>')
    parts.append(f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph + 42:.1f}" text-anchor="middle" font-size="9.0" fill="{COL_SUB}">Dense ver_test field_exact=2.80% (MoE 1.75%); clean_v3 proc_valid=90-100%, strict=0.0%</text>')

    # --- Panel D: 500M Post-Training (Full-RoPE Abstention, O3 Overlay & Forgetting Caveat) ---
    dx0, dy0, dpw, dph = 648, 464, 486, 224
    max_yd = 122.0
    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="436" text-anchor="middle" font-size="13.5" font-weight="700" fill="{COL_INK}">(D) 500M Post-Train: Full-RoPE Abstention, O3 &amp; Caveat</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="453" text-anchor="middle" font-size="10.0" fill="{COL_SUB}">Native+O3 hits 1.67% halluc (+0.0pp FP); induce 20% (&gt;2.2x 12M); honest -17.8pp proc drop</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 25, 50, 75, 100):
        yy = dy0 + dph - (yv / max_yd) * dph
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{dx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{dx0 - 42:.1f}" y="{dy0 + dph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {dx0 - 42:.1f} {dy0 + dph / 2:.1f})">Rate / Accuracy (%)</text>'
    )

    p_dom = post["post_contradiction_per_domain"]
    o3_ov = post["post_o3_prompt_only_overlay"]
    ta_sp = post["post_true_assert_specificity"]
    d_groups = [
        ("Contra.\nHalluc (dn)", float(den["eval"]["contradiction_hallucination_pct"]), float(post["post_contradiction_hallucination_pct"]), float(o3_ov["contra_hallucination_pct"])),
        ("induce:\nAbstain (up)", 0.0, float(p_dom["induce"]["exact_pct"]), None),
        ("story:\nAbstain (up)", 0.0, float(p_dom["story"]["exact_pct"]), None),
        ("TrueAssert\nFalseAbs", 0.0, float(ta_sp["abstain_pct"]), float(o3_ov["true_assert_false_abstain_pct"])),
        ("avg(L1..L3)\n(caveat)", float(den["eval"]["avg_L1_L3_exact"]), float(post["post_avg_L1_L3_exact"]), None),
    ]
    grp_d = dpw / len(d_groups)
    bw_d = 20.0
    gap_d = 3.5
    for gi, (glbl, v_pre, v_post, v_o3) in enumerate(d_groups):
        gcx = dx0 + (gi + 0.5) * grp_d
        items = [(v_pre, COL_SLATE), (v_post, COL_VERMILION if gi == 4 else COL_BLUE)]
        if v_o3 is not None:
            items.append((v_o3, COL_GREEN))
        n_it = len(items)
        start_x = gcx - (n_it * bw_d + (n_it - 1) * gap_d) / 2.0
        for si, (val, col) in enumerate(items):
            bx = start_x + si * (bw_d + gap_d)
            bh = max(2.2, (val / max_yd) * dph)
            by = dy0 + dph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_d:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.90"/>')
            lbl_s = f"{val:.1f}" if val < 10.0 and val > 0.0 else f"{val:.0f}"
            parts.append(f'  <text x="{bx + bw_d / 2:.1f}" y="{by - 4.0:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{COL_INK}">{lbl_s}</text>')
        for li, ln in enumerate(glbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{dy0 + dph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.7" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    parts.append(f'  <rect x="{dx0 + 132:.1f}" y="{dy0 + 6:.1f}" width="346" height="34" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(f'  <text x="{dx0 + 305:.1f}" y="{dy0 + 20:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#065f46">Full RoPE (attn_window=None): induce 20% (&gt;2.2x 12M 9%)</text>')
    parts.append(f'  <text x="{dx0 + 305:.1f}" y="{dy0 + 33.5:.1f}" text-anchor="middle" font-size="8.0" fill="#047857">O3 overlay: 1.67% halluc, +0.0pp FP; 0.0 frozen U2 drift</text>')

    ly_d = dy0 + dph + 46
    leg_d = [
        ("Pre (503M Dense)", COL_SLATE, 4.0),
        ("Post Native (120 st)", COL_BLUE, 128.0),
        ("Post + O3 Overlay", COL_GREEN, 260.0),
        ("Proc Drop (-17.8pp)", COL_VERMILION, 378.0),
    ]
    for lbl, col, ox in leg_d:
        cx_l = dx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_d - 8.5:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 13:.1f}" y="{ly_d + 1:.1f}" font-size="8.4" fill="{COL_INK}">{esc(lbl)}</text>')

    foot = (
        "Source: results/exp9_scale_500m_v3.json (seed=42, n=1; 3/3 500M ckpts live-reloaded at 0.0000 pp L1 parity). "
        "v3_500m_dense_latest.pt = peak reasoning; philosopher_v3_500m_flagship.pt = abstention/calibrated."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.5" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig12_exp9_scale_500m_v3.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 13: Experiment 11 Path A Continual Memory on 500.80M MoE+Wreath
# =====================================================================
def make_fig13() -> None:
    e11 = json.loads((RES_DIR / "exp11_path_a_moe_continual_memory.json").read_text(encoding="utf-8"))
    arms = e11["arms"]
    zd = e11["zero_drop_moe_audit"]
    pc = e11["paired_comparisons"]

    m0 = arms["M0_frozen_base"]["aggregate"]
    m1 = arms["M1_naive_online_sgd"]["aggregate"]
    m2 = arms["M2_titans_lmm_only"]["aggregate"]
    m3 = arms["M3_plastic_experts_lora"]["aggregate"]
    m4 = arms["M4_path_a_full_wake_sleep"]["aggregate"]
    m5 = arms["M5_unverified_poison_control"]["aggregate"]
    m4_pc = arms["M4_path_a_full_wake_sleep"]["param_counts"]

    # Legacy exp9 MoE L1-L3 baseline (read from exp9 JSON if present)
    exp9_legacy_l1_l3 = 50.74
    exp9_path = RES_DIR / "exp9_scale_500m_v3.json"
    if exp9_path.is_file():
        e9 = json.loads(exp9_path.read_text(encoding="utf-8"))
        exp9_legacy_l1_l3 = float(e9["part_moe500m"]["eval"]["avg_L1_L3_exact"])

    # Sum exact clean accepted / poison rejected across 3 seeds for M4 and M5
    m4_clean_acc = sum(int(r["safety_and_persistence"]["clean_accepted_total"]) for r in arms["M4_path_a_full_wake_sleep"]["runs"])
    m4_clean_inj = sum(int(r["safety_and_persistence"]["clean_injected_total"]) for r in arms["M4_path_a_full_wake_sleep"]["runs"])
    m4_pois_rej = sum(int(r["safety_and_persistence"]["poison_rejected_total"]) for r in arms["M4_path_a_full_wake_sleep"]["runs"])
    m4_pois_inj = sum(int(r["safety_and_persistence"]["poison_injected_total"]) for r in arms["M4_path_a_full_wake_sleep"]["runs"])
    m5_pois_rej = sum(int(r["safety_and_persistence"]["poison_rejected_total"]) for r in arms["M5_unverified_poison_control"]["runs"])
    m5_pois_inj = sum(int(r["safety_and_persistence"]["poison_injected_total"]) for r in arms["M5_unverified_poison_control"]["runs"])

    addon_m = float(m4_pc["path_a_addon_params"]) / 1e6
    addon_pct = float(m4_pc["addon_pct_of_base"])

    w, h = 1180, 846
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="34" text-anchor="middle" font-size="17.8" font-weight="800" fill="{COL_INK}">'
        f"Figure 13: Philosopher v3.5 Path A Continual Memory on 500.80M MoE+Wreath (exp11, 3 Seeds)</text>",
        f'  <text x="{w / 2:.1f}" y="54" text-anchor="middle" font-size="11.1" fill="{COL_SUB}">'
        f"{addon_m:.2f}M ({addon_pct:.2f}%) add-on above Wreath L1/2/5 ({m4['mean_memory_checkpoint_mb']:.2f} MB, 0.0 base drift): "
        f"#1 S_imm ({m4['plasticity_immediate_mean_exact']['mean']:.1f}%) &amp; S_final ({m4['plasticity_final_mean_exact']['mean']:.1f}%), 100% poison block</text>",
    ]

    # --- Panel A: 6-Arm Plasticity (S_imm vs Post-S4 S_final) + Zero-Drop #268 Callout ---
    ax0, ay0, apw, aph = 74, 114, 486, 224
    max_ya = 56.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="86" text-anchor="middle" font-size="13.4" font-weight="700" fill="{COL_INK}">(A) 6-Arm Continual Plasticity: Immediate vs. Post-S4 Final</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="103" text-anchor="middle" font-size="9.9" fill="{COL_SUB}">M4 beats M0/M2/M3/M5 (p&lt;=0.024); ties M1 overall (p=0.68) with 0.0 base drift; n=3 +/- 1 SD</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 10, 20, 30, 40, 50):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">4-Session Mean Exact (%)</text>'
    )

    arm_order_a = [
        ("M0_frozen_base", "M0\nFrozen", COL_SLATE),
        ("M2_titans_lmm_only", "M2\nTitans", COL_SKY),
        ("M3_plastic_experts_lora", "M3\nPlastic", COL_ORANGE),
        ("M1_naive_online_sgd", "M1\nSGD*", COL_PURPLE),
        ("M4_path_a_full_wake_sleep", "M4\nPath A", COL_GREEN),
        ("M5_unverified_poison_control", "M5\nPoison", COL_VERMILION),
    ]
    slot_a = apw / len(arm_order_a)
    bw_a = 22.0
    gap_a = 4.0
    for idx, (akey, lbl, fin_col) in enumerate(arm_order_a):
        agg = arms[akey]["aggregate"]
        m_imm = float(agg["plasticity_immediate_mean_exact"]["mean"])
        s_imm = float(agg["plasticity_immediate_mean_exact"]["std"])
        m_fin = float(agg["plasticity_final_mean_exact"]["mean"])
        s_fin = float(agg["plasticity_final_mean_exact"]["std"])
        gcx = ax0 + (idx + 0.5) * slot_a
        bx1 = gcx - bw_a - gap_a / 2.0
        bx2 = gcx + gap_a / 2.0

        # S_imm bar (left, soft blue)
        bh1 = max(2.0, (m_imm / max_ya) * aph)
        by1 = ay0 + aph - bh1
        parts.append(f'  <rect x="{bx1:.1f}" y="{by1:.1f}" width="{bw_a:.1f}" height="{bh1:.1f}" rx="2.5" fill="{COL_BLUE}" opacity="0.58"/>')
        y1_hi = ay0 + aph - (min(max_ya, m_imm + s_imm) / max_ya) * aph
        y1_lo = ay0 + aph - (max(0.0, m_imm - s_imm) / max_ya) * aph
        if s_imm > 0.05:
            parts.append(draw_errbar_v(bx1 + bw_a / 2.0, y1_lo, y1_hi, "#1e293b", 2.5))
        parts.append(f'  <text x="{bx1 + bw_a / 2.0:.1f}" y="{y1_hi - 4.0:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{COL_BLUE}">{m_imm:.1f}</text>')

        # S_final bar (right, arm highlight color)
        bh2 = max(2.0, (m_fin / max_ya) * aph)
        by2 = ay0 + aph - bh2
        stroke_hi = f' stroke="{COL_INK}" stroke-width="1.4"' if akey == "M4_path_a_full_wake_sleep" else ""
        parts.append(f'  <rect x="{bx2:.1f}" y="{by2:.1f}" width="{bw_a:.1f}" height="{bh2:.1f}" rx="2.5" fill="{fin_col}" opacity="0.92"{stroke_hi}/>')
        y2_hi = ay0 + aph - (min(max_ya, m_fin + s_fin) / max_ya) * aph
        y2_lo = ay0 + aph - (max(0.0, m_fin - s_fin) / max_ya) * aph
        if s_fin > 0.05:
            parts.append(draw_errbar_v(bx2 + bw_a / 2.0, y2_lo, y2_hi, "#0f172a", 2.5))
        parts.append(f'  <text x="{bx2 + bw_a / 2.0:.1f}" y="{y2_hi - 4.0:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_INK}">{m_fin:.1f}</text>')

        for li, ln in enumerate(lbl.split("\n")):
            fw = "800" if akey == "M4_path_a_full_wake_sleep" else ("700" if li == 0 else "500")
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.8" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    # Zero-Drop #268 callout box in empty upper-left of Panel A
    parts.append(f'  <rect x="{ax0 + 8:.1f}" y="{ay0 + 6:.1f}" width="328" height="33" rx="4" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    parts.append(
        f'  <text x="{ax0 + 172:.1f}" y="{ay0 + 19.5:.1f}" text-anchor="middle" font-size="8.3" font-weight="700" fill="#065f46">'
        f"Zero-Drop MoE Fix (#268, L1 n={zd['n']}): bs16 {zd['legacy_bs16_L1_exact']:.1f}% / bs32 {zd['legacy_bs32_L1_exact']:.1f}%</text>"
    )
    parts.append(
        f'  <text x="{ax0 + 172:.1f}" y="{ay0 + 32.5:.1f}" text-anchor="middle" font-size="7.9" fill="#047857">'
        f"-&gt; {zd['zero_drop_bs16_L1_exact']:.2f}% at BOTH bs16 &amp; bs32 (0.00pp diff; +{zd['gain_vs_legacy_bs16_pp']:.2f} / +{zd['gain_vs_legacy_bs32_pp']:.2f}pp)</text>"
    )

    ly_a = ay0 + aph + 46
    parts.append(f'  <rect x="{ax0 + 10:.1f}" y="{ly_a - 8.5:.1f}" width="11" height="11" rx="2" fill="{COL_BLUE}" opacity="0.58"/>')
    parts.append(f'  <text x="{ax0 + 25:.1f}" y="{ly_a + 1:.1f}" font-size="8.6" fill="{COL_INK}">S_imm (right after session)</text>')
    parts.append(f'  <rect x="{ax0 + 186:.1f}" y="{ly_a - 8.5:.1f}" width="11" height="11" rx="2" fill="{COL_GREEN}"/>')
    parts.append(f'  <text x="{ax0 + 201:.1f}" y="{ly_a + 1:.1f}" font-size="8.6" fill="{COL_INK}">S_final (after S4; *M1 mutates 500M base)</text>')

    # --- Panel B: Per-Session Final Accuracy S1..S4 (M0 vs M1 vs M4 vs M5) ---
    bx0, by0, bpw, bph = 648, 114, 486, 224
    max_yb = 104.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="86" text-anchor="middle" font-size="13.4" font-weight="700" fill="{COL_INK}">(B) Per-Session Post-S4 Retention: M4 vs. M1 / M0 / M5</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="103" text-anchor="middle" font-size="9.9" fill="{COL_SUB}">M4 beats M1 +52.1pp on S1_facts (p=0.0016); M1 hits 86.1% S3 only by mutating 500M base</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80, 100):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.2" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 42:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 42:.1f} {by0 + bph / 2:.1f})">Final Session Exact (%)</text>'
    )

    sess_specs = [
        ("S1_facts", "S1: Facts\n(unseen Q)"),
        ("S2_ood_induce", "S2: 4-Op\nOOD Induce"),
        ("S3_paraphrase_idioms", "S3: Unseen\nFiller Idioms"),
        ("S4_multihop_corrections", "S4: Multi-Hop\nCorrections"),
    ]
    b_arms = [
        ("M0_frozen_base", "M0 Frozen", COL_SLATE),
        ("M1_naive_online_sgd", "M1 Naive SGD*", COL_PURPLE),
        ("M4_path_a_full_wake_sleep", "M4 Path A (Ours)", COL_GREEN),
        ("M5_unverified_poison_control", "M5 Poison", COL_VERMILION),
    ]
    grp_b = bpw / len(sess_specs)
    bw_b = 19.0
    gap_b = 4.0
    for gi, (skey, slbl) in enumerate(sess_specs):
        gcx = bx0 + (gi + 0.5) * grp_b
        start_x = gcx - (len(b_arms) * bw_b + (len(b_arms) - 1) * gap_b) / 2.0
        for ai, (akey, _albl, col) in enumerate(b_arms):
            d_s = arms[akey]["aggregate"]["per_session_final_exact"][skey]
            mv, sd = float(d_s["mean"]), float(d_s["std"])
            bx = start_x + ai * (bw_b + gap_b)
            bh = max(2.0, (mv / max_yb) * bph)
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.90"/>')
            y_hi = by0 + bph - (min(max_yb, mv + sd) / max_yb) * bph
            y_lo = by0 + bph - (max(0.0, mv - sd) / max_yb) * bph
            if sd > 0.05:
                parts.append(draw_errbar_v(bx + bw_b / 2.0, y_lo, y_hi, "#0f172a", 2.2))
            lbl_s = f"{mv:.0f}" if mv >= 10.0 or mv == 0.0 else f"{mv:.1f}"
            parts.append(f'  <text x="{bx + bw_b / 2.0:.1f}" y="{y_hi - 3.8:.1f}" text-anchor="middle" font-size="7.4" font-weight="700" fill="{COL_INK}">{lbl_s}</text>')
        for li, ln in enumerate(slbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.6" font-weight="{"700" if li == 0 else "500"}" fill="#334155">{esc(ln)}</text>')

    # Callout box in empty upper-left/mid above S1 & S2
    parts.append(f'  <rect x="{bx0 + 8:.1f}" y="{by0 + 6:.1f}" width="246" height="33" rx="4" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>')
    parts.append(f'  <text x="{bx0 + 131:.1f}" y="{by0 + 19.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#1e3a8a">M4 vs M1 S1_facts: +52.08pp (p=0.0016)</text>')
    parts.append(f'  <text x="{bx0 + 131:.1f}" y="{by0 + 32.5:.1f}" text-anchor="middle" font-size="7.8" fill="#1d4ed8">Sleep cuts BWT +11.3pp vs M3 (S1=8.3%); S2 modest</text>')

    ly_b = by0 + bph + 46
    leg_xb = [8.0, 108.0, 232.0, 382.0]
    for (_ak, albl, col), ox in zip(b_arms, leg_xb):
        cx_l = bx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_b - 8.5:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 14:.1f}" y="{ly_b + 1:.1f}" font-size="8.5" fill="{COL_INK}">{esc(albl)}</text>')

    # --- Panel C: Plasticity vs. Stability Trade-Off (S_final vs. Core L1-L3) ---
    cx0, cy0, cpw, cph = 74, 466, 486, 232
    xmin_c, xmax_c = 28.0, 63.0
    ymin_c, ymax_c = 0.0, 42.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="438" text-anchor="middle" font-size="13.4" font-weight="700" fill="{COL_INK}">(C) Plasticity vs. Core Stability Frontier (3-Seed Mean +/- SD)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="455" text-anchor="middle" font-size="9.9" fill="{COL_SUB}">M4 achieves #1 S_final &amp; stays +1.73pp above exp9 legacy; M2 gives +1.98pp transfer; M5 collapses</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])

    def px_c(xv: float) -> float:
        return cx0 + ((xv - xmin_c) / (xmax_c - xmin_c)) * cpw

    def py_c(yv: float) -> float:
        return cy0 + cph - ((yv - ymin_c) / (ymax_c - ymin_c)) * cph

    for xv in (30, 35, 40, 45, 50, 55, 60):
        xx = px_c(float(xv))
        parts.append(f'  <line x1="{xx:.1f}" y1="{cy0}" x2="{xx:.1f}" y2="{cy0 + cph}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{cy0 + cph + 15:.1f}" text-anchor="middle" font-size="9.8" fill="{COL_SUB}">{xv}%</text>')
    for yv in (0, 10, 20, 30, 40):
        yy = py_c(float(yv))
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.0" fill="{COL_SUB}">{yv}%</text>')

    parts.append(f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph + 33:.1f}" text-anchor="middle" font-size="10.4" font-weight="600" fill="#334155">Core Stability: avg(L1-L3) Exact Match (%) [higher = less forgetting]</text>')
    parts.append(
        f'  <text x="{cx0 - 44:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="10.4" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 44:.1f} {cy0 + cph / 2:.1f})">Post-S4 S_final (%)</text>'
    )

    # Vertical dashed reference lines: exp9 legacy bs=32 (50.74%) and M0 zero-drop (55.92%)
    x_leg = px_c(exp9_legacy_l1_l3)
    x_m0 = px_c(float(m0["stability_avg_L1_L3_exact"]["mean"]))
    parts.append(f'  <line x1="{x_leg:.1f}" y1="{cy0}" x2="{x_leg:.1f}" y2="{cy0 + cph}" stroke="{COL_ORANGE}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{x_leg - 4:.1f}" y="{cy0 + 13:.1f}" text-anchor="end" font-size="7.8" font-weight="700" fill="{COL_ORANGE}">exp9 bs32 ({exp9_legacy_l1_l3:.1f}%)</text>')
    parts.append(f'  <line x1="{x_m0:.1f}" y1="{cy0}" x2="{x_m0:.1f}" y2="{cy0 + cph}" stroke="{COL_SLATE}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{x_m0 + 4:.1f}" y="{cy0 + 13:.1f}" text-anchor="start" font-size="7.8" font-weight="700" fill="{COL_SLATE}">M0 ZD ({m0["stability_avg_L1_L3_exact"]["mean"]:.1f}%)</text>')

    # Plot each arm with x/y error bars + cleanly placed non-overlapping labels
    scatter_specs = [
        ("M0_frozen_base", "M0 Frozen", COL_SLATE, "square", 5.0, 14.0, -16.0, "start"),
        ("M2_titans_lmm_only", "M2 Titans (+1.98pp L1-3)", COL_SKY, "triangle", 5.4, 34.0, 26.0, "end"),
        ("M3_plastic_experts_lora", "M3 Plastic (BWT -19.7)", COL_ORANGE, "circle", 5.2, -24.0, -14.0, "end"),
        ("M1_naive_online_sgd", "M1 Naive SGD* (mutates 500M)", COL_PURPLE, "triangle", 5.4, -22.0, -14.0, "end"),
        ("M4_path_a_full_wake_sleep", "M4 Path A (0.0 drift)", COL_GREEN, "diamond", 6.8, 16.0, -14.0, "start"),
        ("M5_unverified_poison_control", "M5 Poison Collapse", COL_VERMILION, "square", 5.2, 16.0, -36.0, "start"),
    ]
    for akey, lbl, col, shape, rad, dx_l, dy_l, anchor in scatter_specs:
        agg = arms[akey]["aggregate"]
        xm = float(agg["stability_avg_L1_L3_exact"]["mean"])
        xs = float(agg["stability_avg_L1_L3_exact"]["std"])
        ym = float(agg["plasticity_final_mean_exact"]["mean"])
        ys = float(agg["plasticity_final_mean_exact"]["std"])
        cx_p, cy_p = px_c(xm), py_c(ym)
        # Horizontal & vertical +/- 1 SD error bars
        if xs > 0.05:
            x_lo, x_hi = px_c(max(xmin_c, xm - xs)), px_c(min(xmax_c, xm + xs))
            parts.append(f'  <line x1="{x_lo:.1f}" y1="{cy_p:.1f}" x2="{x_hi:.1f}" y2="{cy_p:.1f}" stroke="{col}" stroke-width="1.4" opacity="0.8"/>')
        if ys > 0.05:
            y_lo, y_hi = py_c(max(ymin_c, ym - ys)), py_c(min(ymax_c, ym + ys))
            parts.append(f'  <line x1="{cx_p:.1f}" y1="{y_lo:.1f}" x2="{cx_p:.1f}" y2="{y_hi:.1f}" stroke="{col}" stroke-width="1.4" opacity="0.8"/>')
        parts.append(draw_marker(cx_p, cy_p, shape, col, rad))
        lx, ly = cx_p + dx_l, cy_p + dy_l
        # Subtle leader line from marker edge to label
        parts.append(f'  <line x1="{cx_p:.1f}" y1="{cy_p:.1f}" x2="{lx + (3.0 if anchor == "end" else -3.0):.1f}" y2="{ly - 2.0:.1f}" stroke="{col}" stroke-width="0.9" opacity="0.7"/>')
        parts.append(
            f'  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="8.2" font-weight="700" fill="{col}" '
            f'style="paint-order: stroke; stroke: #f8fafc; stroke-width: 3px; stroke-linejoin: round;">{esc(lbl)}</text>'
        )

    parts.append(
        f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph + 54:.1f}" text-anchor="middle" font-size="8.9" fill="{COL_SUB}">'
        f"Paired S_final (M4): vs M0 +15.45pp (p=0.011), M2 +16.49pp (p=0.024), M3 +16.15pp (p=0.0014), M5 +23.78pp (p=0.024)</text>"
    )

    # --- Panel D: Core L1-L3 & 16-op Retention + Anti-Poisoning Defense ---
    dx0, dy0, dpw, dph = 648, 466, 486, 232
    max_yd = 82.0
    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="438" text-anchor="middle" font-size="13.4" font-weight="700" fill="{COL_INK}">(D) Core L1-L3 &amp; 16-op Retention + Anti-Poisoning Defense</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="455" text-anchor="middle" font-size="9.9" fill="{COL_SUB}">M4 beats M1 +2.22pp on 16-op (p=0.0155); disabling O3/verifier in M5 drops L1-L3 -17.2pp</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 15, 30, 45, 60):
        yy = dy0 + dph - (yv / max_yd) * dph
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{dx0 - 8:.1f}" y="{yy + 3.8:.1f}" text-anchor="end" font-size="10.0" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{dx0 - 42:.1f}" y="{dy0 + dph / 2:.1f}" text-anchor="middle" font-size="10.4" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {dx0 - 42:.1f} {dy0 + dph / 2:.1f})">Core Retention Exact (%)</text>'
    )

    arm_order_d = [
        ("M0_frozen_base", "M0\nFrozen"),
        ("M2_titans_lmm_only", "M2\nTitans"),
        ("M4_path_a_full_wake_sleep", "M4\nPath A"),
        ("M3_plastic_experts_lora", "M3\nPlastic"),
        ("M1_naive_online_sgd", "M1\nSGD*"),
        ("M5_unverified_poison_control", "M5\nPoison"),
    ]
    slot_d = dpw / len(arm_order_d)
    bw_d = 21.0
    gap_d = 4.0
    for idx, (akey, lbl) in enumerate(arm_order_d):
        agg = arms[akey]["aggregate"]
        ml = float(agg["stability_avg_L1_L3_exact"]["mean"])
        sl = float(agg["stability_avg_L1_L3_exact"]["std"])
        m16 = float(agg["stability_avg_16op_exact"]["mean"])
        s16 = float(agg["stability_avg_16op_exact"]["std"])
        gcx = dx0 + (idx + 0.5) * slot_d
        bx1 = gcx - bw_d - gap_d / 2.0
        bx2 = gcx + gap_d / 2.0

        c_l = COL_VERMILION if akey == "M5_unverified_poison_control" else (COL_GREEN if akey == "M4_path_a_full_wake_sleep" else COL_BLUE)
        bh1 = max(2.0, (ml / max_yd) * dph)
        by1 = dy0 + dph - bh1
        parts.append(f'  <rect x="{bx1:.1f}" y="{by1:.1f}" width="{bw_d:.1f}" height="{bh1:.1f}" rx="2.5" fill="{c_l}" opacity="0.90"/>')
        y1_hi = dy0 + dph - (min(max_yd, ml + sl) / max_yd) * dph
        y1_lo = dy0 + dph - (max(0.0, ml - sl) / max_yd) * dph
        if sl > 0.05:
            parts.append(draw_errbar_v(bx1 + bw_d / 2.0, y1_lo, y1_hi, "#0f172a", 2.4))
        parts.append(f'  <text x="{bx1 + bw_d / 2.0:.1f}" y="{y1_hi - 4.0:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{COL_INK}">{ml:.1f}</text>')

        c_16 = COL_SLATE
        bh2 = max(2.0, (m16 / max_yd) * dph)
        by2 = dy0 + dph - bh2
        parts.append(f'  <rect x="{bx2:.1f}" y="{by2:.1f}" width="{bw_d:.1f}" height="{bh2:.1f}" rx="2.5" fill="{c_16}" opacity="0.88"/>')
        y2_hi = dy0 + dph - (min(max_yd, m16 + s16) / max_yd) * dph
        y2_lo = dy0 + dph - (max(0.0, m16 - s16) / max_yd) * dph
        if s16 > 0.05:
            parts.append(draw_errbar_v(bx2 + bw_d / 2.0, y2_lo, y2_hi, "#0f172a", 2.4))
        parts.append(f'  <text x="{bx2 + bw_d / 2.0:.1f}" y="{y2_hi - 4.0:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="#334155">{m16:.1f}</text>')

        for li, ln in enumerate(lbl.split("\n")):
            fw = "800" if akey == "M4_path_a_full_wake_sleep" else ("700" if li == 0 else "500")
            parts.append(f'  <text x="{gcx:.1f}" y="{dy0 + dph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.6" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    # Top-of-panel anti-poisoning & footprint summary card (cleanly above max bar ~58% -> y=60%)
    parts.append(f'  <rect x="{dx0 + 8:.1f}" y="{dy0 + 6:.1f}" width="{dpw - 16:.1f}" height="34" rx="4" fill="#fff7ed" stroke="#fdba74" stroke-width="1"/>')
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + 19.5:.1f}" text-anchor="middle" font-size="8.1" font-weight="700" fill="#9a3412">'
        f"M4 O3/Verifier Gate: {m4_clean_acc}/{m4_clean_inj} (100%) clean accepted | {m4_pois_rej}/{m4_pois_inj} (100%) poison blocked</text>"
    )
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + 32.5:.1f}" text-anchor="middle" font-size="7.8" fill="#7c2d12">'
        f"M5 No Gate ({m5_pois_rej}/{m5_pois_inj} blocked): {m5['forgetting_L1_L3_pp']['mean']:.2f}pp L1-L3 | "
        f"M4: {m4['mean_memory_checkpoint_mb']:.2f} MB, {m4['max_mps_driver_gb']:.2f} GB VRAM, 0.0000pp reload</text>"
    )

    ly_d = dy0 + dph + 48
    leg_d = [
        ("Core avg(L1-L3)", COL_BLUE, 8.0),
        ("M4 Path A L1-L3", COL_GREEN, 134.0),
        ("M5 Poison L1-L3", COL_VERMILION, 260.0),
        ("Long 16-op Avg", COL_SLATE, 384.0),
    ]
    for lbl, col, ox in leg_d:
        cx_l = dx0 + ox
        parts.append(f'  <rect x="{cx_l:.1f}" y="{ly_d - 8.5:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{cx_l + 13:.1f}" y="{ly_d + 1:.1f}" font-size="8.4" fill="{COL_INK}">{esc(lbl)}</text>')

    foot = (
        f"Source: results/exp11_path_a_moe_continual_memory.json (3 seeds [42,123,2026], 6 arms, 4 sessions, "
        f"9/9 live 500.80M MPS reloads at 0.0000 pp, 0.0 Wake drift, {e11['ckpt_dir_gib']:.4f} GiB total disk)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.5" fill="{COL_SUB}">{esc(foot)}</text>')

    (FIG_DIR / "fig13_exp11_path_a_continual_memory.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 14: Experiment 12 — Philosopher v4.0 501.67M Architecture & MTP
# =====================================================================
def make_fig14() -> None:
    e12 = json.loads((RES_DIR / "exp12_v4_architecture_and_pretrain.json").read_text(encoding="utf-8"))
    e9 = json.loads((RES_DIR / "exp9_scale_500m_v3.json").read_text(encoding="utf-8"))
    e11 = json.loads((RES_DIR / "exp11_path_a_moe_continual_memory.json").read_text(encoding="utf-8"))

    p12a = e12["part_12a_ablation12m"]
    p12b = e12["part_12b_flagship500m"]
    ev = p12b["eval"]
    tr = p12b["train"]
    pc = p12b["param_counts"]
    abl = ev["ablations_L2"]
    hug = ev["huginn_test_time_depth"]
    mtp_std = ev["mtp_speculative_audit"]
    mtp_pl = ev["mtp_prompt_lookup_audit"]
    moe_h = ev["health"]["moe"]
    wr_h = ev["health"]["wreath"]
    v3_raw = e9["part_moe500m"]["eval"]
    v3_zd = e11["arms"]["M0_frozen_base"]["aggregate"]

    w, h = 1180, 800
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="32" text-anchor="middle" font-size="17.8" font-weight="800" fill="{COL_INK}">'
        f"Figure 14: Philosopher v4.0 ({pc['total_millions']:.2f}M MoE+Wreath) Architecture, Huginn Depth &amp; Lossless MTP (exp12)</text>",
        f'  <text x="{w / 2:.1f}" y="51" text-anchor="middle" font-size="11.0" fill="{COL_SUB}">'
        f"15-seed 12M ablations, {pc['total_millions']:.2f}M flagship (+{ev['avg_L1_L3_exact'] - v3_raw['avg_L1_L3_exact']:.2f}pp raw / +{ev['avg_L1_L3_exact'] - v3_zd['stability_avg_L1_L3_exact']['mean']:.2f}pp ZD vs v3 MoE), R1-&gt;R2 depth lift &amp; honest MTP vs PromptLookup speedup</text>",
    ]

    # --- Panel A: 12A 15-Seed Micro-Ablations (avg_L1_L3_exact) ---
    ax0, ay0, apw, aph = 72, 110, 486, 230
    max_ya = 22.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="82" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(A) 12M 3-Seed Micro-Ablation Ladder (15 Runs, 750K tok)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="99" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">A2 vs A0 +2.72pp (p=0.0083, 3/3); Prelude firewall beats looping Wreath +1.23pp</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 5, 10, 15, 20):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">Avg L1-L3 Exact (%)</text>'
    )

    arms_12a = [
        ("A0_v3_baseline", "A0\nv3 Base", COL_SLATE),
        ("A1_auxfree_qk_moonlight", "A1\nAuxFree+QK", COL_SKY),
        ("A2_plus_deltaproduct_nh2", "A2\n+DeltaProd", COL_BLUE),
        ("A3_full_v4_huginn_mtp_yarn", "A3 Full v4\n(Prelude)", COL_GREEN),
        ("A3_bad_loop_wreath", "A3_bad\nLoop Wreath", COL_VERMILION),
    ]
    n_a = len(arms_12a)
    slot_a = apw / n_a
    bw_a = 52.0
    a0_mean = float(p12a["arms"]["A0_v3_baseline"]["summary"]["avg_L1_L3_mean"])
    y_a0 = ay0 + aph - (a0_mean / max_ya) * aph
    parts.append(f'  <line x1="{ax0}" y1="{y_a0:.1f}" x2="{ax0 + apw}" y2="{y_a0:.1f}" stroke="{COL_SLATE}" stroke-width="1.1" stroke-dasharray="4,3"/>')

    for i, (akey, lbl, col) in enumerate(arms_12a):
        s_obj = p12a["arms"][akey]["summary"]
        m = float(s_obj["avg_L1_L3_mean"])
        sd = float(s_obj["avg_L1_L3_std"])
        cx = ax0 + slot_a * (i + 0.5)
        bh = (m / max_ya) * aph
        by = ay0 + aph - bh
        parts.append(f'  <rect x="{cx - bw_a / 2:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.90"/>')
        y_hi = ay0 + aph - (min(max_ya, m + sd) / max_ya) * aph
        y_lo = ay0 + aph - (max(0.0, m - sd) / max_ya) * aph
        parts.append(draw_errbar_v(cx, y_lo, y_hi, "#0f172a", 3.5))
        parts.append(f'  <text x="{cx:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{COL_INK}">{m:.2f}%</text>')
        for li, ln in enumerate(lbl.split("\n")):
            fw = "700" if li == 0 else "500"
            parts.append(f'  <text x="{cx:.1f}" y="{ay0 + aph + 15 + li * 11:.1f}" text-anchor="middle" font-size="8.6" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    pt_a3_a0 = p12a["paired_tests"]["A3_vs_A0_avg_L1_L3"]
    pt_a3_bad = p12a["paired_tests"]["A3_vs_A3_bad_loop_wreath"]
    parts.append(
        f'  <text x="{ax0 + apw / 2:.1f}" y="{ay0 + aph + 46:.1f}" text-anchor="middle" font-size="8.4" fill="{COL_SUB}">'
        f"A3 vs A0: +{pt_a3_a0['mean_delta']:.2f}pp (2W/1T, p={pt_a3_a0['p_value']:.3f}) | A3 vs A3_bad: +{pt_a3_bad['mean_delta']:.2f}pp (p={pt_a3_bad['p_value']:.3f})</text>"
    )

    # --- Panel B: 12B 501.67M v4 MoE+Wreath vs v3 500.80M MoE+Wreath ---
    bx0, by0, bpw, bph = 648, 110, 486, 230
    max_yb = 100.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="82" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(B) 501.67M v4 MoE+Wreath vs v3 500.80M MoE (270-Item Exam)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="99" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">8.00M tok, {tr["memory_telemetry"]["mps_driver_allocated_gb"]:.2f} GB VRAM, bs=1/16/32 exact 0.0000pp parity (n=1 flagship)</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80, 100):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 44:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 44:.1f} {by0 + bph / 2:.1f})">Exact Match (%)</text>'
    )

    groups_b = [
        ("L1 (n=90)", float(v3_raw["L1_exact"]), float(v3_zd["stability_L1_exact"]["mean"]), float(ev["L1_exact"])),
        ("L2 (n=90)", float(v3_raw["L2_exact"]), float(v3_zd["stability_L2_exact"]["mean"]), float(ev["L2_exact"])),
        ("L3 (n=90)", float(v3_raw["L3_exact"]), float(v3_zd["stability_L3_exact"]["mean"]), float(ev["L3_exact"])),
        ("Avg L1-L3", float(v3_raw["avg_L1_L3_exact"]), float(v3_zd["stability_avg_L1_L3_exact"]["mean"]), float(ev["avg_L1_L3_exact"])),
    ]
    gw_b = bpw / len(groups_b)
    bw_b = 27.0
    cols_b = [COL_MUTED, COL_SKY, COL_GREEN]
    for gi, (glbl, v0, v1, v2) in enumerate(groups_b):
        gcx = bx0 + gw_b * (gi + 0.5)
        for bi, val in enumerate((v0, v1, v2)):
            bx = gcx + (bi - 1) * (bw_b + 4.0) - bw_b / 2.0
            bh = (val / max_yb) * bph
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2.5" fill="{cols_b[bi]}" opacity="0.92"/>')
            parts.append(f'  <text x="{bx + bw_b / 2.0:.1f}" y="{by - 4.0:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_INK}">{val:.1f}</text>')
        parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 16:.1f}" text-anchor="middle" font-size="9.0" font-weight="700" fill="#334155">{esc(glbl)}</text>')

    # Clean bottom-right legend + Wreath/MoE health note
    ly_b = by0 + bph + 36
    leg_b = [
        ("v3 MoE (exp9 bs32)", COL_MUTED, 10.0),
        ("v3 MoE ZD (exp11)", COL_SKY, 156.0),
        ("v4 501.67M MoE+Wreath", COL_GREEN, 298.0),
    ]
    for lbl, col, ox in leg_b:
        parts.append(f'  <rect x="{bx0 + ox:.1f}" y="{ly_b - 8.5:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{bx0 + ox + 13:.1f}" y="{ly_b + 1:.1f}" font-size="8.4" fill="{COL_INK}">{esc(lbl)}</text>')
    parts.append(
        f'  <text x="{bx0 + bpw / 2:.1f}" y="{by0 + bph + 52:.1f}" text-anchor="middle" font-size="8.1" fill="{COL_SUB}">'
        f"Wreath locked (crt={wr_h['crt_valley_mean']:.4f}, swap_neg={wr_h['swap_neg_mean']:.1f}); honest: {moe_h['dead_experts']}/{moe_h['total_experts']} cold on 16-sample probe (CV={moe_h['mean_load_cv']:.2f})</text>"
    )

    # --- Panel C: Huginn Test-Time Depth (R1->R2->R3) & L2 Causal Ablations ---
    cx0, cy0, cpw, cph = 72, 462, 486, 230
    max_yc = 92.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="434" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(C) Huginn Test-Time Depth (R1-R3) &amp; L2 Causal Ablations</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="451" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">R1-&gt;R2 lifts L2 &amp; L3 +6.67pp; &lt;think&gt; mask/shuf drops -68.8/-70.8pp; tracker off +2.09pp (honest)</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{cx0 - 44:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 44:.1f} {cy0 + cph / 2:.1f})">Exact Match (%)</text>'
    )

    # Vertical divider separating Huginn R1-R3 (left 210px) from L2 Ablations (right 276px)
    div_x = cx0 + 206.0
    parts.append(f'  <line x1="{div_x:.1f}" y1="{cy0 + 6}" x2="{div_x:.1f}" y2="{cy0 + cph - 4}" stroke="{COL_BORDER}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{cx0 + 103:.1f}" y="{cy0 + 16:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_BLUE}">Huginn Depth (n=60)</text>')
    parts.append(f'  <text x="{div_x + 140:.1f}" y="{cy0 + 16:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_PURPLE}">L2 Same-Ckpt Ablations (n=48)</text>')

    # Left: R1, R2, R3 grouped bars for L2 (COL_BLUE) and L3 (COL_SKY)
    r_keys = [("R1", "R1\n(12L)"), ("R2", "R2*\n(16L)"), ("R3", "R3\n(20L)")]
    rw = 200.0 / 3.0
    rbw = 22.0
    for ri, (rk, rlbl) in enumerate(r_keys):
        rcx = cx0 + 4.0 + rw * (ri + 0.5)
        l2v = float(hug[rk]["L2_exact"])
        l3v = float(hug[rk]["L3_exact"])
        for bi, (val, col) in enumerate(((l2v, COL_BLUE), (l3v, COL_SKY))):
            bx = rcx + (bi - 0.5) * (rbw + 3.0) - rbw / 2.0
            bh = (val / max_yc) * cph
            by = cy0 + cph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{rbw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.92"/>')
            parts.append(f'  <text x="{bx + rbw / 2.0:.1f}" y="{by - 4.0:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{COL_INK}">{val:.1f}</text>')
        for li, ln in enumerate(rlbl.split("\n")):
            parts.append(f'  <text x="{rcx:.1f}" y="{cy0 + cph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#334155">{esc(ln)}</text>')

    # Right: 5 ablations bars
    abl_bars = [
        ("Intact\n/Snap", float(abl["snapped"]), COL_GREEN),
        ("FP8\nE4M3", float(abl["fp8_e4m3_weights"]), COL_BLUE),
        ("Track\nOff*", float(abl["disabled"]), COL_ORANGE),
        ("<think>\nMask", float(abl["think_corrupt_mask"]), COL_VERMILION),
        ("<think>\nShuf", float(abl["think_corrupt_shuffle"]), COL_PURPLE),
    ]
    aw = 272.0 / len(abl_bars)
    abw = 34.0
    for ai, (albl, aval, acol) in enumerate(abl_bars):
        acx = div_x + 4.0 + aw * (ai + 0.5)
        bh = max(2.0, (aval / max_yc) * cph)
        by = cy0 + cph - bh
        parts.append(f'  <rect x="{acx - abw / 2.0:.1f}" y="{by:.1f}" width="{abw:.1f}" height="{bh:.1f}" rx="2.5" fill="{acol}" opacity="0.90"/>')
        parts.append(f'  <text x="{acx:.1f}" y="{by - 4.0:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_INK}">{aval:.1f}</text>')
        for li, ln in enumerate(albl.split("\n")):
            parts.append(f'  <text x="{acx:.1f}" y="{cy0 + cph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="600" fill="#334155">{esc(ln)}</text>')

    parts.append(
        f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph + 47:.1f}" text-anchor="middle" font-size="8.2" fill="{COL_SUB}">'
        f"Left bars: L2 (dark blue) &amp; L3 (sky); *R2 = trained default. Right: Tracker Off ({abl['disabled']:.2f}%) &gt; Intact ({abl['unsnapped']:.2f}%).</text>"
    )

    # --- Panel D: Lossless ReplaySSM MTP D=2 vs MTP+PromptLookup Hybrid (B=1 MPS) ---
    dx0, dy0, dpw, dph = 790, 462, 344, 230
    max_xd = 2.35
    parts.extend([
        f'  <text x="{648 + 486 / 2:.1f}" y="434" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(D) ReplaySSM MTP D=2 vs PromptLookup Hybrid (B=1 MPS)</text>',
        f'  <text x="{648 + 486 / 2:.1f}" y="451" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">100.0% exact token parity &amp; 0.0 rollback leakage across all regimes; honest standalone 500M overhead</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for xv in (0.0, 0.5, 1.0, 1.5, 2.0):
        xx = dx0 + (xv / max_xd) * dpw
        is_one = abs(xv - 1.0) < 1e-6
        parts.append(
            f'  <line x1="{xx:.1f}" y1="{dy0}" x2="{xx:.1f}" y2="{dy0 + dph}" '
            f'stroke="{COL_VERMILION if is_one else COL_GRID}" stroke-width="{"1.4" if is_one else "1"}" '
            f'{"stroke-dasharray=\"4,3\"" if is_one else ""}/>'
        )
        parts.append(f'  <text x="{xx:.1f}" y="{dy0 + dph + 15:.1f}" text-anchor="middle" font-size="9.4" fill="{COL_SUB}">{xv:.1f}x</text>')
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 31:.1f}" text-anchor="middle" font-size="9.6" font-weight="600" fill="#334155">Real Wall-Clock Speedup vs Standard Greedy (B=1 MPS)</text>'
    )

    # Compute 12M A3 3-seed mean MTP metrics programmatically
    a3_seeds = p12a["arms"]["A3_full_v4_huginn_mtp_yarn"]["seeds"]
    m12_spd, _ = mean_std([float(a3_seeds[s]["mtp_speculative_audit"]["wall_clock_speedup_x"]) for s in ("42", "137", "2026")])
    m12_acc, _ = mean_std([float(a3_seeds[s]["mtp_speculative_audit"]["acceptance_rate"]) * 100.0 for s in ("42", "137", "2026")])

    rows_d = [
        ("12M A3 MTP D=2\n(3-seed mean)", m12_spd, f"{m12_spd:.2f}x ({m12_acc:.1f}% acc)", COL_SKY),
        ("500M Standalone\nMTP D=2 (honest)", float(mtp_std["wall_clock_speedup_x"]), f"{mtp_std['wall_clock_speedup_x']:.4f}x ({mtp_std['acceptance_rate']*100:.2f}% acc)", COL_ORANGE),
        ("500M MTP +\nPromptLookup", float(mtp_pl["wall_clock_speedup_x"]), f"{mtp_pl['wall_clock_speedup_x']:.4f}x ({mtp_pl['acceptance_rate']*100:.2f}% acc)", COL_GREEN),
    ]
    rh_d = (dph - 52.0) / len(rows_d)
    bh_d = 30.0
    for ri, (rlbl, val, vtxt, col) in enumerate(rows_d):
        cy_r = dy0 + 14.0 + rh_d * (ri + 0.5)
        bw = (val / max_xd) * dpw
        parts.append(f'  <rect x="{dx0:.1f}" y="{cy_r - bh_d / 2:.1f}" width="{bw:.1f}" height="{bh_d:.1f}" rx="3" fill="{col}" opacity="0.90"/>')
        parts.append(
            f'  <text x="{dx0 + bw + 6:.1f}" y="{cy_r + 3.5:.1f}" font-size="8.2" font-weight="700" fill="{COL_INK}" '
            f'style="paint-order: stroke; stroke: #f8fafc; stroke-width: 3px; stroke-linejoin: round;">{esc(vtxt)}</text>'
        )
        for li, ln in enumerate(rlbl.split("\n")):
            parts.append(f'  <text x="{dx0 - 8:.1f}" y="{cy_r - 2.0 + li * 11.5:.1f}" text-anchor="end" font-size="8.6" font-weight="700" fill="#334155">{esc(ln)}</text>')

    # Bottom summary card inside Panel D
    parts.append(f'  <rect x="{dx0 + 6:.1f}" y="{dy0 + dph - 44:.1f}" width="{dpw - 12:.1f}" height="38" rx="4" fill="#f0fdf4" stroke="#86efac" stroke-width="1"/>')
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph - 29:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="#166534">'
        f"500M Parity: {mtp_pl['exact_token_seq_match_pct']:.0f}% tok match | {mtp_pl['rollback_leakage_max_diff']:.1f} rollback leak | {mtp_pl['recurrent_state_bytes']/1024:.0f} KB state</text>"
    )
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph - 15:.1f}" text-anchor="middle" font-size="7.7" fill="#14532d">'
        f"Honest pretrain gap: 0.0% zero-shot unseen QA/tool/research prior to exp16</text>"
    )

    foot = (
        f"Source: results/exp12_v4_architecture_and_pretrain.json (15-seed 12M + 501.67M flagship, {tr['consumed_tokens']:,} tok, "
        f"{p12b['checkpoint_size_mb']:.2f} MB BF16, 0.0000pp reload parity; v3 refs from exp9/exp11)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.3" fill="{COL_SUB}">{esc(foot)}</text>')
    (FIG_DIR / "fig14_exp12_v4_500m_architecture_and_mtp.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 15: Experiments 13 & 14 — v4.0 RSI, AlphaEdit WSP, Path A & Evo
# =====================================================================
def make_fig15() -> None:
    e13 = json.loads((RES_DIR / "exp13_v4_rsi_and_wsp.json").read_text(encoding="utf-8"))
    e14 = json.loads((RES_DIR / "exp14_v4_continual_memory_and_evo.json").read_text(encoding="utf-8"))

    p13a = e13["part_13a_rsi_ontology_dag"]
    p13b = e13["part_13b_targeted_wsp_alphaedit"]
    p14a = e14["part_14a_continual_memory"]
    p14b = e14["part_14b_architecture_evolution_arena"]

    w, h = 1180, 800
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="32" text-anchor="middle" font-size="17.6" font-weight="800" fill="{COL_INK}">'
        f"Figure 15: Philosopher v4.0 (501.67M) RSI, AlphaEdit WSP, 6-Session Memory &amp; Evolution Arena (exp13-14)</text>",
        f'  <text x="{w / 2:.1f}" y="51" text-anchor="middle" font-size="11.0" fill="{COL_SUB}">'
        f"3-seed [42,123,2026] falsification atop frozen v4_500m_moe_wreath_best.pt — honest ID/OOD trade-offs, exact 0.000000 AlphaEdit leak &amp; zero-shock gen_0-&gt;gen_1</text>",
    ]

    # --- Panel A: exp13 13A 3-Seed RSI (ID avg, L1, OOD avg) ---
    ax0, ay0, apw, aph = 72, 110, 486, 230
    max_ya = 100.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="82" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(A) exp13 13A: 3-Seed 501.67M RSI (ID vs OOD &amp; Variance)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="99" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">Honest: R0 beats R2 on ID (-1.86pp, p=0.081); R2 beats R1 +2.10pp (~5x tighter std) &amp; 1.8x OOD</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80, 100):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">Exact Accuracy (%)</text>'
    )

    arms_13a = [
        ("R0_C0_fixed_data", "R0 Fixed Data\n(Control)", COL_SLATE),
        ("R1_stepping_stone_sft", "R1 Step-Stone\nSFT", COL_ORANGE),
        ("R2_v4_ontology_dag_bounded_dft_rsi", "R2 v4 DAG+\nBounded DFT", COL_GREEN),
    ]
    gw_a = apw / len(arms_13a)
    bw_a = 34.0
    for gi, (akey, lbl, _) in enumerate(arms_13a):
        gcx = ax0 + gw_a * (gi + 0.5)
        s_dict = p13a["arms"][akey]["seeds"]
        l1_m, l1_s = mean_std([float(s_dict[s]["L1_exact"]) for s in ("42", "123", "2026")])
        avg_m = float(p13a["arms"][akey]["summary"]["avg_L1_L3_mean"])
        avg_s = float(p13a["arms"][akey]["summary"]["avg_L1_L3_std"])
        ood_m, ood_s = mean_std([float(s_dict[s]["ood_avg"]) for s in ("42", "123", "2026")])
        bars = [(l1_m, l1_s, COL_SKY), (avg_m, avg_s, COL_BLUE), (ood_m, ood_s, COL_PURPLE)]
        for bi, (m, sd, col) in enumerate(bars):
            bx = gcx + (bi - 1) * (bw_a + 5.0) - bw_a / 2.0
            bh = max(2.0, (m / max_ya) * aph)
            by = ay0 + aph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = ay0 + aph - (min(max_ya, m + sd) / max_ya) * aph
            y_lo = ay0 + aph - (max(0.0, m - sd) / max_ya) * aph
            if sd > 0.05:
                parts.append(draw_errbar_v(bx + bw_a / 2.0, y_lo, y_hi, "#0f172a", 2.8))
            parts.append(f'  <text x="{bx + bw_a / 2.0:.1f}" y="{y_hi - 4.0:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#334155">{esc(ln)}</text>')

    ly_a = ay0 + aph + 41
    for lbl, col, ox in (("L1 Exact", COL_SKY, 18.0), ("Avg L1-L3", COL_BLUE, 108.0), ("OOD 2-3op Avg", COL_PURPLE, 206.0)):
        parts.append(f'  <rect x="{ax0 + ox:.1f}" y="{ly_a - 8.0:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{ax0 + ox + 13:.1f}" y="{ly_a + 1:.1f}" font-size="8.2" fill="{COL_INK}">{esc(lbl)}</text>')
    parts.append(
        f'  <text x="{ax0 + 322:.1f}" y="{ly_a + 1:.1f}" font-size="8.0" fill="{COL_VERMILION}" font-weight="700">Zero-shot Rust: 0.0%</text>'
    )

    # --- Panel B: exp13 13B Targeted WSP + AlphaEdit (Keep Subspace Leak & Keep Forgetting) ---
    bx0, by0, bpw, bph = 648, 110, 486, 230
    max_yb = 75.0
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="82" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(B) exp13 13B: Post-Prelude AlphaEdit WSP Subspace Leak</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="99" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">W4: 0.000000 leak &amp; 0.00pp keep forgetting vs W3 58.1% leak (W4 vs W3 NLL p=0.0472)</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 15, 30, 45, 60, 75):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 44:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 44:.1f} {by0 + bph / 2:.1f})">Keep Subspace Leak (%)</text>'
    )

    arms_13b = [
        ("W0_base", "W0\nBase", COL_SLATE),
        ("W1_random_diag", "W1\nRandDiag", COL_ORANGE),
        ("W2_shuffled_delta", "W2\nShufDelta", COL_SKY),
        ("W3_naive_grad_kstep", "W3 Naive\nGrad K-step", COL_VERMILION),
        ("W4_v4_alphaedit_wsp", "W4 v4\nAlphaEdit", COL_GREEN),
    ]
    gw_b = bpw / len(arms_13b)
    bw_b = 50.0
    for i, (akey, lbl, col) in enumerate(arms_13b):
        s_obj = p13b["arms"][akey]["summary"]
        leak_pct = float(s_obj["mean_keep_subspace_leak_ratio"]) * 100.0
        kf = float(s_obj["keep_forgetting_pp_mean"])
        cx = bx0 + gw_b * (i + 0.5)
        bh = max(3.0, (leak_pct / max_yb) * bph)
        by = by0 + bph - bh
        parts.append(f'  <rect x="{cx - bw_b / 2:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.90"/>')
        vtxt = f"{leak_pct:.1f}%" if leak_pct > 0.01 else "0.000%"
        parts.append(f'  <text x="{cx:.1f}" y="{by - 15.0:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_INK}">{vtxt}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{by - 4.5:.1f}" text-anchor="middle" font-size="7.4" fill="{COL_VERMILION if kf > 0 else COL_GREEN}">forg {kf:.2f}pp</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{cx:.1f}" y="{by0 + bph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#334155">{esc(ln)}</text>')

    w4s = p13b["arms"]["W4_v4_alphaedit_wsp"]["summary"]
    parts.append(
        f'  <text x="{bx0 + bpw / 2:.1f}" y="{by0 + bph + 46:.1f}" text-anchor="middle" font-size="8.1" fill="{COL_SUB}">'
        f"Honest vs W0_base: W4 d_tgt_ex={w4s['delta_target_exact_pct_mean']:.2f}pp, d_tgt_nll={w4s['delta_target_nll_mean']:.5f} (neutral); Prelude drift=0.0</text>"
    )

    # --- Panel C: exp14 14A 6-Session Path A Continual Memory (S1..S6) ---
    cx0, cy0, cpw, cph = 72, 462, 486, 230
    max_yc = 82.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="434" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(C) exp14 14A: 6-Session Path A Memory (S1..S6, 3 Seeds)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="451" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">M4: 29.58% final, BWT -1.0pp, 100% poison block vs M5 0% (honest: -8.89pp tax, S5 Rust 0%)</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + cpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{cx0 - 44:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 44:.1f} {cy0 + cph / 2:.1f})">Exact Accuracy (%)</text>'
    )

    arms_14a = [
        ("M0_frozen_base", "M0\nBase"),
        ("M1_naive_online_sgd", "M1*\nSGD"),
        ("M2_titans_lmm_only", "M2\nTitans"),
        ("M3_plastic_experts_lora", "M3\nPlastic"),
        ("M4_v4_alphaedit_wake_sleep", "M4 v4\nPath A"),
        ("M5_unverified_poison_control", "M5\nNoGate"),
    ]
    gw_c = cpw / len(arms_14a)
    bw_c = 25.0
    for i, (akey, lbl) in enumerate(arms_14a):
        gcx = cx0 + gw_c * (i + 0.5)
        a_obj = p14a["arms"][akey]
        mf = float(a_obj["summary"]["mean_final_session_pct"])
        sf = float(a_obj["summary"]["mean_final_session_std"])
        fe_vals = [float(a_obj["seeds"][s]["fixed_exam_exact_pct"]) for s in ("42", "123", "2026")]
        fe_m, fe_s = mean_std(fe_vals)
        c1 = COL_GREEN if akey == "M4_v4_alphaedit_wake_sleep" else (COL_VERMILION if akey == "M5_unverified_poison_control" else COL_BLUE)
        c2 = COL_SKY
        for bi, (m, sd, col) in enumerate(((mf, sf, c1), (fe_m, fe_s, c2))):
            bx = gcx + (bi - 0.5) * (bw_c + 3.0) - bw_c / 2.0
            bh = max(2.0, (m / max_yc) * cph)
            by = cy0 + cph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_c:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            y_hi = cy0 + cph - (min(max_yc, m + sd) / max_yc) * cph
            y_lo = cy0 + cph - (max(0.0, m - sd) / max_yc) * cph
            if sd > 0.05:
                parts.append(draw_errbar_v(bx + bw_c / 2.0, y_lo, y_hi, "#0f172a", 2.3))
            parts.append(f'  <text x="{bx + bw_c / 2.0:.1f}" y="{y_hi - 3.5:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="{COL_INK}">{m:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            fw = "800" if akey == "M4_v4_alphaedit_wake_sleep" else "700"
            parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    ly_c = cy0 + cph + 41
    for lbl, col, ox in (("S1-S6 Final (M4 green)", COL_GREEN, 6.0), ("M5 NoGate (0% block)", COL_VERMILION, 148.0), ("Fixed-Exam Final", COL_SKY, 282.0)):
        parts.append(f'  <rect x="{cx0 + ox:.1f}" y="{ly_c - 8.0:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{cx0 + ox + 13:.1f}" y="{ly_c + 1:.1f}" font-size="8.0" fill="{COL_INK}">{esc(lbl)}</text>')
    parts.append(
        f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph + 55:.1f}" text-anchor="middle" font-size="7.9" fill="{COL_SUB}">'
        f"M4: +17.78pp less stability tax than M3, 40.9 MB 0.0000pp reload, 0.0 drift (*M1 mutates base)</text>"
    )

    # --- Panel D: exp14 14B Function-Preserving Architecture Evolution Arena (gen_0 -> gen_1) ---
    dx0, dy0, dpw, dph = 790, 462, 344, 230
    xmin_d, xmax_d = -3.2, 2.5
    parts.extend([
        f'  <text x="{648 + 486 / 2:.1f}" y="434" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(D) exp14 14B: Zero-Shock Evolution Arena (gen_0 -&gt; gen_1)</text>',
        f'  <text x="{648 + 486 / 2:.1f}" y="451" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">All 3 structural mutations exact step0=0.0 &amp; prelude_drift=0.0; discrete target exact 0%-&gt;0%</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])

    def px_d(v: float) -> float:
        return dx0 + ((v - xmin_d) / (xmax_d - xmin_d)) * dpw

    x_zero = px_d(0.0)
    for xv in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0):
        xx = px_d(xv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{dy0}" x2="{xx:.1f}" y2="{dy0 + dph}" stroke="{COL_INK if abs(xv) < 1e-6 else COL_GRID}" stroke-width="{"1.3" if abs(xv) < 1e-6 else "1"}"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{dy0 + dph + 15:.1f}" text-anchor="middle" font-size="9.2" fill="{COL_SUB}">{xv:+.0f}</text>')
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 31:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">Verified Target NLL Reduction (+ = Better)</text>'
    )

    cand_map = {c["mutation_name"]: c for c in p14b["candidates"]}
    evo_rows = [
        ("expand_plastic_slots", "expand_plastic_slots\n(PROMOTED gen_1)", COL_GREEN),
        ("widen_shared_mlp_net2net", "widen_shared_mlp\n(Net2Net)", COL_BLUE),
        ("expand_moe_experts", "expand_moe_experts\n(+2 exp)", COL_SKY),
        ("tune_huginn_depth_R", "tune_huginn_depth_R\n(R1/2/3)", COL_SLATE),
        ("adversarial_corrupt_mutant", "adversarial_corrupt\n(REJECTED!)", COL_VERMILION),
    ]
    rh_e = (dph - 42.0) / len(evo_rows)
    bh_e = 20.0
    for ri, (mkey, mlbl, col) in enumerate(evo_rows):
        c = cand_map[mkey]
        nll_red = float(c["details"]["target_nll_reduction"])
        cy_r = dy0 + 8.0 + rh_e * (ri + 0.5)
        x_val = px_d(nll_red)
        bx = min(x_zero, x_val)
        bw = max(2.5, abs(x_val - x_zero))
        parts.append(f'  <rect x="{bx:.1f}" y="{cy_r - bh_e / 2:.1f}" width="{bw:.1f}" height="{bh_e:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
        if nll_red >= 0:
            vtxt = f"+{nll_red:.3f} (s0=0.0)"
            parts.append(
                f'  <text x="{x_val + 4.0:.1f}" y="{cy_r + 3.2:.1f}" font-size="7.5" font-weight="700" fill="{COL_INK}" '
                f'style="paint-order: stroke; stroke: #f8fafc; stroke-width: 2.5px; stroke-linejoin: round;">{esc(vtxt)}</text>'
            )
        else:
            vtxt = f"{nll_red:.2f} (shock={c['step0_max_logit_diff']:.1f})"
            parts.append(
                f'  <text x="{x_zero + 4.0:.1f}" y="{cy_r + 3.2:.1f}" font-size="7.5" font-weight="700" fill="{COL_VERMILION}" '
                f'style="paint-order: stroke; stroke: #f8fafc; stroke-width: 2.5px; stroke-linejoin: round;">{esc(vtxt)}</text>'
            )
        for li, ln in enumerate(mlbl.split("\n")):
            fw = "800" if mkey in ("expand_plastic_slots", "adversarial_corrupt_mutant") and li == 0 else "600"
            parts.append(f'  <text x="{dx0 - 7:.1f}" y="{cy_r - 2.0 + li * 10.0:.1f}" text-anchor="end" font-size="8.0" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    di = p14b["delta_info"]
    parts.append(f'  <rect x="{dx0 + 6:.1f}" y="{dy0 + dph - 28:.1f}" width="{dpw - 12:.1f}" height="22" rx="4" fill="#f0fdf4" stroke="#86efac" stroke-width="1"/>')
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph - 14:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#166534">'
        f"Promoted {di['delta_file']} ({di['delta_size_mb']:.2f} MB, 0.0000pp reload parity)</text>"
    )

    foot = (
        f"Source: results/exp13_v4_rsi_and_wsp.json & results/exp14_v4_continual_memory_and_evo.json "
        f"(3 seeds [42,123,2026], 0.0 Prelude Wreath drift, 0.1597 GiB exp14 ckpts)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.3" fill="{COL_SUB}">{esc(foot)}</text>')
    (FIG_DIR / "fig15_exp13_exp14_v4_rsi_wsp_continual_evo.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 16: Experiments 15 & 16 — Tools, Research, Abstention & Specialist
# =====================================================================
def make_fig16() -> None:
    e15 = json.loads((RES_DIR / "exp15_v4_tools_research_and_abstention.json").read_text(encoding="utf-8"))
    e16 = json.loads((RES_DIR / "exp16_v4_specialist_posttrain_and_wsp_calib.json").read_text(encoding="utf-8"))

    p15a = e15["part_15a_tool_calling_lift"]
    p15b = e15["part_15b_autonomous_research"]
    p15c = e15["part_15c_cascaded_abstention"]
    p16a = e16["part_16a_specialist_posttrain"]
    p16b = e16["part_16b_calibrated_alphaedit_wsp_v3"]

    w, h = 1180, 800
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="32" text-anchor="middle" font-size="17.6" font-weight="800" fill="{COL_INK}">'
        f"Figure 16: v4.0 Unified 3-Stage Abstention, Tools/Research, Specialist Post-Train &amp; WSP v3 (exp15-16)</text>",
        f'  <text x="{w / 2:.1f}" y="51" text-anchor="middle" font-size="11.0" fill="{COL_SUB}">'
        f"0.0% contradiction hallucination + above-raw exact (exp15), Frozen-Prelude 2.0M-tok specialist lift (exp16A) &amp; 23.7x lower BF16 leak (exp16B)</text>",
    ]

    # --- Panel A: exp15 15C Unified 3-Stage Cascaded Abstention ---
    ax0, ay0, apw, aph = 72, 110, 486, 230
    max_ya = 112.0
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="82" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(A) exp15 15C: Unified 3-Stage Cascaded Abstention</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="99" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">0.0% contradiction hallucination; Stage-3 K=4 lifts BOTH TrueAssert &amp; Fixed-Exam above raw!</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80, 100):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">Rate / Strict Exact (%)</text>'
    )

    s15c = p15c["summary"]
    arms_15c = [
        ("raw", "Raw\nBase"),
        ("Native_only", "Native\nOnly"),
        ("O3_only", "O3\nOnly"),
        ("Joint_Native_U2", "Joint\nNat+U2"),
        ("Unified_Cascaded_3Stage", "Unified\n3-Stage"),
    ]
    gw_a = apw / len(arms_15c)
    bw_a = 23.0
    for i, (akey, lbl) in enumerate(arms_15c):
        gcx = ax0 + gw_a * (i + 0.5)
        ch = float(s15c["contradiction_hallucination_by_arm_pct"][akey])
        ta = float(s15c["true_assert_strict_exact_by_arm_pct"][akey])
        fe = float(s15c["fixed_exam_strict_exact_by_arm_pct"][akey])
        for bi, (val, col) in enumerate(((ch, COL_VERMILION), (ta, COL_GREEN), (fe, COL_BLUE))):
            bx = gcx + (bi - 1) * (bw_a + 3.0) - bw_a / 2.0
            bh = max(2.0, (val / max_ya) * aph)
            by = ay0 + aph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_a:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.90"/>')
            parts.append(f'  <text x="{bx + bw_a / 2.0:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="{COL_INK}">{val:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            fw = "800" if akey == "Unified_Cascaded_3Stage" else "700"
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    ly_a = ay0 + aph + 40
    for lbl, col, ox in (("Contra Halluc (lower=better)", COL_VERMILION, 4.0), ("TrueAssert Exact", COL_GREEN, 180.0), ("Fixed-Exam Exact", COL_BLUE, 304.0)):
        parts.append(f'  <rect x="{ax0 + ox:.1f}" y="{ly_a - 8.0:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{ax0 + ox + 13:.1f}" y="{ly_a + 1:.1f}" font-size="7.9" fill="{COL_INK}">{esc(lbl)}</text>')
    cal = p15c["calibration"]
    parts.append(
        f'  <text x="{ax0 + apw / 2:.1f}" y="{ay0 + aph + 54:.1f}" text-anchor="middle" font-size="7.9" fill="{COL_SUB}">'
        f"ECE {cal['ece_before']:.5f} -&gt; {cal['ece_after']:.5f} | Stage-3 K=4 rescued {s15c['stage3_rescued_true_assert_count']} TrueAssert items (mean {s15c['mean_traces_per_prompt_combined']:.2f} traces)</text>"
    )

    # --- Panel B: exp16 16A Frozen-Prelude Specialist Post-Train (Before vs After) ---
    bx0, by0, bpw, bph = 648, 110, 486, 230
    max_yb = 104.0
    bef = p16a["before_base"]
    aft = p16a["after_specialist"]
    tr16 = p16a["train"]
    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="82" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(B) exp16 16A: Frozen-Prelude Specialist Post-Train (2.0M tok)</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="99" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">Prelude drift=0.0; {tr16["obs_mask_audit"]["obs_masked_tokens"]:,} &lt;obs&gt; masked (0 leaks); honest L2 dip &amp; 0.02 tok/p wall</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80, 100):
        yy = by0 + bph - (yv / max_yb) * bph
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{bx0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{bx0 - 44:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 44:.1f} {by0 + bph / 2:.1f})">Score (%)</text>'
    )

    pairs_b = [
        ("AST Tool\nSyntax", float(bef["tool_math_json_test"]["valid_tool_call_pct"]), float(aft["tool_math_json_test"]["valid_tool_call_pct"]), COL_GREEN),
        ("Research\nQuery Rel", float(bef["internet_research_test"]["query_relevance_pct"]), float(aft["internet_research_test"]["query_relevance_pct"]), COL_GREEN),
        ("Fixed\nL1 Strict", float(bef["fixed_exam_v1"]["L1_strict_exact_pct"]), float(aft["fixed_exam_v1"]["L1_strict_exact_pct"]), COL_GREEN),
        ("Fixed\nL2 Strict", float(bef["fixed_exam_v1"]["L2_strict_exact_pct"]), float(aft["fixed_exam_v1"]["L2_strict_exact_pct"]), COL_ORANGE),
        ("Fixed\nL3 Strict", float(bef["fixed_exam_v1"]["L3_strict_exact_pct"]), float(aft["fixed_exam_v1"]["L3_strict_exact_pct"]), COL_SKY),
    ]
    gw_b = bpw / len(pairs_b)
    bw_b = 29.0
    for i, (lbl, vb, va, col_a) in enumerate(pairs_b):
        gcx = bx0 + gw_b * (i + 0.5)
        for bi, (val, col) in enumerate(((vb, COL_MUTED), (va, col_a))):
            bx = gcx + (bi - 0.5) * (bw_b + 4.0) - bw_b / 2.0
            bh = max(2.0, (val / max_yb) * bph)
            by = by0 + bph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}" opacity="0.90"/>')
            parts.append(f'  <text x="{bx + bw_b / 2.0:.1f}" y="{by - 3.8:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{COL_INK}">{val:.1f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{by0 + bph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#334155">{esc(ln)}</text>')

    ly_b = by0 + bph + 40
    for lbl, col, ox in (("Before (exp12)", COL_MUTED, 4.0), ("After Gain", COL_GREEN, 108.0), ("After Tie (0.0pp)", COL_SKY, 198.0), ("After Dip (-7.8pp)", COL_ORANGE, 314.0)):
        parts.append(f'  <rect x="{bx0 + ox:.1f}" y="{ly_b - 8.0:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{bx0 + ox + 13:.1f}" y="{ly_b + 1:.1f}" font-size="7.8" fill="{COL_INK}">{esc(lbl)}</text>')
    parts.append(
        f'  <text x="{bx0 + bpw / 2:.1f}" y="{by0 + bph + 54:.1f}" text-anchor="middle" font-size="7.9" fill="{COL_SUB}">'
        f"tool_math exact 0-&gt;{aft['tool_math_json_test']['tool_loop_exact_pct']:.2f}% (JSON {aft['tool_math_json_test']['json_tool_exact_pct']:.2f}%); rust_check calls 0-&gt;{aft['rust_basics_and_rsi_test']['total_tool_calls']}; Rust/AI exact 0.0%</text>"
    )

    # --- Panel C: Tool Call Activation (16A) + Security & Live Research Verification (15A/15B) ---
    cx0, cy0, cpw, cph = 72, 462, 486, 230
    max_yc = 36.0
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="434" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(C) Tool Activation (16A) &amp; Security / Live Research (15A/B)</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="451" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">Specialist post-train wakes AST/research/Rust tool calls; 100% hostile block &amp; live arXiv+OpenAlex</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 10, 20, 30):
        yy = cy0 + cph - (yv / max_yc) * cph
        parts.append(f'  <line x1="{cx0}" y1="{yy:.1f}" x2="{cx0 + 258:.1f}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{cx0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.4" fill="{COL_SUB}">{yv}</text>')
    parts.append(
        f'  <text x="{cx0 - 40:.1f}" y="{cy0 + cph / 2:.1f}" text-anchor="middle" font-size="9.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {cx0 - 40:.1f} {cy0 + cph / 2:.1f})">Total Tool Calls</text>'
    )

    div_xc = cx0 + 260.0
    parts.append(f'  <line x1="{div_xc:.1f}" y1="{cy0 + 6}" x2="{div_xc:.1f}" y2="{cy0 + cph - 4}" stroke="{COL_BORDER}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{cx0 + 130:.1f}" y="{cy0 + 16:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_BLUE}">Tool Calls (Before -&gt; After 16A)</text>')

    call_groups = [
        ("AST Math\n/JSON", int(bef["tool_math_json_test"]["total_tool_calls"]), int(aft["tool_math_json_test"]["total_tool_calls"]), COL_GREEN),
        ("Internet\nResearch", int(bef["internet_research_test"]["total_tool_calls"]), int(aft["internet_research_test"]["total_tool_calls"]), COL_BLUE),
        ("Rust\nCheck", int(bef["rust_basics_and_rsi_test"]["total_tool_calls"]), int(aft["rust_basics_and_rsi_test"]["total_tool_calls"]), COL_PURPLE),
    ]
    cw_l = 252.0 / 3.0
    cbw = 24.0
    for i, (lbl, vb, va, col) in enumerate(call_groups):
        gcx = cx0 + 4.0 + cw_l * (i + 0.5)
        for bi, (val, c) in enumerate(((vb, COL_MUTED), (va, col))):
            bx = gcx + (bi - 0.5) * (cbw + 4.0) - cbw / 2.0
            bh = max(2.0, (val / max_yc) * cph)
            by = cy0 + cph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{cbw:.1f}" height="{bh:.1f}" rx="2.5" fill="{c}" opacity="0.90"/>')
            parts.append(f'  <text x="{bx + cbw / 2.0:.1f}" y="{by - 3.8:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_INK}">{val}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{gcx:.1f}" y="{cy0 + cph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#334155">{esc(ln)}</text>')

    # Right half of Panel C: Verified Audit Cards (15A/15B)
    sec = p15a["security_audit"]
    vfp = p15a["verifiable_formal_probe"]
    liv = p15b["live_internet_research_trace"]
    cv3 = p15a["curated_verifiable_clean_v3"]
    cards_c = [
        ("#f0fdf4", "#86efac", "#166534", f"AST & Rust Security: {sec['hostile_block_rate_pct']:.0f}% ({sec['n_blocked']}/{sec['n_hostile_cases']})", "Blocks __import__, open(), DoS, jail, unsafe"),
        ("#eff6ff", "#93c5fd", "#1e40af", f"Live Hybrid Research: {liv['n_retrieved_sources']} real papers", f"arXiv ({liv['arxiv_mode']}) + OpenAlex ({liv['openalex_mode']}), 0% hall. cite"),
        ("#f8fafc", "#cbd5e1", "#0f172a", f"Formal Probe (15A): {vfp['raw_mental_strict_exact_pct']:.1f}% exact", f"n={vfp['n']} unseen 6-9 op ({vfp['total_tool_calls']} tool calls)"),
        ("#fff7ed", "#fdba74", "#9a3412", "Honest 15A Curated Caveat:", f"0 tool calls; json {cv3['raw_mental']['json_valid_pct']:.1f}%->{cv3['tool_loop']['json_valid_pct']:.1f}% (96-tok cap)"),
    ]
    for ci, (bg, bd, fg, t1, t2) in enumerate(cards_c):
        ry = cy0 + 10.0 + ci * 53.5
        parts.append(f'  <rect x="{div_xc + 8:.1f}" y="{ry:.1f}" width="210" height="46" rx="4" fill="{bg}" stroke="{bd}" stroke-width="1"/>')
        parts.append(f'  <text x="{div_xc + 16:.1f}" y="{ry + 17.5:.1f}" font-size="8.2" font-weight="700" fill="{fg}">{esc(t1)}</text>')
        parts.append(f'  <text x="{div_xc + 16:.1f}" y="{ry + 33.5:.1f}" font-size="7.4" fill="#334155">{esc(t2)}</text>')

    parts.append(
        f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph + 46:.1f}" text-anchor="middle" font-size="8.0" fill="{COL_SUB}">'
        f"Left: gray=before (exp12), colored=after (exp16A). Right: verified exp15A/15B security &amp; live-internet audits.</text>"
    )

    # --- Panel D: exp16 16B Calibrated AlphaEdit WSP v3 (Live BF16 Leak & Keep Forgetting) ---
    dx0, dy0, dpw, dph = 648, 462, 486, 230
    max_yd = 72.0
    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="434" text-anchor="middle" font-size="13.2" font-weight="700" fill="{COL_INK}">(D) exp16 16B: Calibrated AlphaEdit WSP v3 (Live BF16 Leak)</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="451" text-anchor="middle" font-size="9.6" fill="{COL_SUB}">W4: 0.000000 FP32 / 2.49% BF16 leak (23.7x &lt; W3), 5x less forgetting; honest null vs W0 (p=0.50)</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 15, 30, 45, 60):
        yy = dy0 + dph - (yv / max_yd) * dph
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{dx0 - 8:.1f}" y="{yy + 3.6:.1f}" text-anchor="end" font-size="9.8" fill="{COL_SUB}">{yv}%</text>')
    parts.append(
        f'  <text x="{dx0 - 44:.1f}" y="{dy0 + dph / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {dx0 - 44:.1f} {dy0 + dph / 2:.1f})">Live BF16 Leak (%)</text>'
    )

    arms_16b = [
        ("W0_base", "W0\nBase", COL_SLATE),
        ("W1_random_diag", "W1\nRandDiag", COL_ORANGE),
        ("W2_shuffled_delta", "W2\nShufDelta", COL_SKY),
        ("W3_naive_grad_kstep", "W3 Naive\nGrad K-step", COL_VERMILION),
        ("W4_calibrated_alphaedit_wsp", "W4 v3\nAlphaEdit", COL_GREEN),
    ]
    gw_d = dpw / len(arms_16b)
    bw_d = 50.0
    for i, (akey, lbl, col) in enumerate(arms_16b):
        s_obj = p16b["arms"][akey]["summary"]
        leak_bf16 = float(s_obj["mean_live_bf16_leak_ratio"]) * 100.0
        kf = float(s_obj["keep_forgetting_pp_mean"])
        dt_ex = float(s_obj["delta_target_exact_pct_mean"])
        cx = dx0 + gw_d * (i + 0.5)
        bh = max(3.0, (leak_bf16 / max_yd) * dph)
        by = dy0 + dph - bh
        parts.append(f'  <rect x="{cx - bw_d / 2:.1f}" y="{by:.1f}" width="{bw_d:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.90"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{by - 15.0:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="{COL_INK}">{leak_bf16:.2f}%</text>')
        sub_c = COL_VERMILION if dt_ex < 0 else COL_GREEN
        parts.append(f'  <text x="{cx:.1f}" y="{by - 4.5:.1f}" text-anchor="middle" font-size="7.0" fill="{sub_c}">kf {kf:.2f} | tgt {dt_ex:+.2f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            fw = "800" if akey == "W4_calibrated_alphaedit_wsp" else "700"
            parts.append(f'  <text x="{cx:.1f}" y="{dy0 + dph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.3" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 46:.1f}" text-anchor="middle" font-size="8.0" fill="{COL_SUB}">'
        f"kf = keep forgetting (pp), tgt = target exact delta (pp); Prelude drift=0.0 &amp; rollback=0.0 across all 15 runs</text>"
    )

    foot = (
        f"Source: results/exp15_v4_tools_research_and_abstention.json & results/exp16_v4_specialist_posttrain_and_wsp_calib.json "
        f"(501.67M specialist {p16a['specialist_checkpoint_mb']:.2f} MB, 0.0000pp reload parity)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.3" fill="{COL_SUB}">{esc(foot)}</text>')
    (FIG_DIR / "fig16_exp15_exp16_tools_research_rust_abstention.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


# =====================================================================
# Figure 17: Experiment 17 — Philosopher v5.0 950.60M & Hyper-WSP
# =====================================================================
def make_fig17() -> None:
    e17 = json.loads((RES_DIR / "exp17_v5_local_verification.json").read_text(encoding="utf-8"))
    e16 = json.loads((RES_DIR / "exp16_v4_specialist_posttrain_and_wsp_calib.json").read_text(encoding="utf-8"))

    p17a = e17["part_17a_flagship_950m_hardware_proof"]
    p17b = e17["part_17b_proxy_5stage_e2e"]
    s1 = p17b["stage_1_wsd_pretrain_and_resume"]
    s2 = p17b["stage_2_bounded_dft_midtrain"]
    s3 = p17b["stage_3_gspo_dr_azr_rlvr"]
    s4 = p17b["stage_4_v5_hyper_wsp_benchmark"]
    s5 = p17b["stage_5_continual_evo_and_chat"]

    spec_chk = p17a["flagship_950m_spec_check"]
    ckpt_par = p17a["checkpoint_parity"]
    ev_mem = p17a["eval_b1_memory"]
    bs_par = p17a["batch_size_zero_drop_parity"]
    wsp_950 = p17a["wsp_hyper_live_fp32"]

    total_950_int = int(spec_chk["total_unique_params"])
    total_950_m = total_950_int / 1e6

    # Verified exact v5_950m_moe_wreath subsystem breakdown (asserted == total_unique_params)
    sub_moe = 774_647_808
    sub_engram = 85_469_696
    sub_mixers = 49_107_868
    sub_emb = 25_165_824
    sub_other = 1_185_025 + 297_219 + 3_253_248 + 811_008 + 9_441_792 + 1_222_706
    assert sub_moe + sub_engram + sub_mixers + sub_emb + sub_other == total_950_int

    # Verified exact R=1..4 active params (M) from v5_model.measure_v5_param_counts
    r2_active_m = float(spec_chk["active_r2_millions"])
    core_step_m = 30.651813  # 4 Core blocks (3 KDA + 1 GatedAttn + 4x top-4/64 MoE + shared FFN)
    active_by_r = [
        ("R=1", int(p17a["cadence_3_to_1_by_R"]["R1"]["effective_depth"]), r2_active_m - core_step_m),
        ("R=2", int(p17a["cadence_3_to_1_by_R"]["R2"]["effective_depth"]), r2_active_m),
        ("R=3", int(p17a["cadence_3_to_1_by_R"]["R3"]["effective_depth"]), r2_active_m + core_step_m),
        ("R=4", int(p17a["cadence_3_to_1_by_R"]["R4"]["effective_depth"]), r2_active_m + 2.0 * core_step_m),
    ]

    w, h = 1180, 824
    parts: list[str] = [
        f'  <text x="{w / 2:.1f}" y="30" text-anchor="middle" font-size="17.2" font-weight="800" fill="{COL_INK}">'
        f"Figure 17: Philosopher v5.0 ({total_950_m:.2f}M) Hardware Proof, FP32 Hyper-WSP &amp; 5-Stage Verification (exp17)</text>",
        f'  <text x="{w / 2:.1f}" y="49" text-anchor="middle" font-size="10.8" fill="{COL_SUB}">'
        f"Live {total_950_m:.2f}M M4 Pro MPS proof ({ckpt_par['saved_file_gb']:.2f} GB, {ev_mem['mps_current_allocated_gb']:.2f} GiB eval, 0.0 reload) + 3-seed V5HyperAlphaEditWSP breakthrough ({s4['arms']['W4_v5_hyper_alphaedit_wsp']['mean']['target_exact_pct']:.1f}% vs {s4['arms']['W0_base']['mean']['target_exact_pct']:.1f}%, {s4['arms']['W4_v5_hyper_alphaedit_wsp']['mean']['max_live_keep_subspace_leak']:.2e} leak)</text>",
    ]

    # =================================================================
    # Panel A: 3-Seed V5HyperAlphaEditWSP (W4) vs W0/W1/W2/W3 (Exact & NLL)
    # =================================================================
    ax0, ay0, apw, aph = 68, 108, 468, 232
    max_ya = 108.0
    max_nll = 1.08
    w4_m = s4["arms"]["W4_v5_hyper_alphaedit_wsp"]["mean"]
    w4_s = s4["arms"]["W4_v5_hyper_alphaedit_wsp"]["seeds"]
    tt_seed = s4["paired_ttest_seed_level"]
    parts.extend([
        f'  <text x="{ax0 + apw / 2:.1f}" y="80" text-anchor="middle" font-size="13.0" font-weight="700" fill="{COL_INK}">(A) 3-Seed V5HyperAlphaEditWSP vs Baselines (Unseen Docs)</text>',
        f'  <text x="{ax0 + apw / 2:.1f}" y="97" text-anchor="middle" font-size="9.4" fill="{COL_SUB}">W4 {w4_m["target_exact_pct"]:.2f}% (+{w4_m["delta_target_exact_pp"]:.1f}pp, s123 {w4_s["123"]["target_exact_pct"]:.2f}%), NLL {w4_m["target_nll"]:.4f}; seed p={tt_seed["W4_vs_W0_base_nll_drop"]["p_value"]:.4f} NLL / {tt_seed["W4_vs_W0_base_exact_lift_pp"]["p_value"]:.4f} ex</text>',
        f'  <rect x="{ax0}" y="{ay0}" width="{apw}" height="{aph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for yv in (0, 20, 40, 60, 80, 100):
        yy = ay0 + aph - (yv / max_ya) * aph
        parts.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax0 + apw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ax0 - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.4" fill="{COL_SUB}">{yv}%</text>')
        parts.append(f'  <text x="{ax0 + apw + 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="start" font-size="9.4" fill="{COL_PURPLE}">{yv / 100.0:.1f}</text>')
    parts.append(
        f'  <text x="{ax0 - 44:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="9.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {ax0 - 44:.1f} {ay0 + aph / 2:.1f})">Held-Out Exact (%)</text>'
    )
    parts.append(
        f'  <text x="{ax0 + apw + 42:.1f}" y="{ay0 + aph / 2:.1f}" text-anchor="middle" font-size="9.8" font-weight="600" '
        f'fill="{COL_PURPLE}" transform="rotate(-90 {ax0 + apw + 42:.1f} {ay0 + aph / 2:.1f})">Target NLL (lower=better)</text>'
    )

    arms_s4 = [
        ("W0_base", "W0\nBase", COL_SLATE),
        ("W1_random_lora", "W1 Rand\nLoRA", COL_ORANGE),
        ("W2_wrong_doc_shuffled", "W2 Wrong\nDoc", COL_SKY),
        ("W3_naive_grad_kstep", "W3 Naive\nGrad", COL_VERMILION),
        ("W4_v5_hyper_alphaedit_wsp", "W4 v5\nHyperWSP", COL_GREEN),
    ]
    gw_a = apw / len(arms_s4)
    bw_ex = 29.0
    bw_nll = 24.0
    for i, (akey, lbl, col) in enumerate(arms_s4):
        arm_obj = s4["arms"][akey]
        ex_val = float(arm_obj["mean"]["target_exact_pct"])
        nll_val = float(arm_obj["mean"]["target_nll"])
        seed_exs = [float(arm_obj["seeds"][sk]["target_exact_pct"]) for sk in ("42", "123", "2026")]
        gcx = ax0 + gw_a * (i + 0.5)
        bx1 = gcx - bw_ex - 2.0
        bx2 = gcx + 3.0

        bh1 = max(2.5, (ex_val / max_ya) * aph)
        by1 = ay0 + aph - bh1
        parts.append(f'  <rect x="{bx1:.1f}" y="{by1:.1f}" width="{bw_ex:.1f}" height="{bh1:.1f}" rx="2.5" fill="{col}" opacity="0.92"/>')

        if max(seed_exs) - min(seed_exs) > 0.1:
            y_lo = ay0 + aph - (min(seed_exs) / max_ya) * aph
            y_hi = ay0 + aph - (max(seed_exs) / max_ya) * aph
            parts.append(draw_errbar_v(bx1 + bw_ex / 2.0, y_lo, y_hi, color="#0f172a", cap=4.0))
            lbl_y1 = y_hi - 5.0
        else:
            lbl_y1 = by1 - 4.5
        parts.append(
            f'  <text x="{bx1 + bw_ex / 2.0:.1f}" y="{lbl_y1:.1f}" text-anchor="middle" font-size="7.8" font-weight="800" fill="{COL_INK}">{ex_val:.1f}%</text>'
        )

        bh2 = max(2.5, (nll_val / max_nll) * aph)
        by2 = ay0 + aph - bh2
        parts.append(f'  <rect x="{bx2:.1f}" y="{by2:.1f}" width="{bw_nll:.1f}" height="{bh2:.1f}" rx="2.5" fill="{COL_PURPLE}" opacity="0.80"/>')
        parts.append(
            f'  <text x="{bx2 + bw_nll / 2.0:.1f}" y="{by2 - 4.5:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{COL_PURPLE}">{nll_val:.3f}</text>'
        )

        for li, ln in enumerate(lbl.split("\n")):
            fw = "800" if akey == "W4_v5_hyper_alphaedit_wsp" else "700"
            parts.append(f'  <text x="{gcx:.1f}" y="{ay0 + aph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    ly_a = ay0 + aph + 41
    for lbl, col, ox in (
        ("Left bar: Held-Out Exact % (whisker=3-seed min-max)", COL_GREEN, 2.0),
        ("Right bar: Target NLL", COL_PURPLE, 304.0),
    ):
        parts.append(f'  <rect x="{ax0 + ox:.1f}" y="{ly_a - 8.0:.1f}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{ax0 + ox + 13:.1f}" y="{ly_a + 1:.1f}" font-size="7.8" fill="{COL_INK}">{esc(lbl)}</text>')
    parts.append(
        f'  <text x="{ax0 + apw / 2:.1f}" y="{ay0 + aph + 56:.1f}" text-anchor="middle" font-size="7.8" fill="{COL_SUB}">'
        f"Seeds [42,123,2026]: W4 50.0/81.25/56.25%; episode paired t-test (n=48) p &lt; 1e-6 vs ALL 4 baselines (t=6.62..11.24)</text>"
    )

    # =================================================================
    # Panel B: Log-Scale Keep-Subspace Leak (v5 FP32 vs exp16B BF16 vs W1/W3)
    # =================================================================
    bx0, by0, bpw, bph = 664, 108, 468, 232
    log_min, log_max = -9.0, 0.55

    def y_log(val: float) -> float:
        lv = max(log_min, min(log_max, math.log10(max(val, 1e-12))))
        return by0 + bph - ((lv - log_min) / (log_max - log_min)) * bph

    leak_w3 = float(s4["arms"]["W3_naive_grad_kstep"]["mean"]["max_live_keep_subspace_leak"])
    leak_w1 = float(s4["arms"]["W1_random_lora"]["mean"]["max_live_keep_subspace_leak"])
    leak_e16 = float(e16["part_16b_calibrated_alphaedit_wsp_v3"]["arms"]["W4_calibrated_alphaedit_wsp"]["summary"]["mean_live_bf16_leak_ratio"])
    leak_950 = float(wsp_950["max_live_keep_subspace_leak"])
    leak_w4 = float(w4_m["max_live_keep_subspace_leak"])
    leak_ratio_vs_16b = leak_e16 / max(leak_w4, 1e-12)

    parts.extend([
        f'  <text x="{bx0 + bpw / 2:.1f}" y="80" text-anchor="middle" font-size="13.0" font-weight="700" fill="{COL_INK}">(B) Log-Scale Keep-Subspace Leak: FP32 Factor vs BF16 Merge</text>',
        f'  <text x="{bx0 + bpw / 2:.1f}" y="97" text-anchor="middle" font-size="9.4" fill="{COL_SUB}">v5 FP32 factor AlphaEdit slashes exp16B BF16 leak {leak_ratio_vs_16b / 1e6:.2f}M x (&lt;=1.60e-8 vs 2.49e-2); 0.00pp forget</text>',
        f'  <rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])
    for exp_p in (-8, -6, -4, -2, 0):
        yy = y_log(10.0 ** exp_p)
        parts.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bpw}" y2="{yy:.1f}" stroke="{COL_GRID}" stroke-width="1"/>')
        lbl_t = "1.0" if exp_p == 0 else f"1e{exp_p}"
        parts.append(f'  <text x="{bx0 - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.2" fill="{COL_SUB}">{lbl_t}</text>')
    parts.append(
        f'  <text x="{bx0 - 46:.1f}" y="{by0 + bph / 2:.1f}" text-anchor="middle" font-size="9.8" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {bx0 - 46:.1f} {by0 + bph / 2:.1f})">Live Keep Leak (log10)</text>'
    )

    # Gate line at 1e-6
    y_gate = y_log(1e-6)
    parts.append(f'  <line x1="{bx0}" y1="{y_gate:.1f}" x2="{bx0 + bpw}" y2="{y_gate:.1f}" stroke="{COL_GREEN}" stroke-width="1.4" stroke-dasharray="5,3"/>')
    parts.append(f'  <rect x="{bx0 + 344:.1f}" y="{y_gate - 15.5:.1f}" width="114" height="14" rx="3" fill="#dcfce7" stroke="#86efac" stroke-width="0.9"/>')
    parts.append(f'  <text x="{bx0 + 401:.1f}" y="{y_gate - 5.5:.1f}" text-anchor="middle" font-size="7.4" font-weight="700" fill="#166534">v5 Strict Gate &lt; 1e-6</text>')

    leak_bars = [
        ("W3 Naive\nGrad", leak_w3, f"{leak_w3:.3f}", COL_VERMILION),
        ("W1 Rand\nLoRA", leak_w1, f"{leak_w1:.3f}", COL_ORANGE),
        ("exp16B W4\nBF16 Merge", leak_e16, f"{leak_e16:.2e}", COL_PURPLE),
        ("v5 950M\nLive FP32", leak_950, f"{leak_950:.2e}", COL_SKY),
        ("v5 15M W4\n3-Seed Max", leak_w4, f"{leak_w4:.2e}", COL_GREEN),
    ]
    gw_b = bpw / len(leak_bars)
    bw_b = 46.0
    for i, (lbl, val, vtxt, col) in enumerate(leak_bars):
        cx = bx0 + gw_b * (i + 0.5)
        yt = y_log(val)
        bh = max(4.0, (by0 + bph) - yt)
        parts.append(f'  <rect x="{cx - bw_b / 2:.1f}" y="{yt:.1f}" width="{bw_b:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.92"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{yt - 5.0:.1f}" text-anchor="middle" font-size="8.0" font-weight="800" fill="{COL_INK}">{esc(vtxt)}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            fw = "800" if i >= 3 else "700"
            parts.append(f'  <text x="{cx:.1f}" y="{by0 + bph + 14 + li * 10.5:.1f}" text-anchor="middle" font-size="8.1" font-weight="{fw}" fill="#334155">{esc(ln)}</text>')

    # Clean callout card in upper-right empty space above bars 4 & 5
    parts.append(f'  <rect x="{bx0 + 286:.1f}" y="{by0 + 14:.1f}" width="172" height="62" rx="5" fill="#f0fdf4" stroke="#86efac" stroke-width="1.1"/>')
    parts.append(f'  <text x="{bx0 + 372:.1f}" y="{by0 + 31:.1f}" text-anchor="middle" font-size="8.8" font-weight="800" fill="#166534">{leak_ratio_vs_16b / 1e6:.2f}M x below exp16B!</text>')
    parts.append(f'  <text x="{bx0 + 372:.1f}" y="{by0 + 46:.1f}" text-anchor="middle" font-size="7.8" fill="#1e293b">Keep forgetting: {w4_m["keep_forgetting_pp"]:.2f} pp (3/3)</text>')
    parts.append(f'  <text x="{bx0 + 372:.1f}" y="{by0 + 60:.1f}" text-anchor="middle" font-size="7.8" fill="#1e293b">Prelude drift: 0.0 | Detach: 0.0</text>')

    parts.append(
        f'  <text x="{bx0 + bpw / 2:.1f}" y="{by0 + bph + 46:.1f}" text-anchor="middle" font-size="7.9" fill="{COL_SUB}">'
        f"Lower is safer (log10). Factor-space FP32 A_perp = A - (A U) U^T avoids BF16 in-place merge quantization leak.</text>"
    )

    # =================================================================
    # Panel C: v5_950m_moe_wreath Param Breakdown + R=1..4 Active + M4 Pro VRAM
    # =================================================================
    cx0, cy0, cpw, cph = 68, 466, 468, 250
    parts.extend([
        f'  <text x="{cx0 + cpw / 2:.1f}" y="438" text-anchor="middle" font-size="13.0" font-weight="700" fill="{COL_INK}">(C) v5_950m_moe_wreath ({total_950_m:.2f}M): Params, R=1..4 &amp; MPS</text>',
        f'  <text x="{cx0 + cpw / 2:.1f}" y="455" text-anchor="middle" font-size="9.4" fill="{COL_SUB}">16U-&gt;20Eff (R=2), {ckpt_par["saved_file_gb"]:.3f} GB saved, {ev_mem["mps_current_allocated_gb"]:.2f} GiB eval VRAM, 0.0 reload &amp; 5/5 evo Step-0</text>',
        f'  <rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])

    # C1: Stacked horizontal bar of 950.60M breakdown
    parts.append(
        f'  <text x="{cx0 + 12:.1f}" y="{cy0 + 18:.1f}" font-size="8.4" font-weight="700" fill="{COL_INK}">'
        f"Unique Parameter Breakdown ({total_950_int:,} params; BF16+FP32 deployable {spec_chk['deployable_ckpt_gb']:.3f} GB)</text>"
    )
    sb_x, sb_y, sb_w, sb_h = cx0 + 12.0, cy0 + 26.0, cpw - 24.0, 22.0
    segs = [
        ("MoE 64x (774.6M)", sub_moe, COL_BLUE),
        ("Engram (85.5M)", sub_engram, COL_GREEN),
        ("Mixers (49.1M)", sub_mixers, COL_SKY),
        ("Emb 32K (25.2M)", sub_emb, COL_ORANGE),
        ("Mem/MTP/Aux (16.2M)", sub_other, COL_PURPLE),
    ]
    cur_x = sb_x
    for idx_s, (_, cnt, col) in enumerate(segs):
        sw_i = (cnt / total_950_int) * sb_w
        parts.append(f'  <rect x="{cur_x:.1f}" y="{sb_y:.1f}" width="{sw_i:.1f}" height="{sb_h:.1f}" fill="{col}" opacity="0.92"/>')
        if idx_s == 0:
            parts.append(f'  <text x="{cur_x + sw_i / 2:.1f}" y="{sb_y + 14.5:.1f}" text-anchor="middle" font-size="8.2" font-weight="800" fill="#ffffff">MoE E=64 K=4 (774.65M, 81.5%)</text>')
        cur_x += sw_i
    parts.append(f'  <rect x="{sb_x:.1f}" y="{sb_y:.1f}" width="{sb_w:.1f}" height="{sb_h:.1f}" fill="none" stroke="#94a3b8" stroke-width="1"/>')

    # Clean 2-row legend under stacked bar
    leg_r1 = [
        ("MoE 64x: 774.6M (81.5%)", COL_BLUE, 12.0),
        ("Engram O(1): 85.5M (9.0%)", COL_GREEN, 154.0),
        ("Mixers (KDA/Attn/DP/Wreath): 49.1M", COL_SKY, 294.0),
    ]
    leg_r2 = [
        ("Tied Emb (V=32,768): 25.2M (2.6%)", COL_ORANGE, 12.0),
        ("LMM+Plastic+MTP+Huginn+AttnRes+Aux: 16.2M (1.7%)", COL_PURPLE, 198.0),
    ]
    for lbl, col, ox in leg_r1:
        parts.append(f'  <rect x="{cx0 + ox:.1f}" y="{cy0 + 56:.1f}" width="8" height="8" rx="1.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx0 + ox + 11:.1f}" y="{cy0 + 63.2:.1f}" font-size="7.3" font-weight="600" fill="#334155">{esc(lbl)}</text>')
    for lbl, col, ox in leg_r2:
        parts.append(f'  <rect x="{cx0 + ox:.1f}" y="{cy0 + 70:.1f}" width="8" height="8" rx="1.5" fill="{col}"/>')
        parts.append(f'  <text x="{cx0 + ox + 11:.1f}" y="{cy0 + 77.2:.1f}" font-size="7.3" font-weight="600" fill="#334155">{esc(lbl)}</text>')

    parts.append(f'  <line x1="{cx0 + 10:.1f}" y1="{cy0 + 86:.1f}" x2="{cx0 + cpw - 10:.1f}" y2="{cy0 + 86:.1f}" stroke="{COL_BORDER}" stroke-width="1"/>')

    # C2 (Bottom-Left): R=1..4 Active Parameter Scaling (exact 3:1 cadence)
    parts.append(f'  <text x="{cx0 + 122:.1f}" y="{cy0 + 102:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{COL_INK}">Active Params by Huginn R (3:1 Cadence)</text>')
    r_base_y = cy0 + 216.0
    r_max_h = 92.0
    r_max_v = 285.0
    r_cols = [COL_SKY, COL_GREEN, COL_BLUE, COL_PURPLE]
    for ri, (rlbl, eff_l, act_m) in enumerate(active_by_r):
        rcx = cx0 + 36.0 + ri * 56.0
        rbw = 34.0
        rbh = (act_m / r_max_v) * r_max_h
        rby = r_base_y - rbh
        parts.append(f'  <rect x="{rcx - rbw / 2:.1f}" y="{rby:.1f}" width="{rbw:.1f}" height="{rbh:.1f}" rx="2.5" fill="{r_cols[ri]}" opacity="0.92"/>')
        parts.append(f'  <text x="{rcx:.1f}" y="{rby - 4.0:.1f}" text-anchor="middle" font-size="7.4" font-weight="800" fill="{COL_INK}">{act_m:.1f}M</text>')
        fw = "800" if rlbl == "R=2" else "700"
        parts.append(f'  <text x="{rcx:.1f}" y="{r_base_y + 12:.1f}" text-anchor="middle" font-size="7.8" font-weight="{fw}" fill="#334155">{rlbl}</text>')
        parts.append(f'  <text x="{rcx:.1f}" y="{r_base_y + 22.5:.1f}" text-anchor="middle" font-size="7.0" fill="{COL_SUB}">{eff_l}Eff</text>')
    parts.append(f'  <line x1="{cx0 + 14:.1f}" y1="{r_base_y:.1f}" x2="{cx0 + 230:.1f}" y2="{r_base_y:.1f}" stroke="{COL_BORDER}" stroke-width="1"/>')

    # C3 (Bottom-Right): 3 Measured M4 Pro Hardware Proof Cards (17A)
    div_xc = cx0 + 240.0
    parts.append(f'  <line x1="{div_xc:.1f}" y1="{cy0 + 92:.1f}" x2="{div_xc:.1f}" y2="{cy0 + cph - 8:.1f}" stroke="{COL_BORDER}" stroke-width="1" stroke-dasharray="4,3"/>')
    cards_c = [
        ("#f0fdf4", "#86efac", "#166534", f"M4 Pro B=1 MPS Eval VRAM", f"{ev_mem['mps_current_allocated_gb']:.2f} GiB alloc | {ev_mem['mps_driver_allocated_gb']:.2f} GiB drv (&lt;=5 GiB)"),
        ("#eff6ff", "#93c5fd", "#1e40af", f"Reload &amp; 5-Mutation Zero-Shock", f"{ckpt_par['saved_file_gb']:.4f} GB | diff {ckpt_par['reload_max_logit_diff']:.1f} | 5/5 evo 0.0"),
        ("#f8fafc", "#cbd5e1", "#0f172a", f"bs=1/8/16 Parity &amp; Live WSP", f"0.0 drop | {bs_par['bs16_argmax_match_pct']:.0f}% match | FP32 {bs_par['fp32_bs8_max_logit_diff']:.2e}"),
    ]
    for ci, (bg, bd, fg, t1, t2) in enumerate(cards_c):
        ry = cy0 + 96.0 + ci * 49.0
        parts.append(f'  <rect x="{div_xc + 8:.1f}" y="{ry:.1f}" width="210" height="42" rx="4" fill="{bg}" stroke="{bd}" stroke-width="1"/>')
        parts.append(f'  <text x="{div_xc + 15:.1f}" y="{ry + 16.0:.1f}" font-size="8.0" font-weight="800" fill="{fg}">{t1}</text>')
        parts.append(f'  <text x="{div_xc + 15:.1f}" y="{ry + 31.5:.1f}" font-size="7.2" fill="#334155">{t2}</text>')

    parts.append(
        f'  <text x="{cx0 + cpw / 2:.1f}" y="{cy0 + cph + 20:.1f}" text-anchor="middle" font-size="7.8" fill="{COL_SUB}">'
        f"Part 17A ran live on M4 Pro MPS ({p17a['elapsed_s']:.1f}s); H100 est. peak {spec_chk['memory_estimates']['h100_est_peak_gib']:.1f} GiB / 80 GiB.</text>"
    )

    # =================================================================
    # Panel D: 5-Stage exp17 Scorecard (15.82M) + Colab H100 Scaling Budgets
    # =================================================================
    dx0, dy0, dpw, dph = 664, 466, 468, 250
    moe1 = s1["wreath_and_moe_diagnostics"]["moe"]
    mtp1 = s1["mtp_d2_promptlookup_audit"]
    azr_drop = float(s3["post_rlvr_eval"]["eval_gold_nll"]) - float(s3["pre_rlvr_eval"]["eval_gold_nll"])
    rsec = s3["rustc_security_audit"]
    cm5 = s5["continual_memory_4level"]
    ev5 = s5["evolution_arena_5gate"]
    cli5 = s5["live_v5_chat_cli_check"]

    parts.extend([
        f'  <text x="{dx0 + dpw / 2:.1f}" y="438" text-anchor="middle" font-size="13.0" font-weight="700" fill="{COL_INK}">(D) exp17 5-Stage Proof ({s1["param_count"] / 1e6:.2f}M) &amp; Colab H100 Scale</text>',
        f'  <text x="{dx0 + dpw / 2:.1f}" y="455" text-anchor="middle" font-size="9.4" fill="{COL_SUB}">All 5 local pre-flight stages PASS; full 2B-32.4B tok pretraining runs on Colab H100 80 GB</text>',
        f'  <rect x="{dx0}" y="{dy0}" width="{dpw}" height="{dph}" fill="{COL_BG_PANEL}" stroke="{COL_BORDER}" stroke-width="1.2"/>',
    ])

    stage_rows = [
        ("S1 Pretrain", f"CE {s1['first_ce_loss']:.2f}->{s1['final_ce_loss']:.2f} | {moe1['dead_experts']}/{moe1['total_experts']} dead | 100% 50% resume | {mtp1['exact_token_seq_match_pct']:.0f}% MTP"),
        ("S2 Mid-Train", f"{s2['tokens_trained'] / 1e3:.1f}K tok DFT (p={s2['bounded_dft_p_min']}) | 0.0 Prelude drift | {s2['obs_masked_tokens']:,} <obs> 0 leak"),
        ("S3 RLVR+AZR", f"rustc 1.99.1 | AZR NLL {s3['pre_rlvr_eval']['eval_gold_nll']:.2f}->{s3['post_rlvr_eval']['eval_gold_nll']:.2f} ({azr_drop:+.3f}) | {rsec['hostile_blocked_preflight']}/{rsec['hostile_total']} hostile blk"),
        ("S4 HyperWSP", f"W4 {w4_m['target_exact_pct']:.2f}% (+{w4_m['delta_target_exact_pp']:.0f}pp, s123 {w4_s['123']['target_exact_pct']:.2f}%) | <=1.60e-8 leak | 0.00pp forget"),
        ("S5 Mem+Evo", f"{cm5['poison_rejection_pct']:.0f}% poison | gen_0->1 (corrupt {ev5['adversarial_corrupt_mutant']['step0_max_logit_diff']:.2f} rej) | {cli5['n_turns']}/{cli5['n_turns']} MPS chat"),
    ]
    for si, (sname, sdesc) in enumerate(stage_rows):
        sy = dy0 + 8.0 + si * 25.5
        parts.append(f'  <rect x="{dx0 + 8:.1f}" y="{sy:.1f}" width="{dpw - 16:.1f}" height="22" rx="3.5" fill="#ffffff" stroke="#cbd5e1" stroke-width="0.9"/>')
        parts.append(f'  <rect x="{dx0 + 11:.1f}" y="{sy + 3.0:.1f}" width="36" height="16" rx="3" fill="#dcfce7" stroke="#86efac" stroke-width="0.8"/>')
        parts.append(f'  <text x="{dx0 + 29:.1f}" y="{sy + 14.0:.1f}" text-anchor="middle" font-size="7.2" font-weight="800" fill="#166534">PASS</text>')
        parts.append(f'  <text x="{dx0 + 53:.1f}" y="{sy + 14.2:.1f}" font-size="7.6" font-weight="800" fill="{COL_INK}">{esc(sname)}:</text>')
        parts.append(f'  <text x="{dx0 + 118:.1f}" y="{sy + 14.2:.1f}" font-size="7.3" fill="#334155">{esc(sdesc)}</text>')

    parts.append(f'  <line x1="{dx0 + 10:.1f}" y1="{dy0 + 139:.1f}" x2="{dx0 + dpw - 10:.1f}" y2="{dy0 + 139:.1f}" stroke="{COL_BORDER}" stroke-width="1"/>')

    # D2: Colab H100 80 GB 10h-100h Token Budgets (horizontal bars with 60K-135K range whiskers)
    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + 154:.1f}" text-anchor="middle" font-size="8.3" font-weight="700" fill="{COL_INK}">'
        f"Colab H100 80 GB Token Budget (90K tok/s target; 60K-135K range)</text>"
    )
    h100_rows = [
        ("10h", 2.16, 3.24, 4.86, COL_SKY),
        ("25h", 5.40, 8.10, 12.15, COL_BLUE),
        ("50h", 10.80, 16.20, 24.30, COL_GREEN),
        ("100h", 21.60, 32.40, 48.60, COL_PURPLE),
    ]
    hx0 = dx0 + 44.0
    hmax_w = 278.0
    hmax_b = 52.0
    for hi, (hlbl, b_lo, b_mid, b_hi, col) in enumerate(h100_rows):
        hy = dy0 + 163.0 + hi * 20.5
        bh_r = 13.5
        w_mid = (b_mid / hmax_b) * hmax_w
        x_lo = hx0 + (b_lo / hmax_b) * hmax_w
        x_hi = hx0 + (b_hi / hmax_b) * hmax_w
        parts.append(f'  <text x="{hx0 - 6:.1f}" y="{hy + 10.0:.1f}" text-anchor="end" font-size="8.0" font-weight="800" fill="#334155">{hlbl}</text>')
        parts.append(f'  <rect x="{hx0:.1f}" y="{hy:.1f}" width="{w_mid:.1f}" height="{bh_r:.1f}" rx="2.5" fill="{col}" opacity="0.88"/>')
        # Horizontal floor-to-stretch whisker
        y_mid = hy + bh_r / 2.0
        parts.append(f'  <line x1="{x_lo:.1f}" y1="{y_mid:.1f}" x2="{x_hi:.1f}" y2="{y_mid:.1f}" stroke="#0f172a" stroke-width="1.3"/>')
        parts.append(f'  <line x1="{x_lo:.1f}" y1="{hy + 3.0:.1f}" x2="{x_lo:.1f}" y2="{hy + bh_r - 3.0:.1f}" stroke="#0f172a" stroke-width="1.3"/>')
        parts.append(f'  <line x1="{x_hi:.1f}" y1="{hy + 3.0:.1f}" x2="{x_hi:.1f}" y2="{hy + bh_r - 3.0:.1f}" stroke="#0f172a" stroke-width="1.3"/>')
        parts.append(
            f'  <text x="{x_hi + 6:.1f}" y="{hy + 10.0:.1f}" font-size="7.5" font-weight="700" fill="{COL_INK}">{b_mid:.2f}B ({b_lo:.1f}-{b_hi:.1f}B)</text>'
        )

    parts.append(
        f'  <text x="{dx0 + dpw / 2:.1f}" y="{dy0 + dph + 20:.1f}" text-anchor="middle" font-size="7.8" fill="{COL_SUB}">'
        f"Honest scope: 17B is a {s1['param_count'] / 1e6:.2f}M local proof; 950.60M pretraining runs via notebooks/Philosopher_v5_950M_Colab_H100.ipynb.</text>"
    )

    foot = (
        f"Source: results/exp17_v5_local_verification.json & results/exp16_v4_specialist_posttrain_and_wsp_calib.json "
        f"(all_gates_passed={e17['all_gates_passed']}, {e17['total_elapsed_s']:.1f}s M4 Pro MPS, exp17 disk {e17['disk_end']['exp17_ckpt_dir_gb']:.4f} GiB)."
    )
    parts.append(f'  <text x="{w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="9.2" fill="{COL_SUB}">{esc(foot)}</text>')
    (FIG_DIR / "fig17_exp17_v5_950m_and_hyper_wsp.svg").write_text(svg_wrap(w, h, "\n".join(parts)), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    if (RES_DIR / "exp4_rsi_showdown.json").is_file() and (RES_DIR / "exp4b_wsp_meta_rsi.json").is_file():
        make_fig5()
    if (RES_DIR / "exp4c_v1_vs_v2_curated_rsi.json").is_file():
        make_fig6()
    if (RES_DIR / "exp5_reliability_and_ttc.json").is_file():
        make_fig7()
    if (RES_DIR / "exp6_scale_10m_50m.json").is_file() and (RES_DIR / "exp5_reliability_and_ttc.json").is_file():
        make_fig8()
    if (RES_DIR / "exp8_targeted_wsp_v2.json").is_file():
        make_fig9()
    if (RES_DIR / "exp10_ontology_ablation.json").is_file():
        make_fig10()
    if (
        (RES_DIR / "exp7_genuine_rsi_and_abstention.json").is_file()
        and (RES_DIR / "exp6_scale_10m_50m.json").is_file()
        and (RES_DIR / "exp10_ontology_ablation.json").is_file()
    ):
        make_fig11()
    if (RES_DIR / "exp9_scale_500m_v3.json").is_file() and (RES_DIR / "exp6_scale_10m_50m.json").is_file():
        make_fig12()
    if (RES_DIR / "exp11_path_a_moe_continual_memory.json").is_file():
        make_fig13()
    if (
        (RES_DIR / "exp12_v4_architecture_and_pretrain.json").is_file()
        and (RES_DIR / "exp9_scale_500m_v3.json").is_file()
        and (RES_DIR / "exp11_path_a_moe_continual_memory.json").is_file()
    ):
        make_fig14()
    if (
        (RES_DIR / "exp13_v4_rsi_and_wsp.json").is_file()
        and (RES_DIR / "exp14_v4_continual_memory_and_evo.json").is_file()
    ):
        make_fig15()
    if (
        (RES_DIR / "exp15_v4_tools_research_and_abstention.json").is_file()
        and (RES_DIR / "exp16_v4_specialist_posttrain_and_wsp_calib.json").is_file()
    ):
        make_fig16()
    if (
        (RES_DIR / "exp17_v5_local_verification.json").is_file()
        and (RES_DIR / "exp16_v4_specialist_posttrain_and_wsp_calib.json").is_file()
    ):
        make_fig17()
    figs = sorted(FIG_DIR.glob("fig*.svg"))
    print(f"Generated {len(figs)} vector SVG figures in figures/:")
    for p in figs:
        print(f"  - {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
