"""Unified configuration dataclass and architecture presets for philosopher_v2."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Literal

ArchType = Literal["ar", "block_diffusion", "semi_ar_diffusion"]
PrecisionMode = Literal["fp32", "bf16", "fp8_sim"]

_ARCH_ALIASES: dict[str, str] = {
    "ar": "ar",
    "autoregressive": "ar",
    "block_diffusion": "block_diffusion",
    "diffusion": "block_diffusion",
    "semi_ar_diffusion": "semi_ar_diffusion",
    "semi_ar": "semi_ar_diffusion",
}


@dataclass
class PhilosopherV2Config:
    """Unified configuration across AR, Block-Diffusion, and Semi-AR models."""

    # ---- Architecture regime ----
    arch_type: str = "ar"
    precision: PrecisionMode = "fp32"

    # ---- Vocabulary & sequence geometry ----
    vocab_size: int = 1024
    mod_vocab_size: int = 0  # 0 for single-stream tokenizers; 14 for philosopher_v1
    pad_token_id: int = 0
    mask_token_id: int = 1
    bos_token_id: int = 2
    eos_token_id: int = 3
    think_start_id: int = 4
    think_end_id: int = 5
    ans_start_id: int = 6
    ans_end_id: int = 7
    max_seq_len: int = 1024
    think_len: int = 28
    ans_len: int = 12
    diffusion_passes: int = 4
    diffusion_chunk_c: int = 4

    # ---- Width, depth & weight-sharing ----
    d_model: int = 192
    n_heads: int = 8
    n_layers: int = 4
    n_unique_blocks: int = 4  # < n_layers enables recursive weight-shared looping!
    loop_repeats: int = 1  # Effective backbone layers = n_unique_blocks * loop_repeats
    mlp_mult: float = 2.5
    emb_init_std: float | None = 0.072

    # ---- exp1 Parameter-Efficiency Ablation Toggles ----
    enc_mixing_mode: Literal["deltanet_hybrid", "attn_hybrid", "pointwise_v1"] = "deltanet_hybrid"
    connect_h_deep: bool = True  # Set False ONLY to reproduce v1.0's disconnected h_deep bug
    tie_embeddings: bool = True
    lean_projections: bool = True
    use_engram: bool = False
    engram_buckets: int = 512
    ffn_type: Literal["swiglu", "latent_moe"] = "swiglu"
    moe_n_experts: int = 4
    moe_top_k: int = 2
    moe_d_lat: int = 64
    use_specialist_bank: bool = False
    n_specialists: int = 4
    specialist_d_hid: int = 96
    specialist_detach_router: bool = False
    residual_type: Literal["prenorm", "attnres_mhc"] = "prenorm"
    n_mem_slots: int = 16  # Encoder->Decoder memory slots for diffusion/semi-AR

    # ---- Attention & positional encoding ----
    attn_layers: tuple[int, ...] = (3,)  # 3:1 hybrid default
    pos_encoding: Literal["rope", "nope", "alibi", "rope_sliding"] = "rope_sliding"
    rope_base: float = 10000.0
    attn_window: int | None = 24  # Covers full induce: prompts (~18-27 tok) without 32/64-op shortcut

    # ---- Wreath v1.2 Dual-Gear Settings ----
    use_wreath: bool = True
    wreath_clk_mode: Literal["householder_torus", "crt_dials", "none"] = "householder_torus"
    wreath_swap_mode: Literal["unsigned_householder", "signed_householder", "none"] = "unsigned_householder"
    wreath_clk_layers: tuple[int, ...] = (1,)
    wreath_swap_layers: tuple[int, ...] = (2,)
    wreath_refine_passes: int = 1  # Set to 2 for 2-pass shared multi-hop conditional refinement
    clk_wreath_heads: int = 8  # Dedicated 8-head clock gear in lin1 (or 2 for mixed stdlib+state)
    swap_wreath_heads: int = 8  # Dedicated 8-head swap-box in lin2
    clock_moduli: tuple[int, ...] = (4, 3)
    clk_gear_dim: int = 8
    clk_gear_reflections: int = 6
    clk_gear_v_dim: int = 24
    clk_c_out_silu: bool = True
    clk_hh_b_init_bias: float = 0.0
    clk_beta_init_bias: float = -0.5
    clk_th_init_std: float = 0.02
    max_clk_angle: float = 1.15 * math.pi
    d_swap: int = 4  # 3 registers (a,b,c) + 1 scratch (or 3 for tight S_3)
    n_swap_reflections: int = 2
    hb_init_bias: float = -0.5
    hb_deadzone: float = 0.10
    wreath_alpha_one: bool = True
    std_alpha_max: float | None = 0.45
    alpha_init_bias: float = -0.2
    alpha_deadzone: float = 0.0
    alpha_deadzone_mode: Literal["none", "upper", "symmetric"] = "none"
    beta_init_bias: float = -2.0
    beta_deadzone: float = 0.05
    clk_beta_deadzone: float = 0.05
    addr_deadzone: float = 0.20
    addr_hard_snap: bool = False
    use_addr_valley: bool = True
    use_ortho_valley: bool = True
    use_conv_in_wreath: bool = False
    use_conv_in_gates: bool = False
    wreath_gate_scale: float = 0.14
    reg_mask_pad: bool = True

    # Wreath v1.2 regularizer weights (can be overridden per step via train_overrides)
    swap_reg_weight: float = 1.0
    swap_nonneg_weight: float = 3.0
    swap_snap_pull_weight: float = 0.0  # Ramped post-convergence (0.0 -> 1.0)
    swap_beta_sparsity_weight: float = 0.10
    clk_ortho_weight: float = 1.0
    clk_o12_weight: float = 0.0  # Ramped post-convergence (0.0 -> 0.45)
    clk_anti_trap_weight: float = 0.0  # Ramped post-convergence (0.0 -> 0.35)
    clk_beta_beyond_first_weight: float = 0.8
    clk_beta_max1_weight: float = 0.5
    clk_beta_sparsity_weight: float = 0.10

    # Snapping & scan execution
    snap_mode: Literal["op_boundary", "fixed_chunk", "token", "none"] = "op_boundary"
    snap_chunk_size: int | None = 8
    snap_boundary_token_ids: tuple[int, ...] = ()
    use_chunk_parallel_scan: bool = True
    scan_chunk_size: int = 16

    # ---- Auxiliary Heads & Phase 2 RSI/WSP Hooks ----
    enable_probes: bool = False
    probe_n_vals: int = 12  # Supports digits 0..11 for a, b, c, clk
    enable_confidence_head: bool = True
    conf_detach_backbone: bool = True
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.arch_type not in _ARCH_ALIASES:
            raise ValueError(
                f"Unknown arch_type: {self.arch_type!r}; expected one of {sorted(_ARCH_ALIASES)}"
            )
        self.arch_type = _ARCH_ALIASES[self.arch_type]
        if self.precision not in ("fp32", "bf16", "fp8_sim"):
            raise ValueError(f"Invalid precision: {self.precision!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.pos_encoding in ("rope", "rope_sliding") and self.d_head % 2 != 0:
            raise ValueError(
                f"d_head ({self.d_head} = d_model // n_heads) must be even for {self.pos_encoding!r}"
            )
        if self.max_seq_len < 64:
            raise ValueError(f"max_seq_len must be >= 64, got {self.max_seq_len}")
        if self.n_unique_blocks < 1 or self.loop_repeats < 1:
            raise ValueError("n_unique_blocks and loop_repeats must be >= 1")
        if self.n_layers != self.n_unique_blocks * self.loop_repeats:
            # Keep n_layers synchronized with unique * repeats when looping is requested
            if self.loop_repeats > 1:
                self.n_layers = self.n_unique_blocks * self.loop_repeats
            else:
                self.n_unique_blocks = self.n_layers
        if self.d_swap < 2 or self.d_swap > self.d_head:
            raise ValueError(
                f"d_swap ({self.d_swap}) must satisfy 2 <= d_swap <= d_head ({self.d_head})"
            )
        if self.clk_gear_dim < 2 or self.clk_gear_dim % 2 != 0:
            raise ValueError(f"clk_gear_dim must be even and >= 2, got {self.clk_gear_dim}")
        self.clock_moduli = tuple(int(m) for m in self.clock_moduli)
        self.attn_layers = tuple(int(i) for i in self.attn_layers)
        self.wreath_clk_layers = tuple(int(i) for i in self.wreath_clk_layers)
        self.wreath_swap_layers = tuple(int(i) for i in self.wreath_swap_layers)
        self.snap_boundary_token_ids = tuple(int(t) for t in self.snap_boundary_token_ids)
        if self.wreath_refine_passes < 1:
            raise ValueError(f"wreath_refine_passes must be >= 1, got {self.wreath_refine_passes}")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def block_len(self) -> int:
        return self.think_len + self.ans_len

    @property
    def is_dual_stream(self) -> bool:
        return self.mod_vocab_size > 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhilosopherV2Config":
        cleaned = dict(data)
        for tkey in (
            "clock_moduli",
            "attn_layers",
            "wreath_clk_layers",
            "wreath_swap_layers",
            "snap_boundary_token_ids",
        ):
            if tkey in cleaned and cleaned[tkey] is not None:
                cleaned[tkey] = tuple(int(x) for x in cleaned[tkey])
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in cleaned.items() if k in valid}
        return cls(**filtered)

    # ---- Curated Scale & Architecture Presets ----

    @classmethod
    def preset_ar_0_5m(cls, **overrides: Any) -> "PhilosopherV2Config":
        """~0.5M parameter compact 3:1 Hybrid AR Wreath v1.2 preset."""
        defaults: dict[str, Any] = dict(
            arch_type="ar",
            d_model=96,
            n_heads=4,
            n_layers=4,
            n_unique_blocks=4,
            loop_repeats=1,
            mlp_mult=2.25,
            d_swap=4,
            clk_wreath_heads=4,
            swap_wreath_heads=4,
            attn_layers=(3,),
            wreath_clk_layers=(1,),
            wreath_swap_layers=(2,),
            attn_window=24,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def preset_ar_1_5m(cls, **overrides: Any) -> "PhilosopherV2Config":
        """~1.5M parameter 3:1 Hybrid AR Wreath v1.2 preset (matched to v1.0 1.52M)."""
        defaults: dict[str, Any] = dict(
            arch_type="ar",
            d_model=160,
            n_heads=8,
            n_layers=4,
            n_unique_blocks=4,
            loop_repeats=1,
            mlp_mult=2.85,
            d_swap=4,
            clk_wreath_heads=8,
            swap_wreath_heads=8,
            attn_layers=(3,),
            wreath_clk_layers=(1,),
            wreath_swap_layers=(2,),
            attn_window=24,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def preset_ar_3_0m(cls, **overrides: Any) -> "PhilosopherV2Config":
        """~3.0M parameter 3:1 Hybrid AR Wreath v1.2 preset."""
        defaults: dict[str, Any] = dict(
            arch_type="ar",
            d_model=240,
            n_heads=8,
            n_layers=4,
            n_unique_blocks=4,
            loop_repeats=1,
            mlp_mult=2.5,
            d_swap=4,
            clk_wreath_heads=8,
            swap_wreath_heads=8,
            attn_layers=(3,),
            wreath_clk_layers=(1,),
            wreath_swap_layers=(2,),
            attn_window=24,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def preset_block_diffusion_1_5m(cls, **overrides: Any) -> "PhilosopherV2Config":
        """~1.5M parameter Fixed-Encoder + 4-Pass Parallel Block Diffusion preset."""
        defaults: dict[str, Any] = dict(
            arch_type="block_diffusion",
            d_model=128,
            n_heads=8,
            n_layers=4,
            n_unique_blocks=4,
            loop_repeats=1,
            mlp_mult=3.0,
            d_swap=4,
            clk_wreath_heads=8,
            swap_wreath_heads=8,
            attn_layers=(3,),
            wreath_clk_layers=(1,),
            wreath_swap_layers=(2,),
            attn_window=24,
            diffusion_passes=4,
            think_len=28,
            ans_len=12,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def preset_semi_ar_1_5m(cls, **overrides: Any) -> "PhilosopherV2Config":
        """~1.5M parameter Block-Causal Semi-AR Diffusion preset (<think> -> <ans>)."""
        defaults: dict[str, Any] = dict(
            arch_type="semi_ar_diffusion",
            d_model=128,
            n_heads=8,
            n_layers=4,
            n_unique_blocks=4,
            loop_repeats=1,
            mlp_mult=3.0,
            d_swap=4,
            clk_wreath_heads=8,
            swap_wreath_heads=8,
            attn_layers=(3,),
            wreath_clk_layers=(1,),
            wreath_swap_layers=(2,),
            attn_window=24,
            diffusion_passes=4,
            think_len=28,
            ans_len=12,
        )
        defaults.update(overrides)
        return cls(**defaults)
