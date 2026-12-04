"""Optimizers and learning-rate schedules for philosopher_v2 (AdamW and Muon).

Implements Muon (MomentUm Orthogonalized by Newton-Schulz) for >=2D hidden linear
weight matrices paired with AdamW for embeddings, tied LM head, normalization layers,
1D biases, and small Wreath gear scalars — fully compatible with CPU and Apple MPS.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Computes the approximate orthogonal polar factor of a 2D matrix `G`.

    Uses the standard quintic Newton-Schulz coefficients (a=3.4445, b=-4.7750,
    c=2.0315) in float32 for MPS and CPU stability.
    """
    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon + AdamW optimizer with parameter-group routing.

    Groups with `use_muon=True` apply Nesterov momentum + 5-step Newton-Schulz
    orthogonalization + width-adjusted RMS scaling (`max(1, rows/cols)**0.5`)
    + decoupled weight decay.
    Groups with `use_muon=False` apply standard decoupled AdamW.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        lr: float = 3e-3,
        muon_lr: float = 1.5e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            wd = float(group["weight_decay"])

            if use_muon:
                lr = float(group["lr"])
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim != 2:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    upd_in = g.add(buf, alpha=mom) if nesterov else buf
                    ortho = zeropower_via_newtonschulz5(upd_in, steps=ns_steps)
                    # RMS aspect scaling matches Muon's width-invariant step size
                    scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * scale)
            else:
                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    step_t = state["step"]

                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_t
                    bc2 = 1.0 - beta2**step_t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)

        return loss


def partition_muon_params(
    model: nn.Module,
    min_matrix_dim: int = 8,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Splits unique trainable parameters into (muon_2d_hidden, adamw_other)."""
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    seen: set[int] = set()

    exclude_substrings = (
        "emb",
        "head",
        "norm",
        "engram",
        "probe",
        "c_probes",
        "slot_type",
        "pass_emb",
        "pos_emb",
        "depth_emb",
        "alpha_proj",
        "beta_proj",
        "c_beta",
        "w_clk",
        "w_hh_b",
        "c_hh_b",
        "to_beta",
        "to_hh_b",
        "to_clk",
        "conf_head",
    )

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        lname = name.lower()
        is_excluded = any(sub in lname for sub in exclude_substrings)
        if (
            not is_excluded
            and param.ndim == 2
            and min(param.shape[0], param.shape[1]) >= min_matrix_dim
        ):
            muon_params.append(param)
        else:
            adamw_params.append(param)

    return muon_params, adamw_params


def build_optimizer(
    model: nn.Module,
    name: str = "adamw",
    lr: float = 2.5e-3,
    muon_lr: float | None = None,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    muon_momentum: float = 0.95,
) -> torch.optim.Optimizer:
    """Constructs AdamW or hybrid Muon+AdamW with clean weight-decay separation."""
    opt_name = name.lower().strip()
    if opt_name == "adamw":
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        seen: set[int] = set()
        for pname, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim >= 2 and "emb" not in pname.lower() and "norm" not in pname.lower():
                decay.append(p)
            else:
                no_decay.append(p)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
        )

    if opt_name == "muon":
        m_params, a_params = partition_muon_params(model)
        eff_muon_lr = float(muon_lr) if muon_lr is not None else float(lr * 5.0)
        groups: list[dict[str, Any]] = []
        if m_params:
            groups.append(
                {
                    "params": m_params,
                    "use_muon": True,
                    "lr": eff_muon_lr,
                    "momentum": muon_momentum,
                    "nesterov": True,
                    "ns_steps": 5,
                    "weight_decay": weight_decay,
                }
            )
        if a_params:
            groups.append(
                {
                    "params": a_params,
                    "use_muon": False,
                    "lr": lr,
                    "betas": betas,
                    "weight_decay": weight_decay,
                }
            )
        return MuonAdamW(groups, lr=lr, muon_lr=eff_muon_lr, weight_decay=weight_decay)

    raise ValueError(f"Unknown optimizer {name!r}; expected 'adamw' or 'muon'.")


def build_cosine_schedule(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.06,
    min_lr_ratio: float = 0.08,
    hold_frac: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup -> optional flat hold -> cosine decay to `min_lr_ratio`."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    hold_end = max(warmup_steps, int(round(total_steps * hold_frac)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        if step < hold_end:
            return 1.0
        prog = (step - hold_end) / max(1, total_steps - hold_end)
        prog = min(1.0, max(0.0, prog))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def clip_grad_norm_unique(parameters: Iterable[nn.Parameter], max_norm: float = 1.0) -> float:
    """Clips gradient norm over unique trainable parameters (safe with tied weights)."""
    seen: set[int] = set()
    unique: list[nn.Parameter] = []
    for p in parameters:
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            unique.append(p)
    if not unique:
        return 0.0
    norm = torch.nn.utils.clip_grad_norm_(unique, max_norm)
    return float(norm.item() if isinstance(norm, torch.Tensor) else norm)
