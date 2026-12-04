"""Safe checkpoint save/load, JSON sidecars, weight-tying restore & privacy guard for philosopher_v2."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.models import PhilosopherV2Model

_CHECKPOINT_FORMAT_VERSION = "philosopher_v2_ckpt_1"
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_USER_PATH_RE = re.compile(
    "|".join(
        [
            "/" + "Us" + "ers/",
            "/" + "ho" + "me/",
            "C:" + "\\\\" + "+Us" + "ers" + "\\\\" + "+",
            "C:" + "/" + "Us" + "ers" + "/",
        ]
    ),
    flags=re.IGNORECASE,
)


def to_json_primitives(obj: Any) -> Any:
    """Normalizes dataclasses, tuples, tensors, and Paths into strictly JSON-safe primitives."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_json_primitives(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_json_primitives(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_primitives(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def assert_privacy_clean(obj: Any) -> None:
    """Rejects local user paths or personal emails in serialized metadata/results."""
    serialized = json.dumps(obj, sort_keys=True)
    if _USER_PATH_RE.search(serialized) is not None:
        raise ValueError("Privacy guard rejected local user path in serialized output.")
    for match in _EMAIL_RE.findall(serialized):
        if not match.endswith("@users.noreply.github.com"):
            raise ValueError("Privacy guard rejected personal email in serialized output.")


def save_json_clean(path: str | Path, payload: Any) -> Path:
    """Writes strictly JSON-safe, privacy-audited JSON atomically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = to_json_primitives(payload)
    assert_privacy_clean(clean)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, sort_keys=True)
    tmp_path.replace(out_path)
    return out_path


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: PhilosopherV2Config | dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Saves model weights, normalized config, and metadata + `.json` sidecar."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_clean = to_json_primitives(config)
    meta_clean = to_json_primitives(metadata if metadata is not None else {})
    assert_privacy_clean(cfg_clean)
    assert_privacy_clean(meta_clean)

    state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = {
        "format_version": _CHECKPOINT_FORMAT_VERSION,
        "state_dict": state_dict,
        "config": cfg_clean,
        "metadata": meta_clean,
    }
    torch.save(payload, out_path)

    param_count = (
        model.count_parameters()
        if hasattr(model, "count_parameters")
        else len({id(p): p.numel() for p in model.parameters()})
    )
    if not hasattr(model, "count_parameters"):
        seen: set[int] = set()
        param_count = 0
        for p in model.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                param_count += p.numel()

    sidecar = {
        "format_version": _CHECKPOINT_FORMAT_VERSION,
        "config": cfg_clean,
        "metadata": meta_clean,
        "param_count": int(param_count),
        "state_dict_keys": sorted(state_dict.keys()),
    }
    save_json_clean(out_path.with_suffix(".json"), sidecar)
    return out_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Loads `(state_dict, config_dict, metadata)` safely using `weights_only=True`."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if payload.get("format_version") != _CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format: {payload.get('format_version')!r}"
        )
    return payload["state_dict"], payload["config"], payload["metadata"]


def load_model_from_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[PhilosopherV2Model, PhilosopherV2Config, dict[str, Any]]:
    """Instantiates `PhilosopherV2Model`, loads state safely, and restores weight tying."""
    state_dict, cfg_dict, metadata = load_checkpoint(path, map_location=map_location)
    cfg = PhilosopherV2Config.from_dict(cfg_dict)
    model = PhilosopherV2Model(cfg)
    model.load_state_dict(state_dict, strict=True)
    if cfg.tie_embeddings:
        model.base_head.weight = model.base_emb.weight
    model.to(map_location)
    model.eval()
    return model, cfg, metadata
