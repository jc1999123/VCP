"""Training condition metadata and same-stratum counterfactual sampling."""
import math
import torch


def checked_config(config):
    cfg = dict(
        anchor_weight=0.1,
        time_weight=0.1,
        query_weight=0.1,
        rare_power=0.0,
        rbf_weight=1.0,
        linear_weight=1.0,
        bandwidth=1.0,
    )
    unknown = set(config or {}) - set(cfg)
    if unknown:
        raise ValueError("unknown enhancement settings: " + ", ".join(sorted(unknown)))
    cfg.update(config or {})
    for key, value in cfg.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid enhancement setting: {key}={value}")
    if cfg["bandwidth"] <= 0 or cfg["linear_weight"] <= 0:
        raise ValueError("bandwidth and linear_weight must be positive")
    return cfg


def compatible_indices(b, config):
    """Donors must be training observations in the same declared stratum."""
    n, dev = len(b["t"]), b["t"].device
    required = ("cf_stratum", "cf_condition", "cf_train", "cf_count")
    if any(k not in b for k in required):
        raise ValueError("enhanced batches require training-only condition metadata")
    eligible = b["cf_train"].bool()
    same = b["ds_id"][:, None] == b["ds_id"][None, :]
    same &= b["cf_stratum"][:, None] == b["cf_stratum"][None, :]
    changed = (b["cf_condition"][:, None] != b["cf_condition"][None, :]) | (
        b["t"][:, None] != b["t"][None, :]
    )
    legal = same & changed & eligible[:, None] & eligible[None, :]
    valid = legal.any(1)
    ids = torch.arange(n, device=dev)
    if valid.any():
        weights = b["cf_count"].float().clamp_min(1).pow(-config["rare_power"])
        probs = legal[valid].float() * weights[None, :]
        ids[valid] = torch.multinomial(probs, 1).squeeze(1)
    return ids, valid
