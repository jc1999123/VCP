"""Building blocks for the forward encoder and checkpoint-compatible readouts."""
import json
import os

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def mlp(i, o, hidden=(), norm=True, act=True, dropout=0.0):
    layers, p = [], i
    for h in hidden:
        layers.append(nn.Linear(p, h))
        if norm:
            layers.append(nn.LayerNorm(h))
        if act:
            layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        p = h
    layers.append(nn.Linear(p, o))
    return nn.Sequential(*layers)


class TimeBasis(nn.Module):
    def __init__(self, n_sat=6, n_imp=6, t_lo=0.5, t_hi=48.0):
        super().__init__()
        taus = np.exp(np.linspace(np.log(t_lo), np.log(t_hi), n_sat)).astype(np.float32)
        self.register_buffer("tau_sat", torch.tensor(taus))
        tr = np.exp(np.linspace(np.log(t_lo), np.log(t_hi / 4), n_imp)).astype(np.float32)
        self.register_buffer("tau_r", torch.tensor(tr))
        self.register_buffer("tau_d", torch.tensor(tr * 4.0))
        self.K = n_sat + n_imp

    def forward(self, t):
        t = t.view(-1, 1).clamp(min=0.0)
        sat = 1.0 - torch.exp(-t / self.tau_sat[None, :])
        imp = torch.exp(-t / self.tau_d[None, :]) - torch.exp(-t / self.tau_r[None, :])
        return torch.cat([sat, imp], 1)


def startup_ramp(t, tau0=0.02):
    return 1.0 - torch.exp(-t.view(-1, 1).clamp(min=0.0) / tau0)


class CDPCausalModule(nn.Module):
    def __init__(self, dz, mode="film"):
        super().__init__()
        self.dz = dz
        self.mode = mode
        if mode == "concat":
            self.cat_f = mlp(2 * dz, dz, (2 * dz,))
            self.cat_i = mlp(2 * dz, dz, (2 * dz,))
        self.fwd_g = nn.Linear(dz, dz)
        self.fwd_b = nn.Linear(dz, dz)
        self.inv_g = nn.Linear(dz, dz)
        self.inv_b = nn.Linear(dz, dz)
        nn.init.zeros_(self.fwd_g.weight)
        nn.init.ones_(self.fwd_g.bias)
        nn.init.zeros_(self.fwd_b.weight)
        nn.init.zeros_(self.fwd_b.bias)
        nn.init.zeros_(self.inv_g.weight)
        nn.init.ones_(self.inv_g.bias)
        nn.init.zeros_(self.inv_b.weight)
        nn.init.zeros_(self.inv_b.bias)

    def intervene(self, z_c, z_p):
        if self.mode == "concat":
            return self.cat_f(torch.cat([z_c, z_p], -1))
        return self.fwd_g(z_c) * z_p + self.fwd_b(z_c)

    def deintervene(self, z_int, z_p):
        if self.mode == "concat":
            return self.cat_i(torch.cat([z_int, z_p], -1))
        return self.inv_g(z_int) * z_p + self.inv_b(z_int)

    def cycle_gap(self, z_c, z_p):
        return F.mse_loss(self.deintervene(self.intervene(z_c, z_p), z_p), z_c)


def load_scgpt(ckpt_dir, freeze=False):
    from .vendor.scgpt.model import TransformerModel

    with open(os.path.join(ckpt_dir, "args.json"), encoding="utf-8") as handle:
        args = json.load(handle)
    with open(os.path.join(ckpt_dir, "vocab.json"), encoding="utf-8") as handle:
        vocab = json.load(handle)
    cfg = dict(
        ntoken=len(vocab),
        d_model=args["embsize"],
        nhead=args["nheads"],
        d_hid=args["d_hid"],
        nlayers=args["nlayers"],
        nlayers_cls=int(args.get("n_layers_cls", 3))
        if isinstance(args.get("n_layers_cls", 3), int)
        else 3,
        n_cls=1,
        vocab=vocab,
        dropout=args.get("dropout", 0.2),
        pad_token=args.get("pad_token", "<pad>"),
        pad_value=args.get("pad_value", -2),
        do_mvc=False,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        input_emb_style=args.get("input_emb_style", "continuous"),
        n_input_bins=args.get("n_bins", 51),
        cell_emb_style=args.get("cell_emb_style", "cls"),
        mvc_decoder_style="inner product",
        ecs_threshold=0.3,
        explicit_zero_prob=False,
        use_fast_transformer=False,
    )
    model = TransformerModel(**cfg)
    sd = torch.load(os.path.join(ckpt_dir, "best_model.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=False)
    if freeze:
        for p in model.parameters():
            p.requires_grad_(False)
    return model, vocab


class PertEncoder(nn.Module):
    def __init__(self, d_cp, d_tgt, d_type, dz, use_tgt=True, dropout=0.0):
        super().__init__()
        self.use_tgt = use_tgt
        self.null_tgt = nn.Parameter(torch.zeros(d_tgt))
        din = d_cp + (d_tgt if use_tgt else 0) + 1 + d_type
        self.net = mlp(din, dz, (2 * dz,), dropout=dropout)

    def forward(self, u_cp, u_tgt, has_tgt, logdose, type_emb):
        parts = [u_cp]
        if self.use_tgt:
            t = torch.where(has_tgt.view(-1, 1) > 0, u_tgt, self.null_tgt[None, :].expand_as(u_tgt))
            parts.append(t)
        parts += [logdose.view(-1, 1), type_emb]
        return self.net(torch.cat(parts, 1))
