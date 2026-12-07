"""Final PC3 response and reference-recovery model."""
import copy

import numpy as np
import torch
from torch import nn

from .cf_enhancement import checked_config, compatible_indices
from .gated_ode import GatedODE
from .layers import CDPCausalModule, PertEncoder, TimeBasis, load_scgpt, mlp, startup_ramp

VERSION = "v27_frozen_forward_bidirectional_ode"


def masked_mse(pred, target, mask):
    return ((pred.float() - target.float()).square() * mask).sum() / mask.sum().clamp_min(1)


class ForwardModel(nn.Module):
    """Frozen scGPT/UniPert response model and the expression-space forward map."""
    def __init__(
        self, scgpt_dir, bank, x_dim, dz=64, d_pert=256, d_type=8,
        n_sat=6, n_imp=6, use_tgt=True, use_anchor=True, dropout=0.0,
        cdp_mode="film", freeze_scgpt=True, n_pid=0, d_pid=64, n_subsets=2,
        ode_time_scale=48.0, ode_gate_init=0.2, ode_max_step=0.5, ode_max_steps=512,
        cell_dim=512, bank_dim=256,
    ):
        super().__init__()
        self.x_dim = x_dim
        self.dz = dz
        self.use_anchor = use_anchor
        self.bank = bank
        self._cache = None
        self.n_subsets = n_subsets
        self.res_gate = nn.Parameter(torch.zeros(n_subsets))
        self.scgpt, self.vocab = (None, None)
        if scgpt_dir is not None:
            self.scgpt, self.vocab = load_scgpt(scgpt_dir, freeze=freeze_scgpt)
            cell_dim = self.scgpt.d_model
        if bank is not None:
            bank_dim = bank.emb_dim
        self.cell_proj = mlp(cell_dim, dz, (2 * dz,), dropout=dropout)
        self.type_emb = nn.Embedding(2, d_type)
        self.pert_enc = PertEncoder(
            bank_dim, bank_dim, d_type, dz, use_tgt=use_tgt, dropout=dropout
        )
        # 扰动身份嵌入（已见扰动记忆；OOD 时 pid=-1 → 零向量，走化学/基因路径）
        self.pid_emb = nn.Embedding(n_pid + 1, d_pid)
        self.pid_proj = nn.Linear(d_pid, dz)
        nn.init.zeros_(self.pid_proj.weight)
        nn.init.zeros_(self.pid_proj.bias)
        nn.init.normal_(self.pid_emb.weight, std=0.02)
        with torch.no_grad():
            self.pid_emb.weight[0].zero_()
        self.cdp = CDPCausalModule(dz, cdp_mode)
        self.basis = TimeBasis(n_sat, n_imp)
        K = self.basis.K
        self.K = K
        self.coef = mlp(2 * dz, dz * K, (2 * dz,))
        self.dec_lin = nn.Linear(dz, x_dim, bias=False)
        nn.init.zeros_(self.dec_lin.weight)
        self.d1_proj = mlp(x_dim, dz, (2 * dz,))
        last = self.d1_proj[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.dec_x = mlp(dz, x_dim, (2 * dz, 2 * dz))
        self.resp_enc = mlp(x_dim, d_pert, (2 * dz,))
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1 / 0.07))))
        self.disc_drug_on_zc = mlp(dz, d_pert, (dz,))
        self.disc_cell_on_zp = mlp(dz, x_dim, (dz,))
        self.cf_adapter = mlp(2 * self.x_dim, self.dz, (2 * self.dz,))
        self.cf_context = nn.Embedding(self.n_subsets, 8)
        self.cf_posterior = mlp(2 * self.dz + self.K + 9, 2 * self.dz, (2 * self.dz,))
        nn.init.zeros_(self.cf_posterior[-1].weight)
        nn.init.zeros_(self.cf_posterior[-1].bias)
        self.cf_decode = mlp(self.dz, self.x_dim, (2 * self.dz,))
        nn.init.normal_(self.cf_decode[-1].weight, std=1e-3)
        nn.init.zeros_(self.cf_decode[-1].bias)
        self.cf_log_sigma = nn.Parameter(torch.zeros(self.n_subsets))
        self.ode = GatedODE(self.dz, ode_time_scale, ode_gate_init, ode_max_step, ode_max_steps)
        for parameter in self.coef.parameters():
            parameter.requires_grad_(False)

    def _bank_reps(self):
        if self._cache is None:
            self._cache = self.bank.node_reps()
        return self._cache

    def invalidate_bank_cache(self):
        self._cache = None

    def encode_perturbation(self, b):
        """Same UniPert interface, also usable without a control expression."""
        if "zp" in b:
            z = b["zp"]
            if z.ndim != 2 or z.shape[1] != self.dz:
                raise ValueError(f"zp must have shape (batch, {self.dz})")
            return z
        if self.bank is None:
            raise ValueError("Raw perturbation encoding requires UniPert assets. Supply pre-encoded zp or attach all external assets via load_v27().")
        reps = self._bank_reps()
        u_pert, u_tgt = self.bank.encode_drug(b["u_cp"], b["tgt_idx"], b["tgt_mask"], reps)
        ug = self.bank.encode_gene(b["gene_idx"], b["gene_mask"], reps)
        is_gene = (b["ptype"] == 1).view(-1)
        u_pert = torch.where(is_gene[:, None], ug, u_pert)
        has_tgt = (b["tgt_mask"].sum(1) > 0) & (~is_gene)
        te = self.type_emb(b["ptype"])
        z_p = self.pert_enc(u_pert, u_tgt, has_tgt.float(), b["ld"], te)
        pid = b.get("pid")
        if pid is not None:
            z_p = z_p + self.pid_proj(self.pid_emb(pid + 1))
        return z_p

    def encode_cell(self, src, vals, pad_mask):
        out = self.scgpt._encode(src, vals, src_key_padding_mask=pad_mask)
        return out[:, 0, :]  # CLS

    def encode_cell_from(self, b, sfx=""):
        if self.scgpt is None:
            raise ValueError("The standardized delta head requires scGPT assets. Attach all external assets via load_v27().")
        vals = b["vals" + sfx]
        p = float(b.get("x0_dropout", 0.0)) if self.training and not sfx else 0.0
        if p > 0:
            vals = vals.clone()
            eligible = ~b["pad" + sfx]
            eligible = eligible.clone()
            eligible[:, 0] = False  # preserve CLS and padding tokens
            dropped = (torch.rand_like(vals) < p) & eligible
            vals[dropped] = 0.0
        return self.encode_cell(b["src" + sfx], vals, b["pad" + sfx])

    def encode(self, b, sfx=""):
        z_c = self.cell_proj(self.encode_cell_from(b, sfx))
        if b.get("d1") is not None:
            d = b["d1"]
            if b.get("d1_mask") is not None:
                d = d * b["d1_mask"]
            z_c = z_c + self.d1_proj(d)
        return z_c, self.encode_perturbation(b)

    @staticmethod
    def _check_time(t):
        if not torch.isfinite(t).all() or (t < 0).any():
            raise ValueError("SCM time must be finite nonnegative hours")

    def infer_state(self, expression, mask, zp, t, ds_id, is_control):
        self._check_time(t)
        control = is_control.to(expression.dtype).view(-1, 1)
        h = self.cf_adapter(torch.cat([expression * mask, mask], -1))
        cond = torch.cat(
            [h, zp * (1 - control), self.basis(t) * (1 - control), self.cf_context(ds_id), control],
            -1,
        )
        correction, raw_lv = self.cf_posterior(cond).chunk(2, -1)
        return h + correction, (-4 + raw_lv).clamp(-8, 2)

    def temporal_state(self, u, zp, t):
        self._check_time(t)
        # Exactly one CDP instance, used by ordinary and counterfactual paths.
        return self.ode(u, self.cdp.intervene(u, zp), t)

    def generate(self, u, zp, t, ds_id, is_control):
        q = self.temporal_state(u, zp, t)
        effect = self.cf_decode(q) - self.cf_decode(torch.zeros_like(q))
        effect = effect * torch.sigmoid(self.res_gate[ds_id])[:, None]
        return self.dec_x(u) + effect * (~is_control.bool())[:, None]

    def delta(self, b, t=None, anchor="auto"):
        z_c, z_p = self.encode(b)
        if t is None:
            t = b["t"]
        if isinstance(anchor, str) and anchor == "auto":
            anchor = b.get("anchor")
        q = self.temporal_state(z_c, z_p, t)
        gate = torch.sigmoid(self.res_gate[b["ds_id"]])[:, None] if "ds_id" in b else 1.0
        result = self.dec_lin(q) * gate
        if self.use_anchor and anchor is not None:
            result = result + anchor * startup_ramp(t)
        return result


class VCP(nn.Module):
    """V27 with a frozen forward model and shared causal module."""
    def __init__(self, forward_model, reverse_init_std=0.01):
        super().__init__()
        if reverse_init_std <= 0:
            raise ValueError("R readout must start active")
        self.fwd = forward_model
        self.fwd.requires_grad_(False)
        self.fwd.eval()
        self.dz = self.fwd.dz
        self.x_dim = self.fwd.x_dim
        self.reverse_init_std = float(reverse_init_std)
        for name in ("cf_adapter", "cf_context", "cf_posterior", "dec_x"):
            module = copy.deepcopy(getattr(self.fwd, name)).requires_grad_(True)
            setattr(self, "reverse_" + name, module)
        ode = self.fwd.ode
        self.reverse_ode = GatedODE(
            self.dz, float(ode.time_scale), 0.2, float(ode.max_step), ode.max_steps
        )
        self.reverse_readout = nn.Linear(self.dz, self.dz, bias=False)
        nn.init.normal_(self.reverse_readout.weight, std=reverse_init_std)

    @property
    def reverse_cdp(self):
        return self.fwd.cdp

    def train(self, mode=True):
        super().train(mode)
        self.fwd.eval()
        return self

    def encode_perturbation(self, b):
        return self.fwd.encode_perturbation(b)

    def control_state(self, x, mask, zp, t, ds):
        ctrl = torch.ones(len(t), device=t.device, dtype=torch.bool)
        return self.fwd.infer_state(x, mask, zp, torch.zeros_like(t), ds, ctrl)[0]

    def forward_expression(self, x, mask, zp, t, ds):
        u = self.control_state(x, mask, zp, t, ds)
        treated = torch.zeros(len(t), device=t.device, dtype=torch.bool)
        return self.fwd.generate(u, zp, t, ds, treated)

    def delta(self, b, t=None, anchor="auto"):
        return self.fwd.delta(b, t=t, anchor=anchor)

    def reverse_state(self, y, mask, zp, t, ds, is_control=None):
        self.fwd._check_time(t)
        if is_control is None:
            is_control = torch.zeros(len(t), device=t.device, dtype=torch.bool)
        c = is_control.to(y.dtype).view(-1, 1)
        h = self.reverse_cf_adapter(torch.cat([y * mask, mask], -1))
        condition = torch.cat(
            [h, zp * (1 - c), self.fwd.basis(t) * (1 - c), self.reverse_cf_context(ds), c], -1
        )
        correction, _ = self.reverse_cf_posterior(condition).chunk(2, -1)
        mu = h + correction
        interaction = self.reverse_cdp.intervene(mu, zp)
        q = self.reverse_ode(mu, interaction, t * (~is_control).to(t.dtype))
        return mu + self.reverse_readout(q)

    def reverse_expression(self, y, mask, zp, t, ds, is_control=None):
        return self.reverse_dec_x(self.reverse_state(y, mask, zp, t, ds, is_control))

    def counterfactual_expression(self, y, mask, factual_zp, factual_t, target_zp, target_t, ds):
        """A deterministic background-conditioned mean, not identified unit noise."""
        x = self.reverse_expression(y, mask, factual_zp, factual_t, ds)
        # Reuse one frozen-F background encoding across alternative worlds.
        u = self.control_state(x, mask, factual_zp, factual_t, ds)
        treated = torch.zeros(len(ds), device=ds.device, dtype=torch.bool)
        alternative = self.fwd.generate(u, target_zp, target_t, ds, treated)
        reference = self.fwd.generate(u, factual_zp, target_t, ds, treated)
        return dict(
            control=x,
            background=u,
            alternative=alternative,
            reference=reference,
            difference=alternative - reference,
        )

    def forward(self, b):
        """R-only objective. F parameters are frozen; F(input) is differentiable."""
        cfg = checked_config(b["cf_enhancement"])
        zp = self.encode_perturbation(b)
        t, ds, mask = b["t"], b["ds_id"], b["mask"]
        zero = self.reverse_readout.weight.sum() * 0
        treated_only = bool(b.get("cf_treated_only", False))
        if "observation" in b:
            is_control = b["observation"] == "B"
        else:
            is_control = b.get("dY") is None and not treated_only
        eligible = (
            torch.zeros(len(t), device=t.device, dtype=torch.bool)
            if is_control
            else b["cf_train"].bool() & (mask.sum(-1) > 0)
        )
        pair = cycle = synthetic = augmentation = temporal = control = zero
        n_pair = n_synthetic = n_aug = n_time = 0
        if is_control:
            ctrl = torch.ones(len(t), device=t.device, dtype=torch.bool)
            x = b["Xrn"]
            recovered = self.reverse_expression(x, mask, zp, t * 0, ds, ctrl)
            control = masked_mse(recovered, x, mask)
        else:
            y = b["Y_cf"]
            rx = self.reverse_expression(y, mask, zp, t, ds)
            # No no_grad here: the fixed forward Jacobian trains R.
            returned = self.forward_expression(rx, mask, zp, t, ds)
            cycle = masked_mse(returned, y, mask)
            if not treated_only and eligible.any():
                pair = masked_mse(rx[eligible], b["Xrn"][eligible], mask[eligible])
                n_pair = int(eligible.sum())
            # Real paired X is used only in A. T retains its own detached
            # recovery as a pseudo-background, never a hidden paired target.
            source = rx.detach() if treated_only else b["Xrn"]
            if eligible.any():
                at = torch.where(eligible)[0]
                with torch.no_grad():
                    generated = self.forward_expression(source[at], mask[at], zp[at], t[at], ds[at])
                restored = self.reverse_expression(generated, mask[at], zp[at], t[at], ds[at])
                synthetic = masked_mse(restored, source[at], mask[at])
                n_synthetic = len(at)
            donor, valid = compatible_indices(b, cfg)
            if valid.any():
                at = torch.where(valid)[0]
                to = donor[valid]
                generated = self.forward_expression(rx[at], mask[at], zp[to], t[to], ds[at])
                restored = self.reverse_expression(generated, mask[at], zp[to], t[to], ds[at])
                returned = self.forward_expression(restored, mask[at], zp[at], t[at], ds[at])
                augmentation = masked_mse(returned, y[at], mask[at]) + 0.1 * masked_mse(
                    restored, rx[at].detach(), mask[at]
                )
                n_aug = len(at)
            valid = eligible & (b["cf_time_hi"] > b["cf_time_lo"])
            if valid.any():
                at = torch.where(valid)[0]
                lo = b["cf_time_lo"][at]
                span = b["cf_time_hi"][at] - lo
                t1 = lo + torch.rand_like(lo) * span
                t2 = lo + torch.rand_like(lo) * span
                with torch.no_grad():
                    y1 = self.forward_expression(source[at], mask[at], zp[at], t1, ds[at])
                    y2 = self.forward_expression(source[at], mask[at], zp[at], t2, ds[at])
                r1 = self.reverse_expression(y1, mask[at], zp[at], t1, ds[at])
                q2 = self.forward_expression(r1, mask[at], zp[at], t2, ds[at])
                temporal = masked_mse(r1, source[at], mask[at]) + 0.1 * masked_mse(q2, y2, mask[at])
                n_time = len(at)
        loss = pair + 0.3 * cycle + 0.3 * synthetic + 0.1 * augmentation + 0.1 * temporal + control
        return dict(
            total=loss,
            r_pair=pair.detach(),
            r_cycle=cycle.detach(),
            r_synthetic=synthetic.detach(),
            r_augmentation=augmentation.detach(),
            r_temporal=temporal.detach(),
            r_control=control.detach(),
            r_pair_n=zero.detach() + n_pair,
            r_synthetic_n=zero.detach() + n_synthetic,
            r_augmentation_n=zero.detach() + n_aug,
            r_time_n=zero.detach() + n_time,
        )
