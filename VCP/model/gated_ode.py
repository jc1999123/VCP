"""Conditioned gated ODE with explicit, differentiable fixed-step RK4.

q(0)=0; dq/ds = rate(q,c) * (tanh(candidate(q,c)) - q), s=t/time_scale.
The gate starts at a configurable prior and is trainable. No time basis is
used to generate trajectories. Fixed-step discretization error is audited.
"""
import math
import torch
from torch import nn


class GatedODE(nn.Module):
    def __init__(
        self, dz, time_scale=144.0, gate_init=0.5, max_step=0.25, max_steps=512, gate_floor=0.05
    ):
        super().__init__()
        if not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError("time_scale must be finite positive hours")
        if not 0 < gate_init < 1 or not 0 <= gate_floor < 1:
            raise ValueError("gate_init in (0,1), gate_floor in [0,1) required")
        if not math.isfinite(max_step) or not 0 < max_step <= 0.5:
            raise ValueError("RK4 max_step must be in (0,.5] normalized time")
        if not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.dz, self.max_steps = dz, max_steps
        self.register_buffer("time_scale", torch.tensor(float(time_scale)))
        self.register_buffer("max_step", torch.tensor(float(max_step)))
        self.register_buffer("gate_floor", torch.tensor(float(gate_floor)))
        self.context = nn.Sequential(nn.Linear(2 * dz, 2 * dz), nn.Tanh())
        self.candidate_context = nn.Linear(2 * dz, dz)
        self.candidate_state = nn.Linear(dz, dz, bias=False)
        self.gate_context = nn.Linear(2 * dz, dz)
        self.gate_state = nn.Linear(dz, dz, bias=False)
        nn.init.zeros_(self.gate_context.weight)
        nn.init.constant_(self.gate_context.bias, math.log(gate_init / (1 - gate_init)))
        nn.init.zeros_(self.gate_state.weight)
        # Moderate state feedback at initialization, without fixing trajectories.
        nn.init.orthogonal_(self.candidate_state.weight, gain=0.2)

    def prepare_context(self, background, intervention):
        c = self.context(torch.cat([intervention, background], -1))
        return self.candidate_context(c), self.gate_context(c)

    def rhs(self, q, prepared):
        candidate, gate = prepared
        rate = self.gate_floor + (1 - self.gate_floor) * torch.sigmoid(gate + self.gate_state(q))
        return rate * (torch.tanh(candidate + self.candidate_state(q)) - q)

    def integrate(self, q0, prepared, duration):
        if duration.ndim != 1 or len(duration) != len(q0):
            raise ValueError("duration must have one value per sample")
        if not torch.isfinite(duration).all() or (duration < 0).any():
            raise ValueError("duration must be finite nonnegative hours")
        if q0.ndim != 2 or q0.shape[1] != self.dz or not len(q0):
            raise ValueError("nonempty batch of latent states required")
        scaled = duration / self.time_scale
        # Each sample gets its own number of steps: batch composition cannot
        # change a trajectory's numerical discretization.
        counts = torch.ceil(scaled.detach() / self.max_step).clamp_min(1).long()
        n = int(counts.max().item())
        if n > self.max_steps:
            raise ValueError("ODE horizon exceeds configured solver budget")
        h = (scaled / counts).unsqueeze(-1)
        q = q0
        for j in range(n):
            step = h * (j < counts).unsqueeze(-1)
            k1 = self.rhs(q, prepared)
            k2 = self.rhs(q + step * k1 / 2, prepared)
            k3 = self.rhs(q + step * k2 / 2, prepared)
            k4 = self.rhs(q + step * k3, prepared)
            q = q + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return q

    def forward(self, background, intervention, time):
        return self.integrate(
            torch.zeros_like(background), self.prepare_context(background, intervention), time
        )
