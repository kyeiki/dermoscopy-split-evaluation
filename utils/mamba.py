# utils/mamba.py
"""Pure-PyTorch implementation of the Mamba (S6) selective-scan block.

NOTE (native Windows): the compiled packages `mamba-ssm`, `causal-conv1d` and
`flash-attn` have no official Windows wheels and require a full MSVC + CUDA
toolchain to build, which is error-prone on native Windows. This module
therefore re-implements the Mamba block following the reference selective scan
("Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
Gu & Dao 2023). The scan runs in fp32 (autocast disabled inside) for numerical
stability. Math is identical to the CUDA version; only speed differs.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan_ref(u, delta, A, B, C, D=None, z=None,
                       delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    """Reference selective scan (pure PyTorch, fp32).

    Shapes:
        u:     (b, d, l)
        delta: (b, d, l)
        A:     (d, n)
        B:     (b, l, n)
        C:     (b, l, n)
        D:     (d,) or None
        z:     (b, d, l) gate or None
        delta_bias: (d,) or None
    Returns:
        y: (b, d, l) [, last_state (b, d, n)]
    """
    with torch.autocast(device_type='cuda' if u.is_cuda else 'cpu', enabled=False):
        dtype_in = u.dtype
        u = u.float()
        delta = delta.float()
        if delta_bias is not None:
            delta = delta + delta_bias[..., None].float()
        if delta_softplus:
            delta = F.softplus(delta)
        B = B.float()
        C = C.float()

        batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
        x = A.new_zeros((batch, dim, dstate))
        ys = []

        deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
        deltaB_u = torch.einsum('bdl,bln,bdl->bdln', delta, B, u)

        for i in range(u.shape[2]):
            x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
            ys.append(torch.einsum('bdn,bn->bd', x, C[:, i, :]))
        y = torch.stack(ys, dim=2)  # (b, d, l)

        out = y if D is None else y + u * D[None, :, None].float()
        if z is not None:
            out = out * F.silu(z.float())
        out = out.to(dtype=dtype_in)

    return (out, x) if return_last_state else out


class MambaBlock(nn.Module):
    """Mamba block (linear-time SSM) without CUDA kernels.

    Matches `mamba_ssm.modules.mamba_simple.Mamba` semantics:
    in_proj -> causal depthwise conv -> SiLU -> x_proj (dt, B, C)
    -> dt_proj -> selective scan -> gate SiLU(res) -> out_proj.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = max(1, math.ceil(d_model / 16))

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # S4D real init: A = -(1..n) repeated over channels
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # dt bias init so softplus(bias) ~ U(dt_min, dt_max)
        dt_min, dt_max = 0.001, 0.1
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, hidden_states):
        """hidden_states: (b, l, d_model) -> (b, l, d_model)"""
        b, l, _ = hidden_states.shape

        x_and_res = self.in_proj(hidden_states)
        x, res = x_and_res.chunk(2, dim=-1)

        # causal depthwise conv
        x = self.conv1d(x.transpose(1, 2))[..., :l].transpose(1, 2)
        x = F.silu(x)

        x_dbl = self.x_proj(x)
        dt, B, C = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.linear(dt, self.dt_proj.weight)  # bias applied inside scan

        A = -torch.exp(self.A_log.float())
        y = selective_scan_ref(
            x.transpose(1, 2), dt.transpose(1, 2), A, B, C,
            D=self.D.float(), z=None,
            delta_bias=self.dt_proj.bias.float(), delta_softplus=True,
        )
        y = y.transpose(1, 2)  # (b, l, d_inner)

        y = y * F.silu(res)
        return self.out_proj(y)
