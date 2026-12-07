from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


## SSD Implementation
"""
X: (b, l, h, p)  already multiplied by dt
A: (b, l, h)     = dt * A (still need to apply exp)
B: (b, l, h, n)
C: (b, l, h, n)
initial_state: (b, h, p, n) or None
returns Y: (b, l, h, p), final_state: (b, h, p, n)
"""

# efficient implementation: split into chunk_size blocks
def ssd_chunked(X, A, B, C, chunk_size, initial_state=None):
    b, l, h, p = X.shape
    n = B.shape[-1]

    # pad to a multiple of chunk_size (A=0, X=0 on the pad -> state passes through unchanged)
    pad = (-l) % chunk_size
    if pad:
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        A = F.pad(A, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
    c, q = (l + pad) // chunk_size, chunk_size

    X = X.reshape(b, c, q, h, p)
    B = B.reshape(b, c, q, h, n)
    C = C.reshape(b, c, q, h, n)
    A = A.reshape(b, c, q, h).permute(0, 3, 1, 2)              # (b, h, c, q)
    A_cumsum = torch.cumsum(A, dim=-1)                         # (b, h, c, q)

    # calculate intra-chunk outputs using Y = (L ∘ C B^T) X
    L = torch.exp(segsum(A))                                   # (b, h, c, q, q)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)

    # calculate state at the end of each chunk, from that chunk's inputs only
    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)    # (b, h, c, q)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)

    # calculate true state at the end of each chunk using segsum
    if initial_state is None:
        initial_state = torch.zeros(b, h, p, n, dtype=X.dtype, device=X.device)
    states = torch.cat([initial_state[:, None], states], dim=1)    # (b, c+1, h, p, n)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[..., -1], (1, 0))))  # (b, h, c+1, c+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # calculate true outputs using true states
    state_decay_out = torch.exp(A_cumsum)                      # (b, h, c, q)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)

    Y = (Y_diag + Y_off).reshape(b, c * q, h, p)[:, :l]
    return Y, final_state

"""
Creates mask of the form:
        j=0          j=1        j=2    j=3
i=0  [   0,          -inf,      -inf,  -inf ]
i=1  [   x1,          0,        -inf,  -inf ]
i=2  [   x1+x2,       x2,        0,    -inf ]
i=3  [   x1+x2+x3,    x2+x3,     x3,    0   ]
"""
def segsum(x: torch.Tensor) -> torch.Tensor:
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)                      # x[..., i, j] = x_i
    strict = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~strict, 0)
    out = torch.cumsum(x, dim=-2)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), 0)
    return out.masked_fill(~causal, -torch.inf)


class RMSNorm(nn.Module):
    """x * rsqrt(mean(x^2) + eps) * w, all in fp32, cast back to the input dtype."""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x, out_dtype=None):
        return self._norm(x.float()).to(out_dtype or x.dtype)

    def _norm(self, x_f):
        return x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()


class RMSNormGated(RMSNorm):
    """Mamba2's output norm: RMSNorm(y * silu(z)) (gate applied before norm)."""

    def forward(self, x, z):
        return self._norm(x.float() * F.silu(z.float())).to(x.dtype)


@dataclass
class Mamba2Config:
    # defaults are H-Net's Mamba-2 layers (mamba_ssm defaults + the H-Net ssm_cfg)
    d_model: int = 1024
    d_state: int = 128       # n
    d_conv: int = 4
    expand: int = 2
    headdim: int = 64        # p
    ngroups: int = 1         # g
    chunk_size: int = 256

    @property
    def d_inner(self):
        return self.expand * self.d_model

    @property
    def nheads(self):
        assert self.d_inner % self.headdim == 0
        return self.d_inner // self.headdim

# remembers the last d_conv pre-conv inputs and the last SSM state, used at each step of decode
@dataclass
class InferenceCache:
    conv_state: torch.Tensor   # (b, conv_dim, d_conv)   last d_conv pre-conv inputs
    ssm_state: torch.Tensor    # (b, h, p, n)

    @staticmethod
    def alloc(batch, cfg: Mamba2Config, device=None, dtype=None):
        conv_dim = cfg.d_inner + 2 * cfg.ngroups * cfg.d_state
        return InferenceCache(
            torch.zeros(batch, conv_dim, cfg.d_conv, device=device, dtype=dtype),
            torch.zeros(batch, cfg.nheads, cfg.headdim, cfg.d_state, device=device, dtype=dtype),
        )


class Mamba2Block(nn.Module):
    def __init__(self, cfg: Mamba2Config):
        super().__init__()
        self.cfg = cfg
        d_inner, h, n, g = cfg.d_inner, cfg.nheads, cfg.d_state, cfg.ngroups
        assert h % g == 0
        self.conv_dim = d_inner + 2 * g * n

        # one fused projection to get [z | x | B | C | dt]
        self.in_proj = nn.Linear(cfg.d_model, 2 * d_inner + 2 * g * n + h, bias=False)
        # causal depthwise convolution over [x | B | C]
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, cfg.d_conv,
                                groups=self.conv_dim, padding=cfg.d_conv - 1, bias=True)

        # per-head SSM parameters, values come from the checkpoint
        self.dt_bias = nn.Parameter(torch.empty(h))
        self.A_log = nn.Parameter(torch.empty(h))              # A = -exp(A_log)
        self.D = nn.Parameter(torch.empty(h))

        self.norm = RMSNormGated(d_inner)
        self.out_proj = nn.Linear(d_inner, cfg.d_model, bias=False)

    def _split_proj(self, zxbcdt):
        d_inner, h = self.cfg.d_inner, self.cfg.nheads
        return torch.split(zxbcdt, [d_inner, self.conv_dim, h], dim=-1)

    def _split_xBC(self, xBC):
        d_inner, gn = self.cfg.d_inner, self.cfg.ngroups * self.cfg.d_state
        return torch.split(xBC, [d_inner, gn, gn], dim=-1)

    # (..., g*n) -> (..., h, n)
    def _expand_groups(self, t):
        cfg = self.cfg
        t = t.reshape(*t.shape[:-1], cfg.ngroups, cfg.d_state)
        return t.repeat_interleave(cfg.nheads // cfg.ngroups, dim=-2)

    def _dt(self, dt):
        return F.softplus(dt.float() + self.dt_bias.float())

    # prefill path (runs SSD)
    # u: (b, l, d_model)
    def forward(self, u, cache: InferenceCache | None = None):
        cfg = self.cfg
        b, l, _ = u.shape
        A = -torch.exp(self.A_log.float())                     # (h,)

        z, xBC, dt = self._split_proj(self.in_proj(u))
        dt = self._dt(dt)                                      # (b, l, h) fp32

        # prepare xBC for convolution by transposing (so that F.conv1d works along the right dim) and padding
        # with a cache, the left context is the cached raw inputs from earlier prefill slices / decode steps (a fresh cache
        # is all zeros, which is the same as zero padding); without a cache, pad with 0s
        xt = xBC.transpose(1, 2)                               # (b, conv_dim, l)
        if cache is not None:
            xt = torch.cat([cache.conv_state, xt], dim=-1)     # (b, conv_dim, d_conv + l)
            cache.conv_state.copy_(xt[..., -cfg.d_conv:])      # save last d_conv raw inputs for the next slice / decode
            xt = xt[..., 1:]
        else:
            xt = F.pad(xt, (cfg.d_conv - 1, 0))

        # causal convolution and SiLU (fp32 math, rounded to model dtype like the kernel)
        w, bias = self.conv1d.weight.float(), self.conv1d.bias.float()
        xBC = F.conv1d(xt.float(), w, bias, groups=self.conv_dim)  # (b, conv_dim, l)
        xBC = F.silu(xBC).transpose(1, 2).to(u.dtype)
        x, B, C = self._split_xBC(xBC)
        x = x.reshape(b, l, cfg.nheads, cfg.headdim).float()
        B, C = self._expand_groups(B).float(), self._expand_groups(C).float()

        # SSD, starting from the cached state
        init = None if cache is None else cache.ssm_state.float()
        y, final_state = ssd_chunked(x * dt[..., None], A * dt, B, C, cfg.chunk_size, initial_state=init)
        y = y + x * self.D.float()[:, None]
        y = y.reshape(b, l, cfg.d_inner).to(u.dtype)

        if cache is not None:
            cache.ssm_state.copy_(final_state)

        # gated SiLU, RMSNorm, and linear projection
        return self.out_proj(self.norm(y, z))

    # decode path (runs through one pass of the recurrence)
    # u: (b, 1, d_model)
    def step(self, u, cache: InferenceCache):
        cfg = self.cfg
        assert u.shape[1] == 1, "step() decodes one token at a time"
        A = -torch.exp(self.A_log.float())

        z, xBC, dt = self._split_proj(self.in_proj(u.squeeze(1)))   # (b, ·)

        # causal convolution using the cache's conv_state
        cache.conv_state.copy_(torch.roll(cache.conv_state, shifts=-1, dims=-1))
        cache.conv_state[..., -1] = xBC
        w = self.conv1d.weight.squeeze(1).float()              # (conv_dim, d_conv)
        xBC = F.silu((cache.conv_state.float() * w).sum(-1) + self.conv1d.bias.float()).to(u.dtype)

        x, B, C = self._split_xBC(xBC)
        x = x.reshape(-1, cfg.nheads, cfg.headdim).float()     # (b, h, p)
        B, C = self._expand_groups(B).float(), self._expand_groups(C).float()  # (b, h, n)
        dt = self._dt(dt)                                      # (b, h)

        dA = torch.exp(dt * A)
        state = (cache.ssm_state.float() * dA[..., None, None]
                 + (dt[..., None] * x)[..., None] * B[:, :, None, :])
        cache.ssm_state.copy_(state)
        y = torch.einsum("bhpn,bhn->bhp", state, C) + x * self.D.float()[:, None]
        y = y.reshape(-1, cfg.d_inner).to(u.dtype)

        return self.out_proj(self.norm(y, z)).unsqueeze(1)
