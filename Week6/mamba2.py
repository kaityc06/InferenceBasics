import math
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

# naive implementation: calculate the recurrence for each token
def ssd_naive(X, A, B, C, initial_state=None):
    b, l, h, p = X.shape
    n = B.shape[-1]
    state = (torch.zeros(b, h, p, n, dtype=X.dtype, device=X.device)
             if initial_state is None else initial_state.clone())
    ys = []
    for t in range(l):
        dA = torch.exp(A[:, t])
        state = state * dA[..., None, None] + X[:, t, :, :, None] * B[:, t, :, None, :]
        ys.append(torch.einsum("bhpn,bhn->bhp", state, C[:, t]))
    return torch.stack(ys, dim=1), state

# efficient implementation: split into chunk_size blocks
def ssd_chunked(X, A, B, C, chunk_size, initial_state=None):
    b, l, h, p = X.shape
    n = B.shape[-1]

    # pad to a multiple of chunk_size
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
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return x_f.to(x.dtype) * self.weight


class RMSNormGated(RMSNorm):
    """Mamba2's output norm: RMSNorm(y * silu(z)) (gate applied before norm)."""

    def forward(self, x, z):
        return super().forward(x * F.silu(z))


@dataclass
class Mamba2Config:
    d_model: int = 256
    n_layer: int = 4
    vocab_size: int = 256
    d_state: int = 64        # n
    d_conv: int = 4
    expand: int = 2
    headdim: int = 32        # p
    ngroups: int = 1         # g
    chunk_size: int = 64
    dt_min: float = 1e-3
    dt_max: float = 1e-1
    dt_init_floor: float = 1e-4
    A_init_range: tuple = (1.0, 16.0)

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
        # causal convolution over [x | B | C]
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, cfg.d_conv,
                                groups=self.conv_dim, padding=cfg.d_conv - 1, bias=True)

        ## initializations will be removed when weights get loaded from H-Net checkpoint
        # initialize dt_bias so that softplus(dt_bias) gives per-head dt values spread log-uniformly in [dt_min, dt_max] at initialization
        dt = torch.exp(torch.rand(h) * (math.log(cfg.dt_max) - math.log(cfg.dt_min))
                       + math.log(cfg.dt_min)).clamp(min=cfg.dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        # A = -exp(A_log), one scalar per head, A_log ~ log U(A_init_range)
        self.A_log = nn.Parameter(torch.log(torch.empty(h).uniform_(*cfg.A_init_range)))
        self.D = nn.Parameter(torch.ones(h))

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


    # prefill path (runs SSD)
    # u: (b, l, d_model)
    def forward(self, u, cache: InferenceCache | None = None):
        cfg = self.cfg
        b, l, _ = u.shape
        A = -torch.exp(self.A_log.float())                     # (h,)

        z, xBC, dt = self._split_proj(self.in_proj(u))
        dt = F.softplus(dt + self.dt_bias)                     # (b, l, h)

        if cache is not None:
            # save last d_conv raw inputs to cache (left-pad with zeros if l < d_conv)
            xt = xBC.transpose(1, 2)                           # (b, conv_dim, l)
            cache.conv_state.copy_(F.pad(xt, (cfg.d_conv - l, 0))[..., -cfg.d_conv:]
                                   if l < cfg.d_conv else xt[..., -cfg.d_conv:])

        # causal convolution and SiLU
        xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :l].transpose(1, 2))
        x, B, C = self._split_xBC(xBC)
        x = x.reshape(b, l, cfg.nheads, cfg.headdim)
        B, C = self._expand_groups(B), self._expand_groups(C)

        # SSD
        y, final_state = ssd_chunked(x * dt[..., None], A * dt, B, C, cfg.chunk_size)
        y = y + x * self.D[:, None]
        y = y.reshape(b, l, cfg.d_inner)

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

        # causal convolution using the contents of the cache
        cache.conv_state.copy_(torch.roll(cache.conv_state, shifts=-1, dims=-1))
        cache.conv_state[..., -1] = xBC
        w = self.conv1d.weight.squeeze(1)                      # (conv_dim, d_conv)
        xBC = F.silu((cache.conv_state * w).sum(-1) + self.conv1d.bias)

        x, B, C = self._split_xBC(xBC)
        x = x.reshape(-1, cfg.nheads, cfg.headdim)             # (b, h, p)
        B, C = self._expand_groups(B), self._expand_groups(C)  # (b, h, n)
        dt = F.softplus(dt + self.dt_bias)                     # (b, h)

        # run recurrence
        dA = torch.exp(dt * A)
        cache.ssm_state.copy_(cache.ssm_state * dA[..., None, None]
                              + (dt[..., None] * x)[..., None] * B[:, :, None, :])
        y = torch.einsum("bhpn,bhn->bhp", cache.ssm_state, C) + x * self.D[:, None]
        y = y.reshape(-1, cfg.d_inner)

        return self.out_proj(self.norm(y, z)).unsqueeze(1)


# ----------------------------------------------------------------------------
# Language model
# ----------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model)
        self.mixer = Mamba2Block(cfg)

    def forward(self, x, cache=None):
        return x + self.mixer(self.norm(x), cache)

    def step(self, x, cache):
        return x + self.mixer.step(self.norm(x), cache)


class Mamba2LM(nn.Module):
    def __init__(self, cfg: Mamba2Config):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(ResidualBlock(cfg) for _ in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight            # tied

    def alloc_cache(self, batch, device=None, dtype=None):
        return [InferenceCache.alloc(batch, self.cfg, device, dtype) for _ in self.layers]

    def forward(self, input_ids, caches=None):
        x = self.embedding(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, None if caches is None else caches[i])
        return self.lm_head(self.norm_f(x))

    def step(self, input_ids, caches):
        """input_ids: (b, 1)"""
        x = self.embedding(input_ids)
        for layer, cache in zip(self.layers, caches):
            x = layer.step(x, cache)
        return self.lm_head(self.norm_f(x))

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens):
        """Greedy decoding: parallel prefill, then constant-memory recurrent steps."""
        p = next(self.parameters())
        caches = self.alloc_cache(input_ids.shape[0], p.device, p.dtype)
        logits = self(input_ids, caches)
        tok = logits[:, -1:].argmax(-1)
        out = [tok]
        for _ in range(max_new_tokens - 1):
            tok = self.step(tok, caches)[:, -1:].argmax(-1)
            out.append(tok)
        return torch.cat([input_ids, *out], dim=1)


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    dt_ = torch.float64

    # 1. Chunked SSD == sequential recurrence (incl. non-multiple length + initial state)
    b, l, h, p, n = 2, 100, 4, 8, 16
    X = torch.randn(b, l, h, p, dtype=dt_)
    A = -torch.rand(b, l, h, dtype=dt_)
    B = torch.randn(b, l, h, n, dtype=dt_)
    C = torch.randn(b, l, h, n, dtype=dt_)
    s0 = torch.randn(b, h, p, n, dtype=dt_)
    for cs in (1, 16, 32, 128):
        Yc, Sc = ssd_chunked(X, A, B, C, cs, s0)
        Yn, Sn = ssd_naive(X, A, B, C, s0)
        assert torch.allclose(Yc, Yn, atol=1e-8) and torch.allclose(Sc, Sn, atol=1e-8), cs
    print("[ok] ssd_chunked matches sequential scan")

    # 2. Prefill + recurrent steps == one full parallel forward
    cfg = Mamba2Config(d_model=64, n_layer=2, vocab_size=100, d_state=16,
                       headdim=16, ngroups=2, chunk_size=8)
    model = Mamba2LM(cfg).to(dt_).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 30))
    with torch.no_grad():
        full = model(ids)
        for prefill_len in (1, 3, 17):
            caches = model.alloc_cache(2, dtype=dt_)
            outs = [model(ids[:, :prefill_len], caches)]
            for t in range(prefill_len, ids.shape[1]):
                outs.append(model.step(ids[:, t:t + 1], caches))
            inc = torch.cat(outs, dim=1)
            err = (inc - full).abs().max().item()
            assert err < 1e-8, (prefill_len, err)
    print("[ok] prefill + step() decode matches full forward")

    # 3. Generation runs; cache size is independent of length
    out = model.generate(ids[:, :5], max_new_tokens=10)
    cache_numel = sum(c.conv_state.numel() + c.ssm_state.numel() for c in caches)
    print(f"[ok] generate -> {tuple(out.shape)}, decode state = {cache_numel} elems (constant in seq len)")
    print(f"     params: {sum(p.numel() for p in model.parameters()):,}")
