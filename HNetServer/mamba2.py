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
initial_state: (b, h, p, n) or None  used for decode rows or for prefill slices after the first one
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


## packed SSD using chunks
"""
X: (T, h, p), already multiplied by dt, all N sequences are packed along the T axis
A: (T, h), = dt * A (still need to apply exp)
B: (T, h, n)
C: (T, h, n)
cu_seqlens: (N+1,), the index in X that each sequence starts / ends at
initial_states: (N, h, p, n) or None, used for decode rows or for prefill slices after the first one
chunk_size: compute ssd in chunk_size blocks and then combine
returns Y: (T, h, p), final_states: (N, h, p, n)
"""
def ssd_packed(X, A, B, C, cu_seqlens, chunk_size=256, initial_states=None):
    T, h, p = X.shape
    n = B.shape[-1]
    N = cu_seqlens.numel() - 1
    dev, dt = X.device, X.dtype
    assert N >= 1 and T >= 1
    cu_seqlens = cu_seqlens.to(device=dev, dtype=torch.long)
    lens = cu_seqlens.diff()
    empty = lens == 0 # (N,), identifies any zero-length sequences (happens during EMA in H-Net if the sequence only has 1 boundary byte)
    starts, ends = cu_seqlens[:-1].clamp(max=T - 1), (cu_seqlens[1:] - 1).clamp(min=0) # first and last token of each sequence (clamped so empty sequences still index in bounds)
    seq_idx = torch.repeat_interleave(torch.arange(N, device=dev), lens, output_size=T)  # (T,), which sequence each token belongs to

    q = min(chunk_size, 1 << (T - 1).bit_length()) # if T is small, we set the chunk size to T rounded up to the nearest power of 2
    pad = (-T) % q
    if pad:
        # right pad X, A, B, C with 0s
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        A = F.pad(A, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
        seq_idx = torch.cat([seq_idx, seq_idx.new_full((pad,), N)])
    Tp = T + pad # new length with padding
    c = Tp // q # number of chunks
    all_starts = torch.cat([starts, starts.new_tensor([T])]) # (N+1,), start position of each sequence, including the padding "sequence" at the end

    # reshape X, A, B, C, seq_idx from T to (c, q)
    Xc, Bc, Cc = X.reshape(c, q, h, p), B.reshape(c, q, h, n), C.reshape(c, q, h, n)
    sid = seq_idx.reshape(c, q)
    Ac = A.reshape(c, q, h).permute(2, 0, 1) # (h, c, q)

    A_cs = torch.cumsum(Ac, dim=-1) # (h, c, q), perform cumulative sum within each chunk
    A_cs_ex = A_cs - Ac # compute exclusive cum sum (aka don't include currenet token in the sum)
    A_flat, A_flat_ex = A_cs.reshape(h, Tp), A_cs_ex.reshape(h, Tp) # reshape A_cs and A_cs_ex back into (h, Tp)

    has_init = initial_states is not None
    if has_init:
        h0 = torch.cat([initial_states.to(dt), initial_states.new_zeros(1, h, p, n).to(dt)])  # (N+1, h, p, n), stack row of 0s on initial_states to denote padding

    # 1. calculate intra-chunk outputs using Y = (L ∘ C B^T) X
    same = sid[:, :, None] == sid[:, None, :] # (c, q, q), mask so that within each chunk, each token only attends to tokens with the same sequence id
    L = torch.exp(segsum(Ac).masked_fill(~same, -torch.inf)) # (h, c, q, q), apply segsum and same mask on top
    Y = torch.einsum("clhn,cshn,hcls,cshp->clhp", Cc, Bc, L, Xc)

    # 2. calculate intra-chunk end state, only accounts for the final sequence in the chunk
    seq_end = sid[:, -1] # (c,), the sequence id of the last token in each chunk
    in_end = sid == seq_end[:, None] # (c, q), mask so that within each chunk, we only see tokens that match the sequence id from seq_end

    decay_states = torch.exp(A_cs[..., -1:] - A_cs).masked_fill(~in_end, 0)  # (h, c, q)
    u = torch.einsum("cqhn,hcq,cqhp->chpn", Bc, decay_states, Xc) # (c, h, p, n), chunk end states
    
    prev_end = torch.cat([seq_end.new_tensor([-1]), seq_end[:-1]])         # (c,), the sequence active at the end of the previous chunk
    cont = seq_end == prev_end                                             # (c,), indicates whether or not seq_end[c] spans the whole chunk
    
    if has_init:
        # if seq_end[c] started inside chunk c, we have to inject its initial state into the chunk end state 
        a = (all_starts[seq_end] - torch.arange(c, device=dev) * q).clamp(min=0)  # (c,), local index of the first token of seq_end[c] (negative value if the sequence started in a previous chunk)
        expo = A_cs[..., -1] - A_cs_ex.gather(-1, a.expand(h, c)[..., None])[..., 0]  # (h, c), the decay from just before the first token of seq_end[c] to the last token in the chunk
        inj = torch.exp(expo.masked_fill(cont, -torch.inf))  # zero out the decay for chunks where the sequence started in a previous chunk
        u = u + torch.einsum("hc,chpn->chpn", inj, h0[seq_end]) # add the initial states to the previously computed chunk end states, scaled by the decay at the last token in the chunk
    
    # 3. calculate the true chunk end state using segsum, only accounts for the final sequence in the chunk
    log_g = A_cs[..., -1].masked_fill(~cont, -torch.inf) # (h, c), the total decay across each chunk but chunks where the sequence changes get set to -inf so segsum won't carry earlier chunks' states past it
    S = torch.einsum("hzc,chpn->zhpn", torch.exp(segsum(log_g)), u)  # (c, h, p, n), true state at the end of chunk c = sum over all chunks before c, decayed by segsum(log_g)
    S_prev = torch.cat([S.new_zeros(1, h, p, n), S[:-1]]) # shift S to get the true state at the start of each chunk

    # 4. update outputs based on S_prev
    cont_tok = sid == prev_end[:, None] # (c, q), identify tokens whose sequence continue from the previous chunk
    state_decay_out = torch.exp(A_cs).masked_fill(~cont_tok, 0) # (h, c, q), per-token decay from the start of the chunk, 0 for tokens not continuing from the previous chunk
    Y = Y + torch.einsum("clhn,chpn,hcl->clhp", Cc, S_prev, state_decay_out)

    Y = Y.reshape(Tp, h, p)
    B_flat, X_flat, C_flat = Bc.reshape(Tp, h, n), Xc.reshape(Tp, h, p), Cc.reshape(Tp, h, n)
    j = torch.arange(q, device=dev)

    # 5. add initial_states to the first chunk of each sequence (it was already propagated to all later chunks in step 2)
    if has_init:
        last_in_chunk = torch.minimum(ends, (starts // q) * q + q - 1)     # (N,)
        idx = starts[:, None] + j                                          # (N, q)
        valid = (idx <= last_in_chunk[:, None]) & ~empty[:, None]
        idx = torch.where(valid, idx, starts[:, None])
        expo = A_flat[:, idx] - A_flat_ex[:, starts][..., None]            # (h, N, q)
        w = torch.exp(expo.masked_fill(~valid, -torch.inf))
        Y_init = torch.einsum("nqhk,nhpk,hnq->nqhp", C_flat[idx], h0[:N], w)
        Y = Y.index_add(0, idx[valid], Y_init[valid])

    # 6. compute the final state of each sequence
    ce = ends // q # (N,), the chunk holding the last token of each sequence
    lo = torch.maximum(starts, ce * q) # first token of the sequence inside the identified chunk

    idx = lo[:, None] + j # (N, q)
    valid = (idx <= ends[:, None]) & ~empty[:, None]
    idx = torch.where(valid, idx, ends[:, None])

    A_end = A_flat[:, ends] # (h, N)
    w = torch.exp((A_end[..., None] - A_flat[:, idx]).masked_fill(~valid, -torch.inf))  # (h, N, q)
    final = torch.einsum("nqhk,hnq,nqhp->nhpk", B_flat[idx], w, X_flat[idx])  # (N, h, p, n), the final state of the sequence only accounting for the tokens in the last chunk

    # add S_prev for all sequences that started in previous chunk
    started_before = (starts < ce * q) & ~empty
    final = final + torch.einsum("hn,nhpk->nhpk", torch.exp(A_end.masked_fill(~started_before, -torch.inf)), S_prev[ce])
    
    if has_init:
        # add initial_state for all sequences that started in the last chunk
        expo = (A_end - A_flat_ex[:, starts]).masked_fill(started_before, -torch.inf)
        final = final + torch.einsum("hn,nhpk->nhpk", torch.exp(expo), h0[:N])
        final = torch.where(empty[:, None, None, None], h0[:N], final) # empty sequences pass their initial state through unchanged

    return Y[:T], final


## packed causal depthwise convolution
"""
x: (T, D), all N sequences are packed along the T axis
conv_state: (N, D, K), the last K raw inputs each sequence saw before this slice (all zeros for a fresh sequence)
cu_seqlens: (N+1,), the index in x that each sequence starts / ends at
weight: (D, 1, K), bias: (D,), the depthwise nn.Conv1d parameters (groups=D)
returns out: (T, D) fp32 conv output (before SiLU), new_conv_state: (N, D, K) the last K raw inputs of each sequence
"""
def causal_conv1d_packed(x, conv_state, cu_seqlens, weight, bias):
    T, D = x.shape
    N, _, K = conv_state.shape
    dev = x.device
    cu_seqlens = cu_seqlens.to(device=dev, dtype=torch.long)
    lens = cu_seqlens.diff()
    seq_idx = torch.repeat_interleave(torch.arange(N, device=dev), lens, output_size=T)  # (T,), which sequence each token belongs to
    tok = torch.arange(T, device=dev)

    # build an extended buffer where every sequence is preceded by its K-1 most recent cached inputs
    E = T + N * (K - 1)
    seg_start = cu_seqlens[:-1] + torch.arange(N, device=dev) * (K - 1)  # (N,), where each sequence's segment starts in the buffer
    ext = x.new_empty(E, D)
    ext[tok + (seq_idx + 1) * (K - 1)] = x  # token t is shifted right by K-1 for every segment up to and including its own
    state_pos = seg_start[:, None] + torch.arange(K - 1, device=dev)    # (N, K-1), where each sequence's cached inputs go
    ext[state_pos.reshape(-1)] = conv_state[..., 1:].transpose(1, 2).reshape(-1, D).to(x.dtype)

    # perform convolution over the whole buffer and keep the relevant indices for out
    y = F.conv1d(ext.T[None].float(), weight.float(), bias.float(), groups=D)[0]  # (D, E - (K-1))
    out = y[:, tok + seq_idx * (K - 1)].T                                          # (T, D)

    # new conv state = the last K raw inputs of each segment (taken from ext so cached inputs fill in when the sequence is shorter than K)
    seg_end = seg_start + (K - 1) + lens                                           # (N,), one past each segment's last position
    idx = (seg_end[:, None] - K + torch.arange(K, device=dev)).clamp(min=0)        # (N, K)
    new_state = ext[idx].transpose(1, 2)                                           # (N, D, K)
    # zero-length sequences keep their state
    new_state = torch.where((lens == 0)[:, None, None], conv_state.to(x.dtype), new_state)
    return out, new_state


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

    # packed prefill path, N sequences packed along T
    # u: (T, d_model)
    # cache: InferenceCache with batch N, updated in place
    # cu_seqlens: (N+1,), the index in u that each sequence starts / ends at
    def forward_packed(self, u, cache: InferenceCache, cu_seqlens):
        cfg = self.cfg
        T = u.shape[0]
        A = -torch.exp(self.A_log.float())                     # (h,)

        z, xBC, dt = self._split_proj(self.in_proj(u))         # (T, ·)
        dt = self._dt(dt)                                      # (T, h) fp32

        # packed causal convolution and SiLU (fp32 math, rounded to model dtype like the kernel)
        xBC, conv_state = causal_conv1d_packed(xBC, cache.conv_state, cu_seqlens, self.conv1d.weight, self.conv1d.bias)
        cache.conv_state.copy_(conv_state)
        xBC = F.silu(xBC).to(u.dtype)
        x, B, C = self._split_xBC(xBC)
        x = x.reshape(T, cfg.nheads, cfg.headdim).float()
        B, C = self._expand_groups(B).float(), self._expand_groups(C).float()

        # packed SSD, each sequence starting from its own cached state
        y, final_states = ssd_packed(x * dt[..., None], A * dt, B, C, cu_seqlens, cfg.chunk_size,
                                     initial_states=cache.ssm_state.float())
        y = y + x * self.D.float()[:, None]
        y = y.reshape(T, cfg.d_inner).to(u.dtype)
        cache.ssm_state.copy_(final_states)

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
