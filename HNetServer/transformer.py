from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KVCache:
    k: torch.Tensor   # (b, max_len, h, d), rope already applied
    v: torch.Tensor   # (b, max_len, h, d)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, rotary_dim, rotary_base):
        super().__init__()
        self.h, self.d = num_heads, d_model // num_heads
        self.rotary_dim, self.rotary_base = rotary_dim, rotary_base
        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def alloc_cache(self, batch, max_len, device, dtype):
        shape = (batch, max_len, self.h, self.d)
        return KVCache(torch.zeros(shape, device=device, dtype=dtype),
                       torch.zeros(shape, device=device, dtype=dtype))

    # positional encoding applied to q and k (not v)
    # pos: int (every row starts at the same position) or LongTensor (b,) (one start position per row)
    def _rope(self, x, pos):
        r = self.rotary_dim
        inv_freq = 1.0 / self.rotary_base ** (
            torch.arange(0, r, 2, device=x.device, dtype=torch.float32) / r)
        t = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
        t = t + pos if isinstance(pos, int) else t + pos[:, None].float()  # (s,) or (b, s)
        freqs = t[..., None] * inv_freq                        # (s, r/2) or (b, s, r/2)
        cos = freqs.cos().to(x.dtype).float()[..., None, :]
        sin = freqs.sin().to(x.dtype).float()[..., None, :]
        x1, x2, rest = x[..., : r // 2].float(), x[..., r // 2: r].float(), x[..., r:]
        rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
        return torch.cat([rotated, rest], dim=-1)

    # x: (b, s, d_model)
    # assumes that all sequences in the batch are the same length (does not add padding, all rows share one KV cache), since in practice this is only run for batchs size 1
    def forward(self, x, cache: KVCache | None = None):
        # prefill: positions start at 0 and the cache (if given) starts empty
        b, s, _ = x.shape
        q, k, v = self.Wqkv(x).view(b, s, 3, self.h, self.d).unbind(2)
        # positional encoding applied with pos = 0
        q, k = self._rope(q, 0), self._rope(k, 0)

        # save k and v so decoding can attend over them
        if cache is not None:
            cache.k[:, :s], cache.v[:, :s] = k, v

        # perform attention
        q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))  # (b, ·, h, d) -> (b, h, ·, d)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(b, s, -1).to(x.dtype)
        return self.out_proj(out)

    # batched decode where every row has its own KV cache and position
    # x: (b, 1, d_model)
    # caches: one KVCache per row (each batch 1),
    # pos: one int per row = how many tokens that row's cache already holds.
    def step_ragged(self, x, caches: list[KVCache], pos: list[int]):
        b = x.shape[0]
        assert x.shape[1] == 1 and len(caches) == len(pos) == b
        q, k, v = self.Wqkv(x).view(b, 1, 3, self.h, self.d).unbind(2)
        pos_t = torch.tensor(pos, device=x.device)
        q, k = self._rope(q, pos_t), self._rope(k, pos_t)

        # write each row's new k and v into its own cache, then gather the caches right-padded to the longest row
        L = max(pos) + 1
        K = k.new_zeros(b, L, self.h, self.d)
        V = v.new_zeros(b, L, self.h, self.d)
        for i, (c, p) in enumerate(zip(caches, pos)):
            c.k[0, p], c.v[0, p] = k[i, 0], v[i, 0]
            K[i, :p + 1], V[i, :p + 1] = c.k[0, :p + 1], c.v[0, :p + 1]
        mask = torch.arange(L, device=x.device)[None, :] <= pos_t[:, None]  # (b, L), True = real key

        q, K, V = (t.transpose(1, 2).float() for t in (q, K, V))  # (b, h, ·, d)
        out = F.scaled_dot_product_attention(q, K, V, attn_mask=mask[:, None, None, :])
        out = out.transpose(1, 2).reshape(b, 1, -1).to(x.dtype)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_intermediate):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 2 * d_intermediate, bias=False)
        self.fc2 = nn.Linear(d_intermediate, d_model, bias=False)

    def forward(self, x):
        y, gate = self.fc1(x).chunk(2, dim=-1)
        return self.fc2((F.silu(gate.float()) * y.float()).to(x.dtype))
