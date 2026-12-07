from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KVCache:
    # each has dim (n_layers, b, max_len, h, d) or (b, max_len, h, d) for a single layer
    k: torch.Tensor   # rope already applied
    v: torch.Tensor


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, rotary_dim, rotary_base):
        super().__init__()
        self.h, self.d = num_heads, d_model // num_heads
        self.rotary_dim, self.rotary_base = rotary_dim, rotary_base
        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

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
    # pos: position of the first new token (= number of tokens already in the cache), > 0 only when continuing a chunked prefill
    def forward(self, x, cache: KVCache | None = None, pos: int = 0):
        assert pos == 0 or cache is not None, "continuing a prefill needs the cache"
        b, s, _ = x.shape
        q, k, v = self.Wqkv(x).view(b, s, 3, self.h, self.d).unbind(2)
        q, k = self._rope(q, pos), self._rope(k, pos)

        if cache is not None:
            # cache k and v so later slices and decoding can attend over them
            cache.k[:, pos:pos + s], cache.v[:, pos:pos + s] = k, v
            
            # if earlier prefill slices have already run, attend over the full cached k and v (their chunks plus these; a view, not a copy)
            if pos:
                k, v = cache.k[:, :pos + s], cache.v[:, :pos + s]

        # perform attention
        q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))  # (b, ·, h, d) -> (b, h, ·, d)
        if pos == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # (s, pos + s)
            # left (s, pos) is all True so that every new query sees all earlier keys
            # right (s, s) is lower triangular, so queries can only see earlier keys (standard causal attention)
            mask = (torch.arange(pos + s, device=x.device)[None, :]
                    <= pos + torch.arange(s, device=x.device)[:, None])
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, s, -1).to(x.dtype)
        return self.out_proj(out)

    # batched decode over sequences at different positions
    # x: (b, 1, d_model)
    # cache: KVCache (b, L, h, d), rows are right-padded
    # pos: LongTensor (b,) = how many tokens each row's cache already holds (where the new token goes)
    # mask: (b, 1, 1, L) bool, True = real key
    def step_ragged(self, x, cache: KVCache, pos, mask):
        b = x.shape[0]
        assert x.shape[1] == 1
        q, k, v = self.Wqkv(x).view(b, 1, 3, self.h, self.d).unbind(2)
        q, k = self._rope(q, pos), self._rope(k, pos)

        # write every row's new k and v at its own position in one scatter
        rows = torch.arange(b, device=x.device)
        cache.k[rows, pos], cache.v[rows, pos] = k[:, 0], v[:, 0]

        q, K, V = (t.transpose(1, 2).float() for t in (q, cache.k, cache.v))  # (b, h, ·, d)
        out = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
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
