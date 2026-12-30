import json
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba2 import InferenceCache, Mamba2Block, Mamba2Config, RMSNorm, ssd_chunked
from transformer import CausalSelfAttention, KVCache, SwiGLU

BOS, EOS = 254, 255

@dataclass
class HNetConfig:
    """
    architecture:
    encoder: 4 Mamba2 blocks with no MLP
    main network: 22 Transformer blocks with MLP (SwiGLU)
    decoder: 4 Mamba2 blocks with no MLP
    """
    vocab_size: int = 256
    d_model: tuple = (1024, 1536)             # (outer, main network)
    n_encoder: int = 4                        # Mamba-2 layers
    n_main: int = 22                          # Transformer layers
    n_decoder: int = 4                        # Mamba-2 layers
    d_intermediate: int = 4096                # SwiGLU width in the main network
    num_heads: int = 16
    rotary_dim: int = 48
    rotary_base: float = 10000.0
    ssm: Mamba2Config = field(default_factory=lambda: Mamba2Config(
        d_model=1024, d_state=128, d_conv=4, expand=2, headdim=64, chunk_size=256))

    # function for reading config from the official H-Net repo
    @staticmethod
    def from_json(path):
        c = json.load(open(path))
        enc, (main,), dec = c["arch_layout"]
        assert enc[0] == dec[0] == "m" and main[0] == "T", c["arch_layout"]
        assert c["attn_cfg"]["window_size"][1] == -1, "main network uses global attention"
        assert not c.get("tie_embeddings", False)
        s, a = c["ssm_cfg"], c["attn_cfg"]
        # the official configs leave out headdim, ngroups and the rotary base, so fall back to the defaults the official code uses (mamba_ssm's Mamba2 and H-Net's CausalMHA)
        base = a.get("rotary_emb_base", 10000.0)
        return HNetConfig(
            vocab_size=c["vocab_size"], d_model=tuple(c["d_model"]),
            n_encoder=int(enc[1:]), n_main=int(main[1:]), n_decoder=int(dec[1:]),
            d_intermediate=c["d_intermediate"][1],
            num_heads=a["num_heads"][1],
            rotary_dim=a["rotary_emb_dim"][1],
            rotary_base=float(base[1] if isinstance(base, list) else base),
            ssm=Mamba2Config(d_model=c["d_model"][0], d_state=s["d_state"], d_conv=s["d_conv"],
                             expand=s["expand"], headdim=s.get("headdim", 64),
                             ngroups=s.get("ngroups", 1), chunk_size=s["chunk_size"]))


# wrapper for one layer of the MambaStack or TransformerStack
class Block(nn.Module):
    # mixer is either Mamba2Block or CausalSelfAttention
    def __init__(self, d_model, mixer, mlp=None):
        super().__init__()
        self.norm1, self.mixer = RMSNorm(d_model), mixer

        # mlp and norm2 are only applied in TransformerStack
        if mlp is not None: 
            self.norm2, self.mlp = RMSNorm(d_model), mlp
        else:
            self.mlp = None

    # runs norm1 and then the layer itself, applies residual connection, and runs mlp + norm2 (if applicable)
    def forward(self, r, dtype, run_mixer):
        r = r + run_mixer(self.norm1(r, dtype)).float()
        if self.mlp is not None:
            r = r + self.mlp(self.norm2(r, dtype)).float()
        return r


class MambaStack(nn.Module):
    def __init__(self, cfg: Mamba2Config, n_layers):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(Block(cfg.d_model, Mamba2Block(cfg)) for _ in range(n_layers))
        self.rmsnorm = RMSNorm(cfg.d_model)

    def alloc_cache(self, batch, device, dtype):
        return [InferenceCache.alloc(batch, self.cfg, device, dtype) for _ in self.layers]

    def forward(self, x, caches=None):
        r = x.float()
        for i, layer in enumerate(self.layers):
            c = None if caches is None else caches[i]
            r = layer(r, x.dtype, lambda h: layer.mixer(h, c)) # runs Block.forward() with run_mixer as Mamba2Block.forward()
        return self.rmsnorm(r, x.dtype)

    def forward_packed(self, x, caches, cu_seqlens):
        cu_seqlens = cu_seqlens.to(device=x.device, dtype=torch.long) # move once here instead of once per layer
        r = x.float()
        for layer, c in zip(self.layers, caches):
            r = layer(r, x.dtype, lambda h: layer.mixer.forward_packed(h, c, cu_seqlens)) # runs Block.forward() with run_mixer as Mamba2Block.forward_packed()
        return self.rmsnorm(r, x.dtype)

    def step(self, x, caches):
        r = x.float()
        for layer, c in zip(self.layers, caches):
            r = layer(r, x.dtype, lambda h: layer.mixer.step(h, c)) # runs Block.forward() with run_mixer as Mamba2Block.step()
        return self.rmsnorm(r, x.dtype)


class TransformerStack(nn.Module):
    def __init__(self, cfg: HNetConfig):
        super().__init__()
        d = cfg.d_model[1]
        self.layers = nn.ModuleList(
            Block(d, CausalSelfAttention(d, cfg.num_heads, cfg.rotary_dim, cfg.rotary_base),
                  SwiGLU(d, cfg.d_intermediate))
            for _ in range(cfg.n_main))
        self.rmsnorm = RMSNorm(d)

    # one KVCache for all layers, (n_layers, batch, max_len, h, d), so a sequence's whole cache can be copied in one op
    def alloc_cache(self, batch, max_len, device, dtype):
        attn = self.layers[0].mixer
        shape = (len(self.layers), batch, max_len, attn.h, attn.d)
        return KVCache(torch.zeros(shape, device=device, dtype=dtype),
                       torch.zeros(shape, device=device, dtype=dtype))

    # pos is number of tokens already in the cache 
    def forward(self, x, cache: KVCache | None = None, pos: int = 0):
        r = x.float()
        for i, layer in enumerate(self.layers):
            c = None if cache is None else KVCache(cache.k[i], cache.v[i])
            r = layer(r, x.dtype, lambda h: layer.mixer(h, c, pos))
        return self.rmsnorm(r, x.dtype)

    # batched decode over sequences with different cache lengths. x: (b, 1, d),
    # cache: KVCache (n_layers, b, L, h, d) with every row right-padded
    # pos: one int per row
    def step_ragged(self, x, cache: KVCache, pos: list[int]):
        # the position tensor and mask are the same for every layer, so build them once per step
        pos_t = torch.tensor(pos, device=x.device)
        L = cache.k.shape[2]
        mask = (torch.arange(L, device=x.device)[None, :] <= pos_t[:, None])[:, None, None, :]  # (b, 1, 1, L)
        r = x.float()
        for i, layer in enumerate(self.layers):
            c = KVCache(cache.k[i], cache.v[i])
            r = layer(r, x.dtype, lambda h: layer.mixer.step_ragged(h, c, pos_t, mask))
        return self.rmsnorm(r, x.dtype)


# encoder output and decoder input have dimension 1024 but transformer input / output is 1536, so we need to pad and slice back
class MainNetwork(nn.Module):
    def __init__(self, cfg: HNetConfig):
        super().__init__()
        d0, d1 = cfg.d_model
        self.pad_dimension = nn.Parameter(torch.zeros(d1 - d0))
        self.main_network = TransformerStack(cfg)

    def _pad(self, x):
        return torch.cat([x, self.pad_dimension.expand(*x.shape[:-1], -1)], dim=-1)

    def forward(self, x, caches=None, pos=0):
        return self.main_network(self._pad(x), caches, pos)[..., :x.shape[-1]]

    def step_ragged(self, x, cache, pos):
        return self.main_network.step_ragged(self._pad(x), cache, pos)[..., :x.shape[-1]]


# calculates p_t based on encoder output and determines if t is boundary byte if p_t > 0.5
class RoutingModule(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.q_proj_layer = nn.Linear(d_model, d_model, bias=False)
        self.k_proj_layer = nn.Linear(d_model, d_model, bias=False)

    # calculates p_t = (1 - cos(q_{t-1}, k_t)) / 2, with p_0 = 1
    def _prob(self, prev, cur, eq):
        cos = torch.einsum(eq,
                           F.normalize(self.q_proj_layer(prev), dim=-1),
                           F.normalize(self.k_proj_layer(cur), dim=-1))
        return torch.clamp((1 - cos) / 2, min=0.0, max=1.0)

    # h = encoder output: (b, l, d)
    # prev_h = encoder output of the last byte of the previous prefill slice (b, d)
    # if there is no prev_h, h starts the sequence (h[:, 0] is BOS), so set its p to 1 so that it always starts the first chunk
    # returns p: (b,l) and boundary: (b, l) bool
    def forward(self, h, prev_h=None):
        p = self._prob(h[:, :-1], h[:, 1:], "bld,bld->bl")
        first = p.new_ones(h.shape[0], 1) if prev_h is None else self._prob(prev_h, h[:, 0], "bd,bd->b")[:, None]
        p = torch.cat([first, p], dim=1)
        return p, p > 0.5

    # h, prev_h: (b, d)
    def step(self, h, prev_h):
        p = self._prob(prev_h, h, "bd,bd->b")
        return p, p > 0.5


# z = main-network outputs: (b, m, d), p = boundary probabilities: (b, m)
# initial = the EMA value at the end of the previous prefill slice (b, d), or None to start from zero
# smooths z using EMA
def dechunk_ema(z, p, initial=None):
    # to calculate EMA, we can use the same SSD scan as Mamba-2, with decay A_j = log(1 - p_j), input X_j = p_j z_j and B = C = 1
    b, m, d = z.shape
    X = (p[..., None] * z.float())[:, :, None, :]              # (b, m, 1, d)
    A = torch.log1p(-p)[..., None]                             # (b, m, 1)
    ones = torch.ones(b, m, 1, 1, device=z.device)
    init = None if initial is None else initial.float()[:, None, :, None]  # (b, h=1, p=d, n=1)
    y, _ = ssd_chunked(X, A, ones, ones, chunk_size=256, initial_state=init)
    return y[:, :, 0]                                          # (b, m, d) fp32


@dataclass
class HNetCache:
    encoder: list                     # Mamba InferenceCache per layer
    decoder: list
    main: KVCache                     # all Transformer layers' KV cache: (n_layers, b, max_len, h, d)
    main_len: int = 0                 # number of chunks the main network has seen
    last_h: torch.Tensor | None = None       # routing: encoder output of the previous byte
    last_value: torch.Tensor | None = None   # dechunk: current EMA value (b, d)


class HNetBackbone(nn.Module):
    def __init__(self, cfg: HNetConfig):
        super().__init__()
        d0 = cfg.d_model[0]
        self.encoder = MambaStack(cfg.ssm, cfg.n_encoder)
        self.main_network = MainNetwork(cfg)
        self.decoder = MambaStack(cfg.ssm, cfg.n_decoder)
        self.routing_module = RoutingModule(d0)
        self.residual_proj = nn.Linear(d0, d0)

    def _residual(self, h_enc, h_dechunk):
        return (h_dechunk.float() + self.residual_proj(h_enc.float())).to(h_enc.dtype)

    # x: (1, l, d)
    def forward(self, x, cache: HNetCache | None = None):
        assert x.shape[0] == 1, "chunk lengths differ per sequence; batch size 1 only"
        prev_h = None if cache is None else cache.last_h           # encoder output of the byte before this prefill slice
        prev_ema = None if cache is None else cache.last_value     # EMA value of the byte before this prefill slice
        main_network_pos = 0 if cache is None else cache.main_len  # number of chunks the main network has already seen

        # encoder
        h = self.encoder(x, None if cache is None else cache.encoder)

        # route + chunk
        p, boundary = self.routing_module(h, prev_h)
        chunks = h[boundary][None]                             # (1, m, d)
        m = chunks.shape[1]

        # main network over chunks, then EMA on its outputs
        if m:
            z = self.main_network(chunks, None if cache is None else cache.main, main_network_pos)
            p_c = p[boundary].float().clamp(1e-4, 1 - 1e-4)[None]
            ema = dechunk_ema(z, p_c, prev_ema)                # (1, m, d) fp32
        else:
            ema = h.new_zeros(1, 0, h.shape[-1], dtype=torch.float32)

        # decompress the chunks into byte-granularity by copying each chunk's EMA value to the bytes that belong to that chunk
        # bytes before the current prefill slice's first boundary byte belong to the previous slice's last chunk, so they should be assigned prev_ema
        # build lookup table [prev_ema, ema] and index into it
        prev = ema.new_zeros(1, 1, h.shape[-1]) if prev_ema is None else prev_ema.float()[:, None]
        idx = boundary.long().cumsum(-1)
        out = torch.cat([prev, ema], dim=1)[:, idx[0]].to(h.dtype)

        # update cache
        if cache is not None:
            cache.main_len += m
            cache.last_h = h[:, -1].clone()
            cache.last_value = out[:, -1].clone()

        # decoder
        return self.decoder(self._residual(h, out), None if cache is None else cache.decoder)

    # x: (b, 1, d)
    def step_batched(self, x, caches: list[HNetCache]):
        # encoder
        enc = _stack_mamba([c.encoder for c in caches])
        h = self.encoder.step(x, enc)                          # (b, 1, d)
        _unstack_mamba(enc, [c.encoder for c in caches])

        # route
        prev_h = torch.cat([c.last_h for c in caches])         # (b, d)
        p, boundary = self.routing_module.step(h[:, 0], prev_h)
        last_value = torch.cat([c.last_value for c in caches]) # (b, d)

        # determine which rows have the current token marked as a boundary
        is_boundary = boundary.tolist()
        rows = [i for i, bnd in enumerate(is_boundary) if bnd]

        # main network runs only on boundary rows
        if rows:
            seqs, pos = [caches[i].main for i in rows], [caches[i].main_len for i in rows]
            kv = _stack_kv(seqs, pos)
            z = self.main_network.step_ragged(h[rows], kv, pos)[:, 0]
            _unstack_kv(kv, seqs, pos)
            p_b = p[rows].float().clamp(1e-4, 1 - 1e-4)[:, None]
            last_value[rows] = (p_b * z.float() + (1 - p_b) * last_value[rows].float()).to(h.dtype)

        # update caches
        for i, c in enumerate(caches):
            c.last_h, c.last_value = h[i:i + 1, 0], last_value[i:i + 1]
            c.main_len += is_boundary[i]

        # decoder
        dec = _stack_mamba([c.decoder for c in caches])
        y = self.decoder.step(self._residual(h, last_value[:, None]), dec)
        _unstack_mamba(dec, [c.decoder for c in caches])
        return y


# batches sequences together for encode / decoder by creating a single cache per encoder / decoder layer with al request sates concatenated along batch dim
def _stack_mamba(seqs):
    return [InferenceCache(torch.cat([s[l].conv_state for s in seqs]), torch.cat([s[l].ssm_state for s in seqs]))
            for l in range(len(seqs[0]))]


# after encoder / decoder is run, we write the batched cache back into each sequence's own cache
def _unstack_mamba(batched, seqs):
    for i, s in enumerate(seqs):
        for c, b in zip(s, batched):
            c.conv_state, c.ssm_state = b.conv_state[i:i + 1], b.ssm_state[i:i + 1]


# before main network runs, batch each requests own KV cache into a single one
def _stack_kv(seqs: list[KVCache], pos: list[int]):
    L = max(pos) + 1
    if len(seqs) == 1:
        return KVCache(seqs[0].k[:, :, :L], seqs[0].v[:, :, :L])
    n_layers, _, _, h, d = seqs[0].k.shape
    K = seqs[0].k.new_zeros(n_layers, len(seqs), L, h, d)
    V = torch.zeros_like(K)
    for i, (s, p) in enumerate(zip(seqs, pos)):
        K[:, i, :p], V[:, i, :p] = s.k[:, 0, :p], s.v[:, 0, :p]
    return KVCache(K, V)


# after the main network, copy each sequence's new key/value back into its own cache
def _unstack_kv(batched: KVCache, seqs: list[KVCache], pos: list[int]):
    if len(seqs) == 1:
        return  # _stack_kv returned a view, so the step already wrote into the sequence's cache
    for i, (s, p) in enumerate(zip(seqs, pos)):
        s.k[:, 0, p], s.v[:, 0, p] = batched.k[:, i, p], batched.v[:, i, p]


class HNetLM(nn.Module):
    def __init__(self, cfg: HNetConfig = HNetConfig()):
        super().__init__()
        self.cfg = cfg
        self.embeddings = nn.Embedding(cfg.vocab_size, cfg.d_model[0])
        self.backbone = HNetBackbone(cfg)
        self.lm_head = nn.Linear(cfg.d_model[0], cfg.vocab_size, bias=False)

    def alloc_cache(self, batch, max_len):
        p = self.lm_head.weight
        bb = self.backbone
        return HNetCache(
            encoder=bb.encoder.alloc_cache(batch, p.device, p.dtype),
            decoder=bb.decoder.alloc_cache(batch, p.device, p.dtype),
            main=bb.main_network.main_network.alloc_cache(batch, max_len, p.device, p.dtype))

    # input_ids: (1, l)
    def forward(self, input_ids, cache=None):
        return self.lm_head(self.backbone(self.embeddings(input_ids), cache))

    # input_ids: (b, 1), caches: one HNetCache (batch 1) per row
    def step_batched(self, input_ids, caches):
        return self.lm_head(self.backbone.step_batched(self.embeddings(input_ids), caches))


# builds the model, loads the official state dict, and casts everything to dtype except Mamba's D and the residual projection (stays fp32)
def load_hnet(ckpt_path, cfg: HNetConfig = HNetConfig(), dtype=torch.bfloat16, device="cpu"):
    model = HNetLM(cfg)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(sd, strict=True)
    model.to(device=device, dtype=dtype)
    for name, prm in model.named_parameters():
        if name.endswith("mixer.D") or name.startswith("backbone.residual_proj."):
            prm.data = sd[name].to(device=device, dtype=torch.float32)
    return model.eval()

