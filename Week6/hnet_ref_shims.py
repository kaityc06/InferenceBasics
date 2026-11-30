"""Run the *official* H-Net code (github.com/goombalab/hnet) without its CUDA kernels
(CPU, Apple MPS, or CUDA without the kernel packages installed).

The official code imports CUDA/Triton-only packages: mamba_ssm, flash_attn, causal_conv1d.
`install(ref_dir)` registers stand-in modules for exactly the symbols H-Net imports,
built from the upstream projects' own pure-PyTorch reference implementations:

  * the `Mamba2` module is upstream mamba_ssm's `modules/mamba2.py`, executed verbatim;
  * kernels are replaced by upstream `*_ref` functions (chunk_state_ref, state_passing_ref,
    chunk_scan_ref, selective_state_update_ref, rms_norm_ref, causal_conv1d(_update)_ref,
    flash-attn's attention_ref / apply_rotary_emb_torch), pulled out of the pinned source
    files with `ast` so the surrounding Triton imports are never executed.

Like the real kernels, every shim upcasts to fp32 internally and writes results/states in
the caller's dtype. `ref_dir` must contain clones at the commits H-Net pins (see
fetch_hnet_reference.sh): hnet/, mamba/, flash-attention/, causal-conv1d/.
"""
import ast
import importlib.util
import math
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


def _extract(path, names):
    """Exec only the named top-level functions from an upstream source file."""
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = set(names) - {n.name for n in nodes}
    assert not missing, f"{missing} not found in {path}"
    ns = {"torch": torch, "F": F, "math": math, "rearrange": rearrange, "repeat": repeat}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return [ns[n] for n in names]


def _module(name, **attrs):
    m = types.ModuleType(name)
    m.__path__ = []  # lets `import a.b.c` resolve through sys.modules
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def add_official_repo(ref_dir):
    """Make the official `hnet` package and generate.py importable (and nothing else).
    Use this alone on a CUDA machine with the real mamba_ssm/flash_attn/causal_conv1d."""
    sys.path.insert(0, str(Path(ref_dir) / "hnet"))


def install(ref_dir):
    """Register the CPU/any-device stand-ins, then make the official code importable.
    Overrides the real kernel packages even if they are installed."""
    ref = Path(ref_dir)
    mamba, fa, cc = ref / "mamba", ref / "flash-attention", ref / "causal-conv1d"
    tri = mamba / "mamba_ssm/ops/triton"

    (chunk_state_ref,) = _extract(tri / "ssd_chunk_state.py", ["chunk_state_ref"])
    (state_passing_ref,) = _extract(tri / "ssd_state_passing.py", ["state_passing_ref"])
    (chunk_scan_ref,) = _extract(tri / "ssd_chunk_scan.py", ["chunk_scan_ref"])
    (selective_state_update_ref,) = _extract(tri / "selective_state_update.py",
                                             ["selective_state_update_ref"])
    (gated_rms_norm_ref,) = _extract(tri / "layernorm_gated.py", ["rms_norm_ref"])
    causal_conv1d_ref, causal_conv1d_update_ref = _extract(
        cc / "causal_conv1d/causal_conv1d_interface.py",
        ["causal_conv1d_ref", "causal_conv1d_update_ref"])
    (fa_rms_norm_ref,) = _extract(fa / "flash_attn/ops/triton/layer_norm.py", ["rms_norm_ref"])
    construct_local_mask, attention_ref = _extract(
        fa / "tests/test_flash_attn.py", ["construct_local_mask", "attention_ref"])
    rotate_half, apply_rotary_emb_torch = _extract(
        fa / "flash_attn/layers/rotary.py", ["rotate_half", "apply_rotary_emb_torch"])

    # ---------------- causal_conv1d ----------------
    def causal_conv1d_fn(x, weight, bias=None, seq_idx=None, initial_states=None,
                         return_final_states=False, final_states_out=None, activation=None):
        assert seq_idx is None and initial_states is None and not return_final_states
        return causal_conv1d_ref(x.float(), weight.float(), bias.float(),
                                 activation=activation).to(x.dtype)

    def causal_conv1d_update(x, conv_state, weight, bias=None, activation=None,
                             cache_seqlens=None, conv_state_indices=None):
        assert cache_seqlens is None and conv_state_indices is None
        state = conv_state.float()
        out = causal_conv1d_update_ref(x.float(), state, weight.float(), bias.float(), activation)
        conv_state.copy_(state)
        return out.to(x.dtype)

    _module("causal_conv1d", causal_conv1d_fn=causal_conv1d_fn,
            causal_conv1d_update=causal_conv1d_update)

    # ---------------- mamba_ssm ops ----------------
    def mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size, D=None, z=None, dt_bias=None,
                                  initial_states=None, seq_idx=None, cu_seqlens=None,
                                  dt_softplus=False, dt_limit=(0.0, float("inf")),
                                  return_final_states=False, return_varlen_states=False):
        assert initial_states is None and seq_idx is None and cu_seqlens is None
        assert dt_limit == (0.0, float("inf")) and not return_varlen_states
        dtype, L = x.dtype, x.shape[1]
        dt = dt.float()
        if dt_bias is not None:
            dt = dt + dt_bias.float()
        if dt_softplus:
            dt = F.softplus(dt)
        # pad to whole chunks; padded steps have dt = 0 and x = 0, so they leave the state alone
        pad = (-L) % chunk_size
        x, B, C = (F.pad(t.float(), (0, 0, 0, 0, 0, pad)) for t in (x, B, C))
        z = None if z is None else F.pad(z.float(), (0, 0, 0, 0, 0, pad))
        dt = rearrange(F.pad(dt, (0, 0, 0, pad)), "b (c l) h -> b h c l", l=chunk_size)
        dA_cumsum = torch.cumsum(dt * A.float()[:, None, None], dim=-1)
        states = chunk_state_ref(B, x, dt, dA_cumsum)
        n = states.shape[-1]
        states, final = state_passing_ref(rearrange(states, "... p n -> ... (p n)"),
                                          dA_cumsum[:, :, :, -1])
        states = rearrange(states, "... (p n) -> ... p n", n=n)
        out = chunk_scan_ref(B, C, x, dt, dA_cumsum, states,
                             D=None if D is None else D.float(), z=z)[:, :L].to(dtype)
        if return_final_states:
            return out, rearrange(final, "... (p n) -> ... p n", n=n)
        return out

    def mamba_split_conv1d_scan_combined(*a, **k):
        raise NotImplementedError("training-only fused path")

    def selective_state_update(state, x, dt, A, B, C, D=None, z=None, dt_bias=None,
                               dt_softplus=False, **kw):
        s = state.float()
        out = selective_state_update_ref(
            s, x.float(), dt.float(), A.float(), B.float(), C.float(),
            D=None if D is None else D.float(), z=None if z is None else z.float(),
            dt_bias=None if dt_bias is None else dt_bias.float(), dt_softplus=dt_softplus)
        state.copy_(s)  # output above was read from the fp32 state, like the kernel
        return out.to(x.dtype)

    class GatedRMSNorm(nn.Module):
        def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True,
                     device=None, dtype=None):
            super().__init__()
            self.eps, self.group_size, self.norm_before_gate = eps, group_size, norm_before_gate
            self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
            self.register_parameter("bias", None)

        def forward(self, x, z=None):
            return gated_rms_norm_ref(x, self.weight, self.bias, z=z, eps=self.eps,
                                      group_size=self.group_size,
                                      norm_before_gate=self.norm_before_gate, upcast=True)

    _module("mamba_ssm")
    _module("mamba_ssm.ops")
    _module("mamba_ssm.ops.triton")
    _module("mamba_ssm.ops.triton.ssd_combined",
            mamba_chunk_scan_combined=mamba_chunk_scan_combined,
            mamba_split_conv1d_scan_combined=mamba_split_conv1d_scan_combined)
    _module("mamba_ssm.ops.triton.selective_state_update",
            selective_state_update=selective_state_update)
    _module("mamba_ssm.ops.triton.layernorm_gated", RMSNorm=GatedRMSNorm)
    _module("mamba_ssm.distributed")
    _module("mamba_ssm.distributed.tensor_parallel",
            ColumnParallelLinear=None, RowParallelLinear=None)
    _module("mamba_ssm.distributed.distributed_utils", all_reduce=None, reduce_scatter=None)
    _module("mamba_ssm.modules")
    spec = importlib.util.spec_from_file_location(
        "mamba_ssm.modules.mamba2", mamba / "mamba_ssm/modules/mamba2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)  # upstream Mamba2, unmodified

    # ---------------- flash_attn ----------------
    class RMSNorm(nn.Module):
        def __init__(self, hidden_size, eps=1e-5, dropout_p=0.0, zero_centered_weight=False,
                     device=None, dtype=None):
            super().__init__()
            assert dropout_p == 0.0 and not zero_centered_weight
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
            self.register_parameter("bias", None)

        def forward(self, x, residual=None, prenorm=False, residual_in_fp32=False):
            # kernel: x (+ residual) in fp32, residual_out kept in fp32 when residual_in_fp32
            assert residual_in_fp32
            out = fa_rms_norm_ref(x, self.weight, self.bias, residual=residual, eps=self.eps,
                                  prenorm=prenorm, upcast=True)
            return out

    def swiglu(x, y):
        return (F.silu(x.float()) * y.float()).to(x.dtype)

    def apply_rotary(x, cos, sin, seqlen_offsets=0, cu_seqlens=None, max_seqlen=None,
                     interleaved=False, inplace=False, conjugate=False):
        assert cu_seqlens is None and isinstance(seqlen_offsets, int)
        s = x.shape[1]
        cos = cos[seqlen_offsets:seqlen_offsets + s].float()
        sin = sin[seqlen_offsets:seqlen_offsets + s].float()
        out = apply_rotary_emb_torch(x.float(), cos, -sin if conjugate else sin,
                                     interleaved).to(x.dtype)
        if inplace:
            x.copy_(out)
            return x
        return out

    def _attn(q, k, v, softmax_scale, causal, window_size):
        assert softmax_scale is None  # H-Net uses the default 1/sqrt(head_dim)
        return attention_ref(q, k, v, causal=causal, window_size=window_size)[0]

    def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False,
                                  window_size=(-1, -1), **kw):
        return _attn(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], softmax_scale, causal, window_size)

    def flash_attn_kvpacked_func(q, kv, dropout_p=0.0, softmax_scale=None, causal=False,
                                 window_size=(-1, -1), **kw):
        return _attn(q, kv[:, :, 0], kv[:, :, 1], softmax_scale, causal, window_size)

    def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, rotary_cos=None,
                                rotary_sin=None, cache_seqlens=None, softmax_scale=None,
                                causal=False, window_size=(-1, -1), rotary_interleaved=True, **kw):
        # writes the new k/v into the cache in place (after rotary), then attends over it
        assert isinstance(cache_seqlens, int) and k is not None
        start, n = cache_seqlens, k.shape[1]
        if rotary_cos is not None:
            q = apply_rotary(q, rotary_cos, rotary_sin, start, interleaved=rotary_interleaved)
            k = apply_rotary(k, rotary_cos, rotary_sin, start, interleaved=rotary_interleaved)
        k_cache[:, start:start + n] = k
        v_cache[:, start:start + n] = v
        return _attn(q, k_cache[:, :start + n], v_cache[:, :start + n],
                     softmax_scale, causal, window_size)

    def _varlen(*a, **k):
        raise NotImplementedError("packed (varlen) mode is not used for generation")

    class GenerationMixin:
        pass

    _module("flash_attn", flash_attn_qkvpacked_func=flash_attn_qkvpacked_func,
            flash_attn_kvpacked_func=flash_attn_kvpacked_func,
            flash_attn_with_kvcache=flash_attn_with_kvcache,
            flash_attn_varlen_qkvpacked_func=_varlen,
            flash_attn_varlen_kvpacked_func=_varlen)
    _module("flash_attn.utils")
    _module("flash_attn.utils.generation", GenerationMixin=GenerationMixin)
    _module("flash_attn.ops")
    _module("flash_attn.ops.activations", swiglu=swiglu)
    _module("flash_attn.ops.triton")
    _module("flash_attn.ops.triton.layer_norm", RMSNorm=RMSNorm)
    _module("flash_attn.ops.triton.rotary", apply_rotary=apply_rotary)

    # the official repo itself (hnet package + generate.py at its root)
    add_official_repo(ref)

    # The one edit to official code: H-Net's thin wrappers around flash-attn assert
    # `is_cuda` and fp16/bf16. Re-bind their (non-varlen) forwards without those asserts;
    # the calls they make are otherwise exactly the upstream ones.
    import hnet.modules.mha as mha

    def self_attn_forward(self, qkv, cu_seqlens=None, max_seqlen=None):
        assert cu_seqlens is None
        return mha.flash_attn_qkvpacked_func(qkv, softmax_scale=self.softmax_scale, causal=True,
                                             window_size=(self.window_size, -1))

    def cross_attn_forward(self, q, kv, cu_seqlens=None, max_seqlen=None,
                           cu_seqlens_k=None, max_seqlen_k=None):
        assert cu_seqlens is None
        return mha.flash_attn_kvpacked_func(q, kv, softmax_scale=self.softmax_scale, causal=True,
                                            window_size=(self.window_size, -1))

    mha.FlashCausalSelfAttention.forward = self_attn_forward
    mha.FlashCausalCrossAttention.forward = cross_attn_forward
