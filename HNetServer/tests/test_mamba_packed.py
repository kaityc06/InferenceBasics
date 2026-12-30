# Checks Mamba2Block.forward_packed (packed conv + packed SSD) against Mamba2Block.forward run on each sequence separately,
# comparing the outputs and both cache states (conv_state, ssm_state).
# Run with `python tests/test_mamba_packed.py` from HNetServer/ (or with pytest, if installed).
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mamba2 import InferenceCache, Mamba2Block, Mamba2Config, causal_conv1d_packed
from hnet import MambaStack, _stack_mamba, _unstack_mamba

# Mamba2Block does its math in fp32 (.float()) whatever the input dtype, and the packed SSD sums in a different order than
# ssd_chunked, so results agree up to fp32 round-off (~1e-7 relative). A real bug shows up as an O(1) error.
TOL = 1e-5


def _rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-12)).item()
CFG = Mamba2Config(d_model=32, d_state=8, d_conv=4, expand=2, headdim=8, chunk_size=16)

# (name, sequence lengths)
CASES = [
    ("single short", [5]),
    ("single multi-chunk", [40]),
    ("decode-like (all length 1)", [1, 1, 1, 1]),
    ("shorter than d_conv", [1, 2, 3]),
    ("mixed, T smaller than chunk", [3, 13, 7]),
    ("starts exactly on chunk boundaries", [16, 16, 5]),
    ("spanning multiple chunks", [10, 30, 2, 17, 1]),
    ("empty sequence mid-batch", [7, 0, 9]),
    ("empty first sequence", [0, 9, 4]),
    ("empty last sequence", [9, 4, 0]),
]


def _init_mixer(block):
    with torch.no_grad():  # dt_bias, A_log and D are torch.empty until a checkpoint is loaded
        block.dt_bias.normal_(0, 0.5)
        block.A_log.uniform_(-1, 1)
        block.D.normal_()
        block.conv1d.bias.normal_(0, 0.1)


def _block(seed=0):
    torch.manual_seed(seed)
    block = Mamba2Block(CFG).double()
    _init_mixer(block)
    return block


def _stack(seed=0, n_layers=3):
    torch.manual_seed(seed)
    stack = MambaStack(CFG, n_layers).double()
    for layer in stack.layers:
        _init_mixer(layer.mixer)
    return stack


def _states(N, fresh, g):
    conv_dim = CFG.d_inner + 2 * CFG.ngroups * CFG.d_state
    cache = InferenceCache.alloc(N, CFG, dtype=torch.float64)
    if not fresh:  # continuing a prefill: random leftover conv inputs and SSM state
        cache.conv_state.copy_(torch.randn(N, conv_dim, CFG.d_conv, generator=g, dtype=torch.float64))
        cache.ssm_state.copy_(torch.randn(N, CFG.nheads, CFG.headdim, CFG.d_state, generator=g, dtype=torch.float64))
    return cache


def _check_block(lens, fresh, seed=0):
    block, g = _block(seed), torch.Generator().manual_seed(seed)
    T, N = sum(lens), len(lens)
    u = torch.randn(T, CFG.d_model, generator=g, dtype=torch.float64)
    cu = torch.tensor([0] + lens).cumsum(0)
    cache = _states(N, fresh, g)
    ref_conv, ref_ssm = cache.conv_state.clone(), cache.ssm_state.clone()

    with torch.no_grad():
        out = block.forward_packed(u, cache, cu)

        # reference: run each sequence through the per-sequence forward with its own batch-1 cache
        ref_out, o = [], 0
        for i, l in enumerate(lens):
            if l == 0:  # nothing to run, the cache must stay unchanged
                continue
            c = InferenceCache(ref_conv[i:i + 1].clone(), ref_ssm[i:i + 1].clone())
            ref_out.append(block(u[None, o:o + l], c)[0])
            ref_conv[i:i + 1], ref_ssm[i:i + 1] = c.conv_state, c.ssm_state
            o += l
        ref_out = torch.cat(ref_out)

    errs = {"out": _rel_err(out, ref_out),
            "conv_state": _rel_err(cache.conv_state, ref_conv),
            "ssm_state": _rel_err(cache.ssm_state, ref_ssm)}
    assert all(e < TOL for e in errs.values()), f"lens={lens} fresh={fresh}: " + " ".join(f"{k}={v:.1e}" for k, v in errs.items())


def _check_conv(lens, seed=0):
    # the conv alone against F.conv1d on [conv_state, x] per sequence (mirrors Mamba2Block.forward's cache path)
    block, g = _block(seed), torch.Generator().manual_seed(seed)
    D, K = block.conv_dim, CFG.d_conv
    T, N = sum(lens), len(lens)
    x = torch.randn(T, D, generator=g, dtype=torch.float64)
    state = torch.randn(N, D, K, generator=g, dtype=torch.float64)
    cu = torch.tensor([0] + lens).cumsum(0)
    w, b = block.conv1d.weight.detach(), block.conv1d.bias.detach()

    out, new_state = causal_conv1d_packed(x, state, cu, w, b)
    for i, l in enumerate(lens):
        xt = torch.cat([state[i], x[cu[i]:cu[i + 1]].T], dim=-1)  # (D, K + l)
        assert torch.equal(new_state[i], xt[:, -K:]), f"conv state, lens={lens} seq={i}"  # a pure copy, so exact
        if l:  # fp32 conv, the same way Mamba2Block.forward does it
            ref = torch.nn.functional.conv1d(xt[None, :, 1:].float(), w.float(), b.float(), groups=D)[0].T
            err = _rel_err(out[cu[i]:cu[i + 1]], ref)
            assert err < TOL, f"conv out, lens={lens} seq={i}: err={err:.1e}"


def _check_stack(lens, fresh, seed=0):
    # MambaStack.forward_packed through the same stack / unstack round trip the backbone uses, against
    # MambaStack.forward on each sequence with its own batch-1 caches (how the engine stores each request's cache)
    stack, g = _stack(seed), torch.Generator().manual_seed(seed)
    T = sum(lens)
    x = torch.randn(T, CFG.d_model, generator=g, dtype=torch.float64)
    cu = torch.tensor([0] + lens).cumsum(0)

    seq_caches = [stack.alloc_cache(1, None, torch.float64) for _ in lens]  # [sequence][layer]
    if not fresh:
        for caches in seq_caches:
            for c in caches:
                c.conv_state.copy_(torch.randn(c.conv_state.shape, generator=g, dtype=torch.float64))
                c.ssm_state.copy_(torch.randn(c.ssm_state.shape, generator=g, dtype=torch.float64))
    ref_caches = [[InferenceCache(c.conv_state.clone(), c.ssm_state.clone()) for c in caches] for caches in seq_caches]

    with torch.no_grad():
        stacked = _stack_mamba(seq_caches)
        out = stack.forward_packed(x, stacked, cu)
        _unstack_mamba(stacked, seq_caches)

        ref_out, o = [], 0
        for l, caches in zip(lens, ref_caches):
            if l:
                ref_out.append(stack(x[None, o:o + l], caches)[0])
            o += l
        ref_out = torch.cat(ref_out)

    errs = {"out": _rel_err(out, ref_out)}
    for i, (got, ref) in enumerate(zip(seq_caches, ref_caches)):
        for layer, (cg, cr) in enumerate(zip(got, ref)):
            errs[f"seq{i}.layer{layer}.conv"] = _rel_err(cg.conv_state, cr.conv_state)
            errs[f"seq{i}.layer{layer}.ssm"] = _rel_err(cg.ssm_state, cr.ssm_state)
    bad = {k: v for k, v in errs.items() if not v < TOL}
    assert not bad, f"lens={lens} fresh={fresh}: " + " ".join(f"{k}={v:.1e}" for k, v in bad.items())


def test_conv_packed():
    for _, lens in CASES:
        _check_conv(lens)


def test_forward_packed_fresh():
    for _, lens in CASES:
        _check_block(lens, fresh=True)


def test_forward_packed_continuing():
    for _, lens in CASES:
        _check_block(lens, fresh=False)


def test_stack_packed_fresh():
    for _, lens in CASES:
        _check_stack(lens, fresh=True)


def test_stack_packed_continuing():
    for _, lens in CASES:
        _check_stack(lens, fresh=False)


if __name__ == "__main__":
    checks = [("conv", lambda lens: _check_conv(lens)),
              ("block fresh", lambda lens: _check_block(lens, fresh=True)),
              ("block continuing", lambda lens: _check_block(lens, fresh=False)),
              ("stack fresh", lambda lens: _check_stack(lens, fresh=True)),
              ("stack continuing", lambda lens: _check_stack(lens, fresh=False))]
    total = failed = 0
    for name, lens in CASES:
        for label, fn in checks:
            total += 1
            try:
                fn(lens)
                print(f"OK   {label:17s} {name:36s} lens={lens}")
            except Exception as e:
                failed += 1
                print(f"FAIL {label:17s} {name:36s} lens={lens}\n     {type(e).__name__}: {e}")
    print(f"\n{total - failed}/{total} passed")
    sys.exit(1 if failed else 0)
