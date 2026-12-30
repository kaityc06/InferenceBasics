# Checks ssd_packed against the reference ssd_chunked run on each sequence separately.
# Run with `python tests/test_ssd_packed.py` from HNetServer/ (or with pytest, if installed).
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mamba2 import ssd_chunked, ssd_packed

H, P, N_STATE = 4, 8, 16
TOL = 1e-9  # float64, so packed and per-sequence results should agree up to round-off

# (name, sequence lengths, chunk size)
CASES = [
    ("single short", [5], 16),
    ("single multi-chunk", [40], 16),
    ("decode-like (all length 1)", [1, 1, 1, 1], 16),
    ("T smaller than chunk, mixed", [3, 13, 7], 16),
    ("starts exactly on chunk boundaries", [16, 16, 5], 16),
    ("spanning multiple chunks", [10, 30, 2, 17, 1], 16),
    ("long-short-long", [50, 1, 33], 16),
    ("real chunk size 256", [300, 120, 90], 256),
    ("8 decode rows, chunk 256", [1] * 8, 256),
    # zero-length sequences (e.g. a prefill slice with no boundary bytes in the dechunk EMA)
    ("empty sequence mid-chunk", [7, 0, 9], 16),
    ("empty sequence on chunk boundary", [16, 0, 5], 16),
    ("empty first sequence", [0, 9, 4], 16),
    ("empty last sequence", [9, 4, 0], 16),
    ("empty last sequence, T fills chunks", [16, 0], 16),
]


def _reference(X, A, B, C, lens, init, chunk_size):
    Ys, finals, o = [], [], 0
    for i, l in enumerate(lens):
        s = slice(o, o + l)
        i0 = None if init is None else init[i:i + 1]
        y, f = ssd_chunked(X[None, s], A[None, s], B[None, s], C[None, s], chunk_size, initial_state=i0)
        Ys.append(y[0])
        finals.append(f[0])
        o += l
    return torch.cat(Ys), torch.stack(finals)


def _check(lens, chunk_size, use_init, seed=0):
    g = torch.Generator().manual_seed(seed)
    T, N = sum(lens), len(lens)
    X = torch.randn(T, H, P, generator=g, dtype=torch.float64)
    A = -torch.rand(T, H, generator=g, dtype=torch.float64) * 0.5
    B = torch.randn(T, H, N_STATE, generator=g, dtype=torch.float64)
    C = torch.randn(T, H, N_STATE, generator=g, dtype=torch.float64)
    init = torch.randn(N, H, P, N_STATE, generator=g, dtype=torch.float64) if use_init else None
    cu = torch.tensor([0] + lens).cumsum(0)

    Y, F = ssd_packed(X, A, B, C, cu, chunk_size, init)
    Yr, Fr = _reference(X, A, B, C, lens, init, chunk_size)
    err_y, err_f = (Y - Yr).abs().max().item(), (F - Fr).abs().max().item()
    assert err_y < TOL and err_f < TOL, f"lens={lens} init={use_init}: errY={err_y:.1e} errF={err_f:.1e}"


def test_ssd_packed_with_initial_states():
    for _, lens, chunk_size in CASES:
        _check(lens, chunk_size, use_init=True)


def test_ssd_packed_without_initial_states():
    for _, lens, chunk_size in CASES:
        _check(lens, chunk_size, use_init=False)


if __name__ == "__main__":
    failed = 0
    for name, lens, chunk_size in CASES:
        for use_init in (True, False):
            try:
                _check(lens, chunk_size, use_init)
                status = "OK  "
            except Exception as e:
                status, failed = f"FAIL {type(e).__name__}: {e}", failed + 1
            print(f"{status[:4]} {name:38s} lens={lens} init={use_init}" + ("" if status == "OK  " else f"\n     {status[5:]}"))
    print(f"\n{2 * len(CASES) - failed}/{2 * len(CASES)} passed")
    sys.exit(1 if failed else 0)
