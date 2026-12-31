# Checks HNetLM.forward_packed (packed prefill over several requests) against HNetLM.forward run on each request separately,
# over multi-round chunked-prefill scenarios that mix fresh and continuing requests. Compares each slice's last-byte logits,
# every cache field afterwards (main_len, last_h, last_value, KV cache, encoder / decoder Mamba states), and one batched
# decode step from both sets of caches.
# Run with `python tests/test_hnet_packed.py` from HNetServer/ (or with pytest, if installed).
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hnet import BOS, HNetConfig, HNetLM
from mamba2 import Mamba2Config

# a small random-weight H-Net: 2 encoder / 2 main / 2 decoder layers, SSD chunk size 16 so sequences span several chunks
CFG = HNetConfig(vocab_size=256, d_model=(32, 48), n_encoder=2, n_main=2, n_decoder=2, d_intermediate=64,
                 num_heads=4, rotary_dim=8,
                 ssm=Mamba2Config(d_model=32, d_state=8, d_conv=4, expand=2, headdim=8, chunk_size=16))

# the model does its math in fp32 (.float()) whatever the parameter dtype, and the packed paths sum in a different order,
# so results agree up to fp32 round-off. A real bug shows up as an O(1) error (or a main_len mismatch).
TOL = 1e-5

# (name, prompt lengths, rounds); each round is one forward_packed call over [(request, bytes in its next slice), ...]
SCENARIOS = [
    ("one request, whole prompt", [20], [[(0, 20)]]),
    ("three fresh requests, whole prompts", [20, 7, 33], [[(0, 20), (1, 7), (2, 33)]]),
    ("chunked prefill, fresh and continuing mixed", [20, 7, 33],
     [[(0, 12), (1, 7), (2, 5)], [(0, 8), (2, 20)], [(2, 8)]]),
    ("short slices (some produce no chunks)", [10, 10, 10],
     [[(0, 4), (1, 1), (2, 2)], [(0, 1), (1, 1), (2, 1)], [(0, 1), (1, 3), (2, 1)], [(0, 1), (1, 1), (2, 1)],
      [(0, 3), (1, 4), (2, 5)]]),
    ("long slices spanning several SSD chunks", [70, 45], [[(0, 40), (1, 45)], [(0, 30)]]),
]


def _rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-12)).item()


def _model(seed=0):
    torch.manual_seed(seed)
    model = HNetLM(CFG).double()
    with torch.no_grad():
        for stack in (model.backbone.encoder, model.backbone.decoder):
            for layer in stack.layers:  # dt_bias, A_log and D are torch.empty until a checkpoint is loaded
                layer.mixer.dt_bias.normal_(0, 0.5)
                layer.mixer.A_log.uniform_(-1, 1)
                layer.mixer.D.normal_()
        model.backbone.main_network.pad_dimension.normal_()
    model.backbone.residual_proj.float()  # load_hnet keeps the residual projection in fp32, and _residual relies on that
    return model.eval()


def _run(prompt_lens, rounds, seed=0):
    model, g = _model(seed), torch.Generator().manual_seed(seed)
    prompts = [[BOS] + torch.randint(0, BOS, (l - 1,), generator=g).tolist() for l in prompt_lens]
    max_len = max(prompt_lens) + 8
    packed = [model.alloc_cache(1, max_len) for _ in prompts]
    ref = [model.alloc_cache(1, max_len) for _ in prompts]
    pos = [0] * len(prompts)
    errs, empty_slices = {}, 0

    with torch.no_grad():
        for k, rnd in enumerate(rounds):
            slices = [prompts[r][pos[r]:pos[r] + n] for r, n in rnd]
            chunks_before = [packed[r].main_len for r, _ in rnd]
            logits = model.forward_packed(torch.tensor(sum(slices, [])), [packed[r] for r, _ in rnd], [n for _, n in rnd])
            for j, ((r, n), ids) in enumerate(zip(rnd, slices)):
                ref_logits = model(torch.tensor([ids]), ref[r])[0, -1]
                errs[f"round{k}.req{r}.logits"] = _rel_err(logits[j], ref_logits)
                empty_slices += packed[r].main_len == chunks_before[j]
                pos[r] += n

        for r, (cp, cr) in enumerate(zip(packed, ref)):
            assert cp.main_len == cr.main_len, f"req{r}: main_len {cp.main_len} != {cr.main_len} (different boundaries)"
            L = cr.main_len
            errs[f"req{r}.last_h"] = _rel_err(cp.last_h, cr.last_h)
            errs[f"req{r}.last_value"] = _rel_err(cp.last_value, cr.last_value)
            errs[f"req{r}.kv"] = max(_rel_err(cp.main.k[:, :, :L], cr.main.k[:, :, :L]),
                                     _rel_err(cp.main.v[:, :, :L], cr.main.v[:, :, :L]))
            for name in ("encoder", "decoder"):
                for layer, (a, b) in enumerate(zip(getattr(cp, name), getattr(cr, name))):
                    errs[f"req{r}.{name}{layer}"] = max(_rel_err(a.conv_state, b.conv_state), _rel_err(a.ssm_state, b.ssm_state))

        # the packed caches have to work for decode too: one batched decode step from both
        tok = torch.randint(0, BOS, (len(prompts), 1), generator=g)
        errs["decode.logits"] = _rel_err(model.step_batched(tok, packed), model.step_batched(tok, ref))

    bad = {k: v for k, v in errs.items() if not v < TOL}
    assert not bad, " ".join(f"{k}={v:.1e}" for k, v in bad.items())
    return max(errs.values()), empty_slices


def test_forward_packed():
    for _, prompt_lens, rounds in SCENARIOS:
        _run(prompt_lens, rounds)


if __name__ == "__main__":
    failed = 0
    for name, prompt_lens, rounds in SCENARIOS:
        try:
            worst, empty = _run(prompt_lens, rounds)
            print(f"OK   {name:44s} max rel err={worst:.1e}, slices with no chunks={empty}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name:44s}\n     {type(e).__name__}: {e}")
    print(f"\n{len(SCENARIOS) - failed}/{len(SCENARIOS)} passed")
    sys.exit(1 if failed else 0)
