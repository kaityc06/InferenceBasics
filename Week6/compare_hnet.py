"""Check that the from-scratch H-Net (hnet.py) reproduces the official generate.py greedily.

  bash fetch_hnet_reference.sh hnet_reference      # official code + pinned kernel repos
  python compare_hnet.py --ref-dir hnet_reference [--device cpu|mps|cuda] [--fp32]
  python compare_hnet.py --ref-dir hnet_reference --real-kernels   # CUDA + real kernels

1. bf16 (the dtype generate.py uses): run the reference's own `load_from_pretrained` and
   `generate` with greedy decoding, run hnet.generate, and require identical bytes on
   every prompt. Also teacher-force both models along the reference output and report
   logit differences and whether the chunk boundaries agree byte by byte.
2. fp32 (--fp32): same teacher-forced comparison with both models in fp32, showing the two
   implementations agree to fp32 noise when bf16 rounding is out of the picture.

Reference kernels: by default the official code runs on the plain-PyTorch stand-ins from
hnet_ref_shims.py (any device). With --real-kernels (CUDA only) it uses the installed
mamba_ssm / flash_attn / causal_conv1d instead, i.e. the official model as it normally runs;
flash-attn has no fp32 path, so --fp32 is unavailable there.

Greedy decoding through generate.py: its sampler is softmax(logits / T) -> torch.multinomial.
We patch torch.multinomial to take the argmax and hand generate() fp32 logits (bf16
probabilities can tie when logits don't), so it picks argmax(logits) every step.
"""
import argparse
import contextlib
import importlib.util
import sys
import time
import types
from pathlib import Path

import torch

import hnet_ref_shims


def _load_local_hnet():
    """Import Week6/hnet.py under another name: `hnet` is the official package's name."""
    spec = importlib.util.spec_from_file_location(
        "hnet_local", Path(__file__).resolve().parent / "hnet.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


hnet = _load_local_hnet()

PROMPTS = [
    "The capital of France is",
    "Once upon a time, there was a little",
    "def fibonacci(n):\n",
    "The theory of relativity states that",
    "Ingredients for chocolate chip cookies:\n",
]


@contextlib.contextmanager
def greedy_multinomial():
    orig = torch.multinomial
    torch.multinomial = lambda probs, num_samples, *a, **k: probs.argmax(-1, keepdim=True)
    try:
        yield
    finally:
        torch.multinomial = orig


class FP32Logits:
    """Wraps the reference model so generate() sees fp32 logits; everything else untouched."""

    def __init__(self, m):
        self.m = m

    def parameters(self):
        return self.m.parameters()

    def allocate_inference_cache(self, *a, **k):
        return self.m.allocate_inference_cache(*a, **k)

    def forward(self, *a, **k):
        return types.SimpleNamespace(logits=self.m.forward(*a, **k).logits.float())

    def step(self, *a, **k):
        return types.SimpleNamespace(logits=self.m.step(*a, **k).logits.float())


def ref_greedy(ref_gen, ref_model, prompt, max_tokens):
    with greedy_multinomial():
        toks = ref_gen.generate(FP32Logits(ref_model), prompt, max_tokens=max_tokens,
                                temperature=1.0, top_p=1.0)
        return [int(t) for t in toks]


@torch.inference_mode()
def teacher_forced(ref_model, my_model, ids, n_prompt, dtype):
    """Feed the same bytes to both models (prefill on the prompt, then step one byte at a
    time). Returns per-position logits of each and boundary masks of each."""
    dev = my_model.lm_head.weight.device
    ids_t = torch.tensor([ids], device=dev)
    total = len(ids)
    ref_cache = ref_model.allocate_inference_cache(1, total, dtype=dtype)
    my_cache = my_model.alloc_cache(1, total)

    out = ref_model.forward(ids_t[:, :n_prompt],
                            mask=torch.ones(1, n_prompt, dtype=torch.bool, device=dev),
                            inference_params=ref_cache)
    ref_logits, ref_b = [out.logits[0].float()], [out.bpred_output[0].boundary_mask[0]]
    lg, b = my_model(ids_t[:, :n_prompt], my_cache, return_boundaries=True)
    my_logits, my_b = [lg[0].float()], [b[0]]

    for t in range(n_prompt, total):
        tok = ids_t[:, t:t + 1]
        out = ref_model.step(tok, ref_cache)
        ref_logits.append(out.logits[0].float())
        ref_b.append(out.bpred_output[0].boundary_mask)
        lg, b = my_model.step(tok, my_cache, return_boundaries=True)
        my_logits.append(lg[0].float())
        my_b.append(b)
    return (torch.cat(ref_logits), torch.cat(my_logits),
            torch.cat(ref_b).bool(), torch.cat(my_b).bool())


def report_teacher_forced(ref_model, my_model, prompt, gen, dtype):
    ids = hnet.encode(prompt) + gen
    n_prompt = len(hnet.encode(prompt))
    rl, ml, rb, mb = teacher_forced(ref_model, my_model, ids, n_prompt, dtype)
    diff = (rl - ml).abs()
    scale = rl.abs().max()
    argmax_same = (rl.argmax(-1) == ml.argmax(-1)).float().mean().item()
    print(f"    teacher-forced over {len(ids)} bytes: max|Δlogit| = {diff.max():.4g} "
          f"(max|logit| = {scale:.3g}), mean|Δlogit| = {diff.mean():.3g}, "
          f"argmax agree = {argmax_same:.1%}, boundaries agree = "
          f"{(rb == mb).float().mean().item():.1%} ({int(rb.sum())} chunks)")
    return bool((rb == mb).all()) and argmax_same == 1.0


def compare_params(ref_model, my_model):
    ref_sd, my_sd = ref_model.state_dict(), my_model.state_dict()
    assert ref_sd.keys() == my_sd.keys(), ref_sd.keys() ^ my_sd.keys()
    bad = [k for k in ref_sd if ref_sd[k].dtype != my_sd[k].dtype
           or ref_sd[k].device != my_sd[k].device
           or not torch.equal(ref_sd[k].cpu(), my_sd[k].cpu())]
    assert not bad, f"parameter mismatch: {bad[:5]}"
    print(f"[ok] all {len(ref_sd)} parameters identical to the reference (values and dtypes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True, help="output dir of fetch_hnet_reference.sh")
    ap.add_argument("--ckpt", default=None, help="hnet_1stage_L.pt (downloaded if omitted)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--fp32", action="store_true", help="also run the fp32 teacher-forced check")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--real-kernels", action="store_true",
                    help="use the installed CUDA kernels instead of hnet_ref_shims (CUDA only)")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device(args.device)
    if args.real_kernels:
        assert dev.type == "cuda", "--real-kernels needs --device cuda"
        if args.fp32:
            print("note: --fp32 skipped, flash-attn kernels only support fp16/bf16")
            args.fp32 = False

    if args.ckpt is None:
        from huggingface_hub import hf_hub_download
        args.ckpt = hf_hub_download("cartesia-ai/hnet_1stage_L", "hnet_1stage_L.pt")
    config = f"{args.ref_dir}/hnet/configs/hnet_1stage_L.json"

    if args.real_kernels:
        hnet_ref_shims.add_official_repo(args.ref_dir)
    else:
        hnet_ref_shims.install(args.ref_dir)
    import generate as ref_gen  # the official generate.py

    cfg = hnet.HNetConfig.from_json(config)
    assert cfg == hnet.HNetConfig(), "config differs from the built-in hnet_1stage_L defaults"

    print(f"loading reference (generate.load_from_pretrained) and from-scratch models on {dev}, "
          f"reference kernels: {'real CUDA' if args.real_kernels else 'hnet_ref_shims'} ...")
    # load_from_pretrained picks cuda if available, else cpu (never mps): move it explicitly
    ref_model = ref_gen.load_from_pretrained(args.ckpt, config).to(dev)
    my_model = hnet.load_hnet(args.ckpt, cfg, dtype=torch.bfloat16, device=dev)
    compare_params(ref_model, my_model)

    print(f"\n=== bf16 greedy, max_tokens={args.max_tokens} ===")
    all_ok = True
    gens = []
    for i, prompt in enumerate(PROMPTS):
        t0 = time.time()
        ref_toks = ref_greedy(ref_gen, ref_model, prompt, args.max_tokens)
        t1 = time.time()
        my_toks = hnet.generate(my_model, prompt, args.max_tokens)
        t2 = time.time()
        same = ref_toks == my_toks
        all_ok &= same
        gens.append(ref_toks)
        first_diff = next((j for j, (a, b) in enumerate(zip(ref_toks, my_toks)) if a != b),
                          None if len(ref_toks) == len(my_toks) else min(len(ref_toks), len(my_toks)))
        print(f"\n[{'MATCH' if same else 'DIFF '}] prompt {i}: {prompt!r}  "
              f"({len(ref_toks)} bytes; ref {t1 - t0:.1f}s, ours {t2 - t1:.1f}s)")
        print("    " + repr(bytes(ref_toks).decode("utf-8", errors="replace")))
        if not same:
            print(f"    first divergence at byte {first_diff}; ours: "
                  + repr(bytes(my_toks).decode("utf-8", errors="replace")))
        report_teacher_forced(ref_model, my_model, prompt, ref_toks, torch.bfloat16)

    print(f"\n{'[ok] greedy outputs identical on all' if all_ok else '[FAIL] greedy outputs differ on some of the'} "
          f"{len(PROMPTS)} prompts (bf16)")

    if args.fp32:
        print("\n=== fp32 teacher-forced (both models in fp32, along the bf16 reference outputs) ===")
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
        ref_model.float().load_state_dict(sd)
        ref_model.backbone.dechunk_layer.dtype = torch.float32  # its EMA casts to bf16 by default
        del my_model
        my_model = hnet.load_hnet(args.ckpt, cfg, dtype=torch.float32, device=dev)
        compare_params(ref_model, my_model)
        for i, prompt in enumerate(PROMPTS):
            print(f"  prompt {i}: {prompt!r}")
            report_teacher_forced(ref_model, my_model, prompt, gens[i], torch.float32)

    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
