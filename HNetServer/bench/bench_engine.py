"""
Benchmark HNetEngine prefill and decode over a grid of batch sizes and prompt lengths (no server/HTTP).

  python3 bench/bench_engine.py                         # default grid on the auto-picked device
  python3 bench/bench_engine.py --batch-sizes 1 4 --prompt-bytes 256 --repeats 5
  python3 bench/bench_engine.py --save-ids before.json  # record greedy outputs...
  python3 bench/bench_engine.py --compare before.json   # ...and check a refactor produces the same bytes
  python3 bench/bench_engine.py --packed-prefill        # prefill each batch in one packed forward pass instead of one request at a time

Decoding is greedy with EOS banned, so every run generates exactly --new-tokens bytes per request and repeats are
comparable. Each config is run --warmup times untimed, then --repeats times; the table shows the median over repeats.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # import the server modules (engine, config, ...) from HNetServer/

import torch

import engine as engine_mod
from bench_prompts import make_prompt
from engine import HNetEngine, RequestState
from hnet import EOS


def pick_device(name):
    if name:
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def make_sync(device):
    if device.startswith("cuda"):
        return torch.cuda.synchronize
    if device == "mps":
        return torch.mps.synchronize
    return lambda: None


def memory_mb(device):
    if device.startswith("cuda"):
        return torch.cuda.memory_allocated() / 2**20
    if device == "mps":
        return torch.mps.current_allocated_memory() / 2**20
    return float("nan")  # not tracked on CPU


def ban_eos():
    # engine.prefill_slice/prefill_batch/step look up engine.sample at call time, so this swaps in a sampler that can't pick EOS
    orig = engine_mod.sample

    def sample_no_eos(logits, temperature=1.0, top_k=None):
        logits = logits.clone()
        logits[:, EOS] = -float("inf")
        return orig(logits, temperature, top_k)
    engine_mod.sample = sample_no_eos


# wraps the main network's decode call to record how many rows it runs on each step
class MainNetworkCounter:
    def __init__(self, model):
        self.mn = model.backbone.main_network
        self.orig = self.mn.step_ragged
        self.rows = []
        self.mn.step_ragged = self._wrapped

    def _wrapped(self, x, *args, **kwargs):
        self.rows.append(x.shape[0])
        return self.orig(x, *args, **kwargs)

    def reset(self):
        self.rows = []


def run_once(eng, prompts, new_tokens, sync, counter, device, packed=False):
    states = [RequestState(eng.encode(p), new_tokens) for p in prompts]
    counter.reset()

    sync()
    t0 = time.perf_counter()
    if packed:
        eng.prefill_batch(states, [s.prompt_remaining for s in states])  # every whole prompt in one packed forward pass
    else:
        for s in states:
            eng.prefill_slice(s, s.prompt_remaining)  # whole prompt as one slice, one request at a time
    sync()
    prefill_s = time.perf_counter() - t0
    peak_mb = memory_mb(device)
    # chunks the main network saw per prompt (caches are freed once a request finishes, so read them now)
    prompt_chunks = [s.cache.main_len for s in states if s.cache is not None]

    step_s = []
    main_calls_per_step = []
    active = [s for s in states if not s.finished]
    while active:
        n_before = len(counter.rows)
        sync()
        t0 = time.perf_counter()
        eng.step(active)
        sync()
        step_s.append(time.perf_counter() - t0)
        main_calls_per_step.append(len(counter.rows) - n_before)
        active = [s for s in active if not s.finished]
        peak_mb = max(peak_mb, memory_mb(device))

    rows = counter.rows
    decode_s = sum(step_s)
    with_main = [t for t, c in zip(step_s, main_calls_per_step) if c]
    without_main = [t for t, c in zip(step_s, main_calls_per_step) if not c]
    return dict(
        prefill_ms=1000 * prefill_s,
        prefill_bytes_per_s=sum(len(s.prompt_ids) for s in states) / prefill_s,
        steps=len(step_s),
        step_ms_mean=1000 * decode_s / len(step_s),
        step_ms_median=1000 * statistics.median(step_s),
        step_ms_p90=1000 * sorted(step_s)[int(0.9 * (len(step_s) - 1))],
        # median step time split by whether the main network ran (nan if no step of that kind)
        step_ms_with_main=1000 * statistics.median(with_main) if with_main else float("nan"),
        step_ms_without_main=1000 * statistics.median(without_main) if without_main else float("nan"),
        decode_bytes_per_s=len(states) * len(step_s) / decode_s,
        main_run_frac=sum(1 for c in main_calls_per_step if c) / len(step_s),
        main_rows_mean=statistics.mean(rows) if rows else 0.0,
        main_single_row_frac=sum(1 for r in rows if r == 1) / len(rows) if rows else 0.0,
        prompt_chunks_max=max(prompt_chunks, default=0),
        bytes_per_chunk=sum(len(s.prompt_ids) for s in states) / max(1, sum(prompt_chunks)),
        peak_mb=peak_mb,
    ), [s.output_ids for s in states]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--prompt-bytes", type=int, nargs="+", default=[64, 1024, 4096])
    p.add_argument("--ragged", action="store_true",
                   help="vary prompt lengths within a batch (row i gets (i+1)/B of --prompt-bytes) instead of all equal")
    p.add_argument("--packed-prefill", action="store_true",
                   help="prefill the whole batch with one engine.prefill_batch call instead of prefill_slice per request")
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--json", help="write every run's raw metrics to this file")
    p.add_argument("--save-ids", help="write the generated byte ids of each config to this file")
    p.add_argument("--compare", help="check generated byte ids against a file written by --save-ids")
    args = p.parse_args()

    device = pick_device(args.device)
    sync = make_sync(device)
    print(f"[bench] device={device} dtype={args.dtype} new_tokens={args.new_tokens} "
          f"repeats={args.repeats} warmup={args.warmup} ragged={args.ragged} packed_prefill={args.packed_prefill}", flush=True)
    eng = HNetEngine(device, dtype=args.dtype, temperature=0)
    ban_eos()
    counter = MainNetworkCounter(eng.model)
    expected = json.load(open(args.compare)) if args.compare else None

    results, ids_out, mismatches = [], {}, {}
    for P in args.prompt_bytes:
        for B in args.batch_sizes:
            lengths = [max(1, P * (i + 1) // B) for i in range(B)] if args.ragged else [P] * B
            prompts = [make_prompt(n, i) for i, n in enumerate(lengths)]
            key = f"B={B} P={P}{' ragged' if args.ragged else ''}"

            for _ in range(args.warmup):
                run_once(eng, prompts, args.new_tokens, sync, counter, device, args.packed_prefill)
            runs = []
            for _ in range(args.repeats):
                m, ids = run_once(eng, prompts, args.new_tokens, sync, counter, device, args.packed_prefill)
                runs.append(m)
            # greedy decoding is deterministic, so the last repeat's ids stand for the config
            # (keys don't mention --packed-prefill, so a packed run can be compared against a sequential one)
            ids_out[key] = ids
            if expected is not None and key in expected and expected[key] != ids:
                # earliest generated byte where any row diverges: late divergence is usually a near-tie flipped by
                # round-off, divergence at byte 0 in most rows points to a real bug
                mismatches[key] = min(next((j for j, (a, b) in enumerate(zip(ra, rb)) if a != b), min(len(ra), len(rb)))
                                      for ra, rb in zip(expected[key], ids) if ra != rb)

            med = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
            spread = (min(r["step_ms_mean"] for r in runs), max(r["step_ms_mean"] for r in runs))
            results.append(dict(config=key, B=B, prompt_bytes=P, lengths=lengths, median=med, runs=runs))
            print(f"{key:<22} prefill {med['prefill_ms']:8.1f} ms ({med['prefill_bytes_per_s']:7.0f} B/s) | "
                  f"decode {med['step_ms_mean']:6.1f} ms/step [{spread[0]:.1f}-{spread[1]:.1f}] "
                  f"p90 {med['step_ms_p90']:6.1f}, with/without main {med['step_ms_with_main']:5.1f}/"
                  f"{med['step_ms_without_main']:4.1f} | {med['decode_bytes_per_s']:6.0f} B/s | "
                  f"main runs {100 * med['main_run_frac']:5.1f}% of steps, "
                  f"{med['main_rows_mean']:.2f} rows/run, 1-row {100 * med['main_single_row_frac']:5.1f}% | "
                  f"prompt {med['prompt_chunks_max']:.0f} chunks max, {med['bytes_per_chunk']:.1f} B/chunk | "
                  f"mem {med['peak_mb']:.0f} MB", flush=True)

    if args.json:
        json.dump(dict(device=device, dtype=args.dtype, new_tokens=args.new_tokens, packed_prefill=args.packed_prefill,
                       results=results),
                  open(args.json, "w"), indent=1)
    if args.save_ids:
        json.dump(ids_out, open(args.save_ids, "w"))
    if expected is not None:
        missing = [k for k in ids_out if k not in expected]
        print(f"[bench] compare: {len(ids_out) - len(mismatches) - len(missing)} match, "
              f"{len(mismatches)} differ, {len(missing)} not in {args.compare}")
        for k, j in mismatches.items():
            print(f"[bench]   {k}: first differs at generated byte {j}")


if __name__ == "__main__":
    main()
