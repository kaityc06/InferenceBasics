import collections
import queue
import time

from engine import HNetEngine, RequestState

_STOP = object()  # pushed onto the inbox by stop()


class Scheduler:
    def __init__(self, engine: HNetEngine, max_batch_size, max_new_tokens, prefill_chunk_bytes, log_every=5.0):
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_new_tokens = max_new_tokens
        self.prefill_chunk_bytes = prefill_chunk_bytes  # most prompt bytes prefilled per iteration, summed over every request in the packed call; longer prompts are split across iterations
        self.log_every = log_every  # seconds between stats lines, None = no logging

        self.inbox = queue.Queue()           # thread-safe hand-off from submit()
        self.waiting = collections.deque()   # requests received but not yet started prefilling, only touched by the scheduler thread
        self.prefilling = []                 # (request, RequestState) pairs whose prompts are partly prefilled, in admission order
        self.running = []                    # (request, RequestState) pairs currently being decoded
        self.stopping = False
        self._stats = collections.Counter()
        self._last_log = time.monotonic()

    # thread-safe since self.inbox is queue.Queue(), called from the server's event loop
    def submit(self, req):
        self.inbox.put(req)

    # thread-safe
    # stop admitting, fail waiting requests, finish running ones, then run() returns
    def stop(self):
        self.inbox.put(_STOP)

    def run(self):
        # continuously run iterations
        while self.iterate(block=True):
            pass

    # runs one scheduler iteration
    # block=True sleeps until a request arrives when there's nothing to do
    # returns False once stop() was called and every running request has finished
    def iterate(self, block=False) -> bool:
        idle = not self.running and not self.waiting and not self.prefilling
        if block and idle:
            self._maybe_log(force=True)  # flush stats before sleeping, so a short burst still gets logged
        self._drain_inbox(block=block and idle)
        if self.stopping:
            self._fail_waiting("server shutting down")  # a partly prefilled prompt is finished like a running request
            if not self.running and not self.prefilling:
                return False
        self._prefill()
        self._decode()
        self._maybe_log()
        return True

    # moves requests from self.inbox to self.waiting (where _admit will consider them)
    def _drain_inbox(self, block):
        while True:
            try:
                req = self.inbox.get(block=block)
            except queue.Empty:
                return
            block = False  # only wait for the first one
            if req is _STOP:
                self.stopping = True
            else:
                self.waiting.append(req)

    # if there's room in the batch, pops the oldest request from self.waiting and appends it to self.prefilling
    def _admit(self):
        while self.waiting and len(self.running) + len(self.prefilling) < self.max_batch_size:
            req = self.waiting.popleft()
            if req.cancelled:
                self._stats["cancelled"] += 1
                continue
            self.prefilling.append((req, RequestState(req.prompt_ids, self.max_new_tokens)))
            return True
        return False

    # prefills up to prefill_chunk_bytes prompt bytes in total, processes the prompts already in self.prefilling first but admits new ones while budget is left
    # one request -> engine.prefill_slice (faster at batch 1), several -> engine.prefill_batch (one packed forward pass)
    # finished prompts join self.running
    def _prefill(self):
        still = []
        for req, state in self.prefilling:
            if req.cancelled:
                state.cache = None  # free the request's cache
                self._stats["cancelled"] += 1
            else:
                still.append((req, state))
        self.prefilling = still

        budget, rnd = self.prefill_chunk_bytes, []  # rnd: list of (req, state, n) prefilled in this call
        for req, state in self.prefilling:
            if budget <= 0:
                break
            n = min(budget, state.prompt_remaining)
            rnd.append((req, state, n))
            budget -= n
        while budget > 0 and self._admit():
            req, state = self.prefilling[-1]
            n = min(budget, state.prompt_remaining)
            rnd.append((req, state, n))
            budget -= n
        if not rnd:
            return

        try:
            if len(rnd) == 1:
                _, state, n = rnd[0]
                results = [self.engine.prefill_slice(state, n)]
            else:
                results = self.engine.prefill_batch([s for _, s, _ in rnd], [n for _, _, n in rnd])
        except Exception as e:
            # one packed call can't tell which request caused the failure, so every request in it fails
            print(f"[scheduler] prefill failed: {e!r}", flush=True)
            failed = {id(s) for _, s, _ in rnd}
            for req, state, _ in rnd:
                req.emit({"error": f"generation failed: {e}"})
                state.cache = None
            self.prefilling = [(r, s) for r, s in self.prefilling if id(s) not in failed]
            self._stats["errors"] += len(rnd)
            return

        self._stats["prefill_calls"] += 1
        self._stats["prefill_slices"] += len(rnd)
        self._stats["prefill_bytes"] += sum(n for _, _, n in rnd)
        finished = set()
        for (req, state, _), (done, out) in zip(rnd, results):
            if not done:
                continue  # the rest of this prompt waits for the next iteration
            finished.add(id(state))
            self._stats["prefills"] += 1
            self._emit(req, state, out)
            if not state.finished:
                self.running.append((req, state))
        self.prefilling = [(r, s) for r, s in self.prefilling if id(s) not in finished]

    # decode requests in self.running altogether
    def _decode(self):
        still = []
        for req, state in self.running:
            if req.cancelled:
                state.cache = None  # free the request's cache 
                self._stats["cancelled"] += 1
            else:
                still.append((req, state))
        self.running = still
        if not self.running:
            return

        try:
            outs = self.engine.step([s for _, s in self.running])
        except Exception as e:
            # one batched step can't tell which request caused the failure, so all of them fail
            print(f"[scheduler] decode step failed: {e!r}", flush=True)
            for req, state in self.running:
                req.emit({"error": f"generation failed: {e}"})
                state.cache = None
            self._stats["errors"] += len(self.running)
            self.running = []
            return

        self._stats["steps"] += 1
        self._stats["step_rows"] += len(self.running)
        for (req, state), out in zip(self.running, outs):
            self._emit(req, state, out)
        self.running = [(r, s) for r, s in self.running if not s.finished]

    # sends the generated byte back to client (or {"done": True} if EOS is reached)
    def _emit(self, req, state, out):
        if out is not None:  # None means the request sampled EOS, which isn't sent
            req.emit({"token_id": out.token_id, "text": out.text})
        if state.finished:  # reached EOS or max_new_tokens
            req.emit({"done": True, "num_tokens": len(state.output_ids)})
            self._stats["finished"] += 1

    def _fail_waiting(self, message):
        while self.waiting:
            req = self.waiting.popleft()
            if not req.cancelled:
                req.emit({"error": message})

    def _maybe_log(self, force=False):
        if self.log_every is None:
            return
        now = time.monotonic()
        if not force and now - self._last_log < self.log_every:
            return
        s, dt = self._stats, now - self._last_log
        if s:
            avg_rows = s["step_rows"] / s["steps"] if s["steps"] else 0.0
            avg_prefill_rows = s["prefill_slices"] / s["prefill_calls"] if s["prefill_calls"] else 0.0
            print(f"[scheduler] running={len(self.running)} prefilling={len(self.prefilling)} "
                  f"waiting={len(self.waiting)} | last {dt:.1f}s: "
                  f"prefills={s['prefills']} ({s['prefill_bytes']} B in {s['prefill_slices']} slices, "
                  f"{s['prefill_calls']} calls, avg {avg_prefill_rows:.1f} rows) "
                  f"steps={s['steps']} (avg {avg_rows:.1f} rows) "
                  f"finished={s['finished']} cancelled={s['cancelled']} errors={s['errors']}", flush=True)
        self._stats = collections.Counter()
        self._last_log = now
