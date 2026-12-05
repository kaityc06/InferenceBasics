import collections
import queue
import time

from engine import HNetEngine, RequestState

_STOP = object()  # pushed onto the inbox by stop()


class Scheduler:
    def __init__(self, engine: HNetEngine, max_batch_size, max_new_tokens, prefill_budget_bytes, log_every=5.0):
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_new_tokens = max_new_tokens
        self.prefill_budget_bytes = prefill_budget_bytes  # at least one prompt is always admitted, however long
        self.log_every = log_every  # seconds between stats lines, None = no logging

        self.inbox = queue.Queue()           # thread-safe hand-off from submit()
        self.waiting = collections.deque()   # requests received but not yet prefilled, only touched by the scheduler thread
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
        idle = not self.running and not self.waiting
        if block and idle:
            self._maybe_log(force=True)  # flush stats before sleeping, so a short burst still gets logged
        self._drain_inbox(block=block and idle)
        if self.stopping:
            self._fail_waiting("server shutting down")
            if not self.running:
                return False
        self._prefill(self._admit())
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

    # take requests from self.waiting while there's room in the batch and in the prefill budget, first come first serve
    def _admit(self):
        new, used = [], 0
        while self.waiting and len(self.running) + len(new) < self.max_batch_size:
            req = self.waiting[0]
            if req.cancelled:
                self.waiting.popleft()
                self._stats["cancelled"] += 1
                continue
            cost = len(req.prompt_ids)
            if new and used + cost > self.prefill_budget_bytes:
                break
            self.waiting.popleft()
            new.append(req)
            used += cost
        return new

    # prefills one request at a time from self.waiting
    def _prefill(self, new):
        for req in new:
            state = RequestState(req.prompt_ids, self.max_new_tokens)
            try:
                out = self.engine.prefill([state])[0]
            except Exception as e:
                print(f"[scheduler] prefill failed: {e!r}", flush=True)
                req.emit({"error": f"generation failed: {e}"})
                self._stats["errors"] += 1
                continue
            self._stats["prefills"] += 1
            self._stats["prefill_bytes"] += len(req.prompt_ids)
            self._emit(req, state, out)
            if not state.finished:
                self.running.append((req, state))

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
            print(f"[scheduler] running={len(self.running)} waiting={len(self.waiting)} | last {dt:.1f}s: "
                  f"prefills={s['prefills']} ({s['prefill_bytes']} B) steps={s['steps']} (avg {avg_rows:.1f} rows) "
                  f"finished={s['finished']} cancelled={s['cancelled']} errors={s['errors']}", flush=True)
        self._stats = collections.Counter()
        self._last_log = now
