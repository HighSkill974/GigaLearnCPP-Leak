# -*- coding: utf-8 -*-
"""
Minimal metrics receiver that is ASCII-only and safe to import on Python 3.13.

It exposes:
- class MetricsReceiver
- init(project=None, entity=None, run_name=None, mode="online"|"offline"|"disabled")
- get_sender()
- _self_test()

If wandb is not available, it degrades gracefully to a no-op backend.
"""

import os
import threading
import queue
import time

try:
    import wandb  # optional
    _HAS_WANDB = True
except Exception:
    wandb = None
    _HAS_WANDB = False

class _NoOpRun:
    def __init__(self): self.name = "noop"
    def log(self, data): pass
    def finish(self): pass

class MetricsReceiver:
    def __init__(self, project=None, entity=None, run_name=None, mode="online"):
        self._q = queue.Queue(maxsize=10000)
        self._stop = threading.Event()
        self._thread = None
        self._run = None

        # normalize mode
        mode = (mode or "online").lower()
        if mode not in ("online", "offline", "disabled"):
            mode = "online"

        # setup wandb run if possible
        self._use_wandb = _HAS_WANDB and mode != "disabled"
        if self._use_wandb:
            try:
                wandb_settings = {"project": project or "gigalearn", "reinit": True}
                if entity:   wandb_settings["entity"] = entity
                if run_name: wandb_settings["name"] = run_name
                if mode == "offline":
                    os.environ["WANDB_MODE"] = "offline"
                self._run = wandb.init(**wandb_settings)
            except Exception:
                # fallback to noop if wandb init fails
                self._use_wandb = False
                self._run = _NoOpRun()
        else:
            self._run = _NoOpRun()

        self._thread = threading.Thread(target=self._loop, name="metrics-receiver", daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                if isinstance(item, dict):
                    # standard flat dict for wandb.log
                    self._run.log(item)
            except Exception:
                # swallow any backend error to avoid crashing the host
                pass

    def log_dict(self, d):
        # non-blocking put
        try:
            self._q.put_nowait(d)
        except queue.Full:
            # drop silently if queue is full
            pass

    def close(self):
        self._stop.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            if self._run is not None:
                self._run.finish()
        except Exception:
            pass

_g_sender = None

def init(project=None, entity=None, run_name=None, mode=None):
    global _g_sender
    if _g_sender is None:
        _g_sender = MetricsReceiver(project=project, entity=entity, run_name=run_name, mode=mode or "online")
    return _g_sender

def get_sender():
    return _g_sender

def _self_test():
    r = init(project="gigalearn", run_name="self_test", mode=os.environ.get("WANDB_MODE") or "online")
    r.log_dict({"self_test/ok": 1, "ts": time.time()})
    return True
