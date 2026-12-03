"""Inclusive host and current CUDA-stream timings for the bounded infrastructure benchmark."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter

import numpy as np
import torch

samples = None
activity = None
phase = ContextVar("timing_phase", default="rollout")


def start(activity_so=None):
    global samples, activity
    if activity_so:
        import ctypes

        activity = ctypes.CDLL(str(activity_so))
        activity.activity_clock.restype = ctypes.c_uint64
        activity.active_ms.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64]
        activity.active_ms.restype = ctypes.c_double
        err = activity.activity_start()
        if err:
            raise RuntimeError(f"CUPTI activation error {err}")
    samples = defaultdict(list)


@contextmanager
def _record(name):
    part = phase.get()
    token = phase.set(name) if name in ("prefix", "tbptt") else None
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    tick = perf_counter()
    t0 = activity.activity_clock() if activity else 0
    try:
        yield
    finally:
        end.record()
        if token is not None:
            phase.reset(token)
        if name in ("encoder", "decoder", "two_refinements"):
            name = part + "/" + name
        samples[name].append(
            (perf_counter() - tick, begin, end, t0, activity.activity_clock() if activity else 0)
        )


def region(name):
    return nullcontext() if samples is None else _record(name)


def report():
    global samples, activity
    tick = perf_counter()
    torch.cuda.synchronize()
    drain = perf_counter() - tick

    def stats(ms):
        return dict(p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)), total_s=sum(ms) / 1000)

    if activity and activity.activity_finish():
        raise RuntimeError("Incomplete CUPTI records")
    stages = {}
    for k, v in samples.items():
        stages[k] = dict(
            n=len(v),
            wall=stats([w * 1000 for w, *_ in v]),
            cuda_span=stats([a.elapsed_time(b) for _, a, b, _, _ in v]),
        )
        if activity:
            for i, key in enumerate(("cuda_kernel", "cuda_copy", "host_sync")):
                stages[k][key] = stats([activity.active_ms(i, a, b) for *_, a, b in v])
    samples = activity = None
    return dict(final_sync_s=drain, stages=stages)


class ExclusiveWall:
    """One host-thread clock. Shared work is apportioned across participating slots."""

    def __init__(self):
        self.totals = defaultdict(float)
        self.names = ("other",)
        self.tick = perf_counter()

    def use(self, names):
        end = perf_counter()
        share = (end - self.tick) / len(self.names)
        for name in self.names:
            self.totals[name] += share
        self.tick = end
        self.names = (names,) if isinstance(names, str) else names
