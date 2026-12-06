"""Run analyses with a hard wall-clock limit.

SymPy's ``solveset``/``limit``/``simplify`` can take unbounded time on adversarial or merely
unlucky input, and a Python thread cannot be interrupted. Verification therefore runs in a
pool of warm worker *processes*; if a task exceeds the deadline, the pool's workers are
killed and the pool is recreated, so a pathological request can never wedge the service.
"""

from __future__ import annotations

import contextlib
import logging
import math
import multiprocessing as mp
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from concurrent.futures.process import BrokenProcessPool

from backend.app.core.analysis import Analysis, analyze, timeout_analysis

logger = logging.getLogger(__name__)


def _warm_up() -> None:
    # Import SymPy and fill parser caches before the first real request.
    analyze("Solve for x: 2x + 1 = 5", "2x = 4 -> x = 2")
    analyze("Find the derivative of x^2", "2x")


class AnalysisRunner:
    def __init__(self, mode: str = "process", workers: int = 2, timeout_s: float = 5.0):
        self.mode = mode
        self.workers = max(1, workers)
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._pool: ProcessPoolExecutor | None = None
        self.restarts = 0

    # -- lifecycle ---------------------------------------------------------
    def _new_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=self.workers, mp_context=mp.get_context("spawn"), initializer=_warm_up
        )

    def start(self) -> None:
        if self.mode != "process":
            return
        with self._lock:
            if self._pool is None:
                self._pool = self._new_pool()
        # Block until a worker is warm so the first request is fast.
        try:
            self._pool.submit(_warm_up).result(timeout=120)
        except Exception as exc:  # pragma: no cover - environment specific
            logger.warning("Worker warm-up failed: %s", exc)

    def shutdown(self) -> None:
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            self._kill(pool)

    @staticmethod
    def _kill(pool: ProcessPoolExecutor) -> None:
        processes = list(getattr(pool, "_processes", {}).values())
        for proc in processes:
            with contextlib.suppress(Exception):
                proc.kill()
        pool.shutdown(wait=False, cancel_futures=True)

    def _restart(self, broken: ProcessPoolExecutor) -> None:
        with self._lock:
            if self._pool is broken:
                logger.warning("Restarting verification workers (timeout or crash).")
                self._kill(broken)
                self._pool = self._new_pool()
                self.restarts += 1

    def _get_pool(self) -> ProcessPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = self._new_pool()
            return self._pool

    # -- execution ---------------------------------------------------------
    def run(self, question: str, answer: str) -> Analysis:
        return self.run_many([(question, answer)])[0]

    def run_many(self, items: list[tuple[str, str]]) -> list[Analysis]:
        if self.mode != "process":
            return [analyze(q, a) for q, a in items]
        pool = self._get_pool()
        try:
            futures: list[Future] = [pool.submit(analyze, q, a) for q, a in items]
        except (BrokenProcessPool, RuntimeError):
            self._restart(pool)
            pool = self._get_pool()
            futures = [pool.submit(analyze, q, a) for q, a in items]
        # Items run `workers` at a time; give every wave a full timeout.
        waves = math.ceil(len(items) / self.workers)
        deadline = time.monotonic() + self.timeout_s * waves
        results: list[Analysis] = []
        timed_out = False
        for (q, a), fut in zip(items, futures, strict=True):
            remaining = max(0.0, deadline - time.monotonic())
            try:
                results.append(fut.result(timeout=remaining))
            except FuturesTimeout:
                timed_out = True
                fut.cancel()
                results.append(timeout_analysis(q, a, self.timeout_s))
            except BrokenProcessPool:
                timed_out = True
                results.append(timeout_analysis(q, a, self.timeout_s, reason="worker crashed"))
        if timed_out:
            self._restart(pool)
        return results
