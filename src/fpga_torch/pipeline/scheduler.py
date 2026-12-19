"""Strictly on-policy inter-iteration deferred reset scheduler and RSS guard."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]


def sample_pool_rss_mib(worker_pids: Sequence[int] = ()) -> float:
    """Sum resident set size in MiB across the main process and worker PIDs."""
    if psutil is None:
        raise RuntimeError(
            "psutil is required for sample_pool_rss_mib(); install fpga-torch[monitor]"
        )
    total_bytes = 0
    try:
        total_bytes += psutil.Process().memory_info().rss
    except psutil.Error:
        pass
    for pid in worker_pids:
        try:
            total_bytes += psutil.Process(int(pid)).memory_info().rss
        except psutil.Error:
            pass
    return float(total_bytes) / (1024.0 * 1024.0)


class DeferredResetScheduler:
    """Overlap next-wave worker resets with the current learner update step.

    Enforces strict on-policy isolation: never mutates the caller's active obs
    buffers and verifies all workers are idle before dispatching resets.
    """

    def __init__(
        self,
        pool: Any,
        *,
        num_workers: int | None = None,
        rss_cap_mib: float | None = None,
        wait_timeout_s: float | None = None,
    ) -> None:
        nw = int(pool.num_workers if num_workers is None else num_workers)
        if nw <= 0:
            raise ValueError(f"num_workers must be > 0, got {nw}")
        self.pool = pool
        self.num_workers = nw
        self.rss_cap_mib = float(rss_cap_mib) if rss_cap_mib is not None else None
        self.wait_timeout_s = float(wait_timeout_s) if wait_timeout_s is not None else None
        self._pending_workers: set[int] = set()
        self.dispatched_waves = 0
        self.collected_waves = 0
        self.peak_rss_mib = 0.0

    @property
    def has_pending(self) -> bool:
        return bool(self._pending_workers)

    @property
    def pending_workers(self) -> tuple[int, ...]:
        return tuple(sorted(self._pending_workers))

    def check_rss(self, *, raise_on_exceed: bool = True) -> float:
        pids = self.pool.worker_pids() if hasattr(self.pool, "worker_pids") else ()
        rss = sample_pool_rss_mib(pids)
        self.peak_rss_mib = max(self.peak_rss_mib, rss)
        if raise_on_exceed and self.rss_cap_mib is not None and rss > self.rss_cap_mib:
            raise MemoryError(
                f"Pool RSS {rss:.2f} MiB exceeded cap {self.rss_cap_mib:.2f} MiB"
            )
        return rss

    def schedule_next_wave(
        self,
        configs: Sequence[Any],
        *,
        worker_states: Sequence[str] | None = None,
        idle_state: str = "idle",
        modes: Sequence[str | None] | None = None,
        swap_streams: Sequence[Any] | None = None,
        reset_kwargs_list: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        if self._pending_workers:
            raise RuntimeError("Previous deferred resets have not been collected yet")
        if len(configs) != self.num_workers:
            raise ValueError(f"Expected {self.num_workers} configs, got {len(configs)}")
        if worker_states is not None:
            if len(worker_states) != self.num_workers:
                raise ValueError(
                    f"Expected {self.num_workers} worker_states, got {len(worker_states)}"
                )
            busy = [i for i, st in enumerate(worker_states) if st != idle_state]
            if busy:
                raise RuntimeError(
                    f"All workers must be idle before deferred reset dispatch; busy={busy}"
                )
        for name, seq in (
            ("modes", modes),
            ("swap_streams", swap_streams),
            ("reset_kwargs_list", reset_kwargs_list),
        ):
            if seq is not None and len(seq) != self.num_workers:
                raise ValueError(f"Expected {self.num_workers} {name}, got {len(seq)}")
        if self.rss_cap_mib is not None:
            self.check_rss(raise_on_exceed=True)
        for w in range(self.num_workers):
            kw: dict[str, Any] = (
                dict(reset_kwargs_list[w]) if reset_kwargs_list is not None else {}
            )
            if modes is not None:
                kw["mode"] = modes[w]
            if swap_streams is not None:
                kw["swap_stream"] = swap_streams[w]
            self.pool.send_reset(w, configs[w], **kw)
        self._pending_workers = set(range(self.num_workers))
        self.dispatched_waves += 1

    def collect_resets(self) -> tuple[list[Any], list[Any]]:
        if not self._pending_workers:
            raise RuntimeError("No pending deferred resets to collect")
        obs_list: list[Any] = [None] * self.num_workers
        info_list: list[Any] = [None] * self.num_workers
        remaining = set(self._pending_workers)
        try:
            while remaining:
                wait_kw: dict[str, Any] = {}
                if self.wait_timeout_s is not None:
                    wait_kw["timeout"] = self.wait_timeout_s
                ready = self.pool.wait_ready(sorted(remaining), **wait_kw)
                if not ready:
                    raise TimeoutError(
                        f"Timed out waiting for deferred resets on workers {sorted(remaining)}"
                    )
                for wi, payload in ready:
                    wi_int = int(wi)
                    if wi_int not in remaining:
                        raise RuntimeError(f"Unexpected worker index {wi_int} in wait_ready")
                    ro, ri = payload
                    obs_list[wi_int] = ro
                    info_list[wi_int] = ri
                    remaining.remove(wi_int)
        finally:
            self._pending_workers = remaining
        self.collected_waves += 1
        if self.rss_cap_mib is not None:
            self.check_rss(raise_on_exceed=True)
        return obs_list, info_list

    def reset_sync(
        self,
        configs: Sequence[Any],
        **kwargs: Any,
    ) -> tuple[list[Any], list[Any]]:
        """Dispatch and immediately collect a reset wave synchronously."""
        self.schedule_next_wave(configs, **kwargs)
        return self.collect_resets()
