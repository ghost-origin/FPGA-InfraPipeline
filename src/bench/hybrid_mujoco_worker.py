"""Standalone Zero-Torch hybrid multi-threaded MuJoCo worker with shared read-only MjModel LRU."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import MISSING, asdict, fields
import gc
from multiprocessing.connection import Client
import os
import sys
import threading
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

V5_PATHS = [
    "C:/Users/77665/Desktop/v5_screw_maze_lab/experiment/V5/B/1218_WorkV5_B1_BlindMazeScrewAssembly/src",
    "C:/Users/77665/Desktop/v5_screw_maze_lab",
    "C:/Users/77665/Desktop/v5_screw_maze_lab/src",
]
for _p in reversed(V5_PATHS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

assert "torch" not in sys.modules, "hybrid_mujoco_worker must stay zero-torch!"


class _SharedMjModelCache:
    """Thread-safe bounded LRU caching immutable CoupledMazeScrewScene MjModel objects."""

    def __init__(self, orig_builder, scene_cls, mujoco_mod, max_models: int = 24) -> None:
        self._orig_builder = orig_builder
        self._scene_cls = scene_cls
        self._mujoco = mujoco_mod
        self._max_models = max(1, int(max_models))
        self._req_fields = [
            f.name for f in fields(scene_cls)
            if f.default is MISSING and f.default_factory is MISSING and f.name not in ("cfg", "data")
        ]
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    def trim_to(self, target_entries: int) -> int:
        limit = max(0, int(target_entries))
        evicted = 0
        with self._lock:
            while len(self._cache) > limit:
                self._cache.popitem(last=False)
                self.evictions += 1
                evicted += 1
        if evicted > 0:
            gc.collect()
        return evicted

    def _clone_scene(self, tmpl: Any, q_init: Any, cfg: Any) -> Any:
        data = self._mujoco.MjData(tmpl.model)
        data.qpos[:6] = q_init
        data.ctrl[:6] = q_init
        self._mujoco.mj_forward(tmpl.model, data)
        kwargs = {k: getattr(tmpl, k) for k in self._req_fields}
        kwargs["cfg"] = cfg
        kwargs["data"] = data
        return self._scene_cls(**kwargs)

    def build(self, cfg: Any) -> Any:
        key = tuple(sorted(asdict(cfg).items()))
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                self._cache.move_to_end(key)
                self.hits += 1
                tmpl, q_init = entry
            else:
                self.misses += 1
                tmpl = self._orig_builder(cfg)
                q_init = tmpl.data.qpos[:6].copy()
                self._cache[key] = (tmpl, q_init)
                while len(self._cache) > self._max_models:
                    self._cache.popitem(last=False)
                    self.evictions += 1
        return self._clone_scene(tmpl, q_init, cfg)


def main(argv: list[str]) -> int:
    proc_id = int(argv[1])
    address = str(argv[2])
    authkey = bytes.fromhex(str(argv[3]))
    num_envs = int(argv[4])
    use_cache = bool(int(argv[5]))
    max_models = int(argv[6])
    max_maze_steps = int(argv[7])
    max_screw_steps = int(argv[8])

    import mujoco
    import psutil
    import workv5_b1.env.atomic_maze_screw_env as env_mod
    from workv5_b1.env.atomic_maze_screw_env import BlindMazeScrewAtomicEnv
    from workv5_b1.models.maze_screw_scene import CoupledMazeScrewScene, MazeScrewFixtureConfig

    cache = None
    if use_cache:
        cache = _SharedMjModelCache(
            env_mod.build_coupled_ur5e_maze_screw_scene, CoupledMazeScrewScene, mujoco, max_models=max_models
        )
        env_mod.build_coupled_ur5e_maze_screw_scene = cache.build

    conn = Client(address, authkey=authkey)
    conn.send((
        "hello",
        {"proc_id": proc_id, "pid": os.getpid(), "num_envs": num_envs, "torch_loaded": "torch" in sys.modules},
    ))
    if "torch" in sys.modules:
        conn.close()
        return 2

    envs = [
        BlindMazeScrewAtomicEnv(max_maze_steps=max_maze_steps, max_screw_steps=max_screw_steps, mode="full")
        for _ in range(num_envs)
    ]
    pool = ThreadPoolExecutor(max_workers=num_envs, thread_name_prefix=f"mj_p{proc_id}")
    proc = psutil.Process(os.getpid())

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                conn.send(("closed", True))
                break
            if cmd == "ping":
                conn.send((
                    "pong",
                    {
                        "proc_id": proc_id,
                        "pid": os.getpid(),
                        "torch_loaded": "torch" in sys.modules,
                        "rss_mb": proc.memory_info().rss / (1024.0 * 1024.0),
                        "cache_hits": cache.hits if cache else 0,
                        "cache_misses": cache.misses if cache else 0,
                        "evictions": cache.evictions if cache else 0,
                        "cache_size": cache.size if cache else 0,
                    },
                ))
            elif cmd == "trim_cache":
                evicted = cache.trim_to(int(payload)) if cache else 0
                conn.send((
                    "trimmed",
                    {
                        "evicted": evicted,
                        "cache_size": cache.size if cache else 0,
                        "evictions": cache.evictions if cache else 0,
                        "rss_mb": proc.memory_info().rss / (1024.0 * 1024.0),
                    },
                ))
            elif cmd == "reset_group":
                cfgs_raw, modes = payload
                def _do_reset(idx: int):
                    c = cfgs_raw[idx]
                    cfg = c if isinstance(c, MazeScrewFixtureConfig) else MazeScrewFixtureConfig(**c)
                    m = None if modes is None else modes[idx]
                    return envs[idx].reset(cfg, mode=m)
                out = list(pool.map(_do_reset, range(num_envs)))
                conn.send(("ok", ([o[0] for o in out], [o[1] for o in out])))
            elif cmd == "step_group":
                out = list(pool.map(lambda i: envs[i].step(payload[i]), range(num_envs)))
                conn.send(("ok", ([o[0] for o in out], [float(o[1]) for o in out], [bool(o[2]) for o in out], [o[3] for o in out])))
            else:
                conn.send(("error", f"Unknown cmd {cmd!r}"))
    finally:
        pool.shutdown(wait=True)
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
