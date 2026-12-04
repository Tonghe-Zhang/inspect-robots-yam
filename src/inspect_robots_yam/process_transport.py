"""Run JSON encoding, HTTP, and decoding outside the motor process's GIL."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, shared_memory
from typing import Any

import numpy as np

_session: Any = None


def _post_shared(
    url: str,
    payload: dict[str, Any],
    name: str,
    arrays: list[tuple[str, tuple[int, ...], str, int]],
    timeout: float,
) -> Any:
    """Resolve a stable shared observation and return only the small server response."""
    import json_numpy
    import requests

    global _session
    if _session is None:
        _session = requests.Session()
    shm = shared_memory.SharedMemory(name=name)
    try:
        for key, shape, dtype, offset in arrays:
            payload[key] = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf, offset=offset)
        # The parent never overwrites the buffer until this request completes.
        if url.startswith(("ws://", "wss://")):
            from inspect_robots_yam.streaming_transport import streaming_post

            return streaming_post(url, payload, timeout)
        encoded = json_numpy.dumps(payload)
        response = _session.post(url, data=encoded, timeout=timeout)
        response.raise_for_status()
        return json_numpy.loads(response.content)
    finally:
        for key, *_ in arrays:
            payload.pop(key, None)
        shm.close()


class ProcessTransport:
    """Single-flight HTTP transport with persistent process and shared image storage."""

    def __init__(self) -> None:
        self.pool: ProcessPoolExecutor | None = None
        self.shm: shared_memory.SharedMemory | None = None

    def __call__(self, url: str, payload: Any, timeout: float) -> Any:
        """Copy images once; serialize and perform HTTP in the spawned process."""
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        arrays = [(k, v) for k, v in payload.items() if isinstance(v, np.ndarray)]
        size = max(1, sum(v.nbytes for _, v in arrays))
        if self.shm is None or self.shm.size < size:
            self._release_buffer()
            self.shm = shared_memory.SharedMemory(create=True, size=size)
        descriptors = []
        offset = 0
        for key, value in arrays:
            if value.dtype.hasobject:
                raise ValueError("Object arrays cannot be sent through shared memory")
            target = np.ndarray(value.shape, dtype=value.dtype, buffer=self.shm.buf, offset=offset)
            np.copyto(target, value)
            del target
            descriptors.append((key, value.shape, value.dtype.str, offset))
            offset += value.nbytes
        small = {k: v for k, v in payload.items() if not isinstance(v, np.ndarray)}
        # Do not impose an additional Future timeout: that would allow reset to
        # race a request still running in the child. HTTP itself is bounded.
        return self.pool.submit(
            _post_shared, url, small, self.shm.name, descriptors, timeout
        ).result()

    def _release_buffer(self) -> None:
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()
            self.shm = None

    def close(self) -> None:
        """Finish outstanding work before removing shared storage."""
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        self._release_buffer()
