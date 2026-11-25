"""Bound active model work per API process, without queues or cross-event-loop locks."""

from contextlib import contextmanager
from threading import Lock


class Capacity:
    def __init__(self):
        self._lock = Lock()
        self._active = 0

    @contextmanager
    def reserve(self, maximum: int):
        with self._lock:
            admitted = self._active < maximum
            if admitted:
                self._active += 1
        try:
            yield admitted
        finally:
            if admitted:
                with self._lock:
                    self._active -= 1


generation_capacity = Capacity()
