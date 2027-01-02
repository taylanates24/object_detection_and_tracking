"""Threads that read ahead and write behind, so a video is coded beside the program.

    decode  --- queue --->  program  --- queue --->  encode

A queue holds a few frames at most, so a slow step holds up the ones before it and no
frame is lost. OpenCV lets other threads run while it decodes and encodes.
"""

import queue
import threading
from collections.abc import Callable, Iterator
from contextlib import suppress
from typing import Any

# seconds after which a thread that waits looks whether it is to end
PAUSE = 0.05
_END = object()  # follows the last item


class _Failed:
    """Follows the items that were made before an error."""

    def __init__(self, error: BaseException) -> None:
        self.error = error


class ReadAhead:
    """Makes the items of an iterator in a thread, a few before they are asked for."""

    def __init__(self, task: str, depth: int) -> None:
        """Start nothing yet.

        Args:
            task: What the thread does, for the message of an error.
            depth: The most items that wait to be asked for.
        """
        self._task = task
        self._items: queue.Queue[Any] = queue.Queue(depth)
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None

    def run[Item](self, items: Iterator[Item]) -> Iterator[Item]:
        """Yield the items in their order, from the thread that makes them.

        An error in making one is raised after the items before it.
        """
        self._thread = threading.Thread(target=self._make, args=(items,))
        self._thread.start()
        while (item := self._items.get()) is not _END:
            if isinstance(item, _Failed):
                raise RuntimeError(f"{self._task} failed") from item.error
            yield item

    def close(self) -> None:
        """End the thread; the items that nobody asked for are dropped."""
        self._closing.set()
        if self._thread:
            self._thread.join()

    def _make(self, items: Iterator[Any]) -> None:
        try:
            for item in items:
                if not self._put(item):
                    return
            self._put(_END)
        except BaseException as error:  # also one that would only end the thread
            self._put(_Failed(error))

    def _put(self, item: object) -> bool:
        """Wait for room for an item; False if the thread is to end instead."""
        while not self._closing.is_set():
            with suppress(queue.Full):
                self._items.put(item, timeout=PAUSE)
                return True
        return False


class WriteBehind[Item]:
    """Writes items in a thread, in their order."""

    def __init__(
        self,
        task: str,
        depth: int,
        write: Callable[[Item], object],
        finish: Callable[[], object],
    ) -> None:
        """Start the thread.

        Args:
            task: What the thread does, for the message of an error.
            depth: The most items that wait to be written.
            write: Writes one item.
            finish: Called in the thread after the last item, also after an error.
        """
        self._task = task
        self._items: queue.Queue[Item] = queue.Queue(depth)
        self._closing = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._work, args=(write, finish))
        self._thread.start()

    def put(self, item: Item) -> None:
        """Take the next item; wait while `depth` items wait to be written.

        An error in writing an item before it is raised here.
        """
        self._check()
        self._items.put(item)

    def close(self) -> None:
        """Wait until every item is written and `finish` has run."""
        self._closing.set()
        self._thread.join()
        self._check()

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"{self._task} failed") from self._error

    def _work(
        self, write: Callable[[Item], object], finish: Callable[[], object]
    ) -> None:
        try:
            while not (self._closing.is_set() and self._items.empty()):
                with suppress(queue.Empty):
                    item = self._items.get(timeout=PAUSE)
                    if self._error is None:  # after one, items are only taken
                        self._write_one(write, item)
        finally:
            finish()

    def _write_one(self, write: Callable[[Item], object], item: Item) -> None:
        try:
            write(item)
        except BaseException as error:  # raised in the program, by `put` or `close`
            self._error = error
