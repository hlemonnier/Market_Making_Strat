"""Simple in-process event bus based on asyncio queues."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import AsyncIterator, Awaitable, Callable, DefaultDict, Generic, TypeVar

T = TypeVar("T")
Handler = Callable[[T], Awaitable[None]]


class EventBus(Generic[T]):
    """Publish/subscribe bus with queues for the topics that are read as streams."""

    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue[T]] = {}
        self._subscribers: DefaultDict[str, list[Handler[T]]] = defaultdict(list)

    async def publish(self, topic: str, message: T) -> None:
        errors: list[Exception] = []
        for handler in self._subscribers[topic]:
            try:
                await handler(message)
            except Exception as exc:
                errors.append(exc)
        queue = self._queues.get(topic)
        if queue is not None:
            await queue.put(message)
        if errors:
            raise errors[0]

    def subscribe(self, topic: str, handler: Handler[T]) -> None:
        self._subscribers[topic].append(handler)

    def open_queue(self, topic: str) -> asyncio.Queue[T]:
        """Keep messages published on ``topic`` from now on, until ``iter_queue`` reads them."""

        return self._queues.setdefault(topic, asyncio.Queue())

    async def iter_queue(self, topic: str) -> AsyncIterator[T]:
        queue = self.open_queue(topic)
        while True:
            yield await queue.get()


__all__ = ["EventBus"]
