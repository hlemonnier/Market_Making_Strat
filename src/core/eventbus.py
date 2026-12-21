"""Simple in-process event bus based on asyncio queues."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Awaitable, Callable, DefaultDict, Generic, TypeVar

T = TypeVar("T")
Handler = Callable[[T], Awaitable[None]]


class EventBus(Generic[T]):
    """Publish/subscribe bus with per-topic queues."""

    def __init__(self) -> None:
        self._queues: DefaultDict[str, asyncio.Queue[T]] = defaultdict(asyncio.Queue)
        self._subscribers: DefaultDict[str, list[Handler[T]]] = defaultdict(list)

    async def publish(self, topic: str, message: T) -> None:
        errors: list[Exception] = []
        for handler in self._subscribers[topic]:
            try:
                await handler(message)
            except Exception as exc:
                errors.append(exc)
        await self._queues[topic].put(message)
        if errors:
            raise errors[0]

    def subscribe(self, topic: str, handler: Handler[T]) -> None:
        self._subscribers[topic].append(handler)

    async def iter_queue(self, topic: str):  # pragma: no cover - convenience generator
        while True:
            message = await self._queues[topic].get()
            yield message


__all__ = ["EventBus"]
