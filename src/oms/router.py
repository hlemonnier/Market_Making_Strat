"""Order router stub."""

from __future__ import annotations

from typing import Awaitable, Callable

from core.types import Order


class Router:
    """Route orders to a single venue using an injected send function."""

    def __init__(self, *, send: Callable[[Order], Awaitable[Order]]) -> None:
        self._send = send

    async def submit(self, order: Order) -> Order:
        return await self._send(order)


__all__ = ["Router"]
