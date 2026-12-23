"""The bus must not grow during a long session.

Failure modes covered:
- messages of topics that nobody reads as a stream are kept forever
- messages published before a reader starts are lost
"""

import pytest

from core.eventbus import EventBus


@pytest.mark.asyncio
async def test_bus_only_queues_topics_that_have_a_reader() -> None:
    bus: EventBus[int] = EventBus()
    seen: list[int] = []

    async def handler(message: int) -> None:
        seen.append(message)

    bus.subscribe("market_data", handler)
    bus.open_queue("orders_in")
    for message in range(100):
        await bus.publish("market_data", message)
        await bus.publish("orders_in", message)
    assert len(seen) == 100
    assert "market_data" not in bus._queues

    reader = bus.iter_queue("orders_in")
    assert [await anext(reader) for _ in range(3)] == [0, 1, 2]
