# SPDX-License-Identifier: Apache-2.0
import asyncio

from omlx_genui import events
from omlx_genui.events import Event, EventBus


async def test_stream_delivers_published_events_to_every_subscriber():
    bus = EventBus()
    first, second = bus.stream(), bus.stream()
    assert await anext(first) == ": connected\n\n"
    assert await anext(second) == ": connected\n\n"

    bus.publish(Event("task", {"id": "t1"}))
    expected = 'event: task\ndata: {"id": "t1"}\n\n'
    assert await anext(first) == expected
    assert await anext(second) == expected

    await first.aclose()
    await second.aclose()
    assert bus.subscriber_count == 0


async def test_idle_stream_sends_keepalive(monkeypatch):
    monkeypatch.setattr(events, "KEEPALIVE_SECONDS", 0.01)
    stream = EventBus().stream()
    await anext(stream)
    assert await asyncio.wait_for(anext(stream), 1) == ": keepalive\n\n"
    await stream.aclose()


async def test_slow_subscriber_drops_oldest(monkeypatch):
    monkeypatch.setattr(events, "QUEUE_SIZE", 2)
    bus = EventBus()
    stream = bus.stream()
    await anext(stream)
    for n in range(3):
        bus.publish(Event("tick", {"n": n}))
    assert (await anext(stream)).endswith('{"n": 1}\n\n')
    assert (await anext(stream)).endswith('{"n": 2}\n\n')
    await stream.aclose()
