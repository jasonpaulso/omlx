# SPDX-License-Identifier: Apache-2.0
"""In-process event bus that feeds the browser's server-sent event stream."""

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

KEEPALIVE_SECONDS = 15.0
QUEUE_SIZE = 256


@dataclass(frozen=True)
class Event:
    """One message for the browser: a type name and a JSON-serializable body."""

    type: str
    data: dict

    def encode(self) -> str:
        return f"event: {self.type}\ndata: {json.dumps(self.data)}\n\n"


class EventBus:
    """Fan-out of events to every connected browser stream."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[Event]] = set()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def publish(self, event: Event) -> None:
        for queue in self._subscribers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)

    async def stream(self) -> AsyncIterator[str]:
        """Yield encoded events until the client disconnects."""
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=QUEUE_SIZE)
        self._subscribers.add(queue)
        try:
            yield ": connected\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), KEEPALIVE_SECONDS)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield event.encode()
        finally:
            self._subscribers.discard(queue)
