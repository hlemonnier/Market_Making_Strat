"""Record Binance's live USD-M futures streams, as they arrive.

The public archive has no best quotes after 2024-03-30, so newer ones exist only if someone records
them. Every message is kept unchanged with the time it was received, next to a note for each
connection that opens or ends: a reader can then tell a quiet market from a hole in the recording.

One line per message or note, in gzip files of ten minutes, one folder per feed and day:

    public/2026-12-26/20261226T115900.012345.000003.jsonl.gz
    {"r":1798192800123,"m":{"stream":"solusdc@bookTicker","data":{...}}}
    {"r":1798192860456,"note":"open"}

Files of one run share the time at which it started. Runs may overlap: updates carry ids.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

STREAM_URL = "wss://fstream.binance.com"
# Quotes and trades share a connection, so their order is the one of the exchange.
FEEDS = {"public": ("bookTicker", "trade"), "market": ("aggTrade",)}
FILE_SECONDS = 600


def feed_url(feed: str, symbols: Sequence[str], base_url: str = STREAM_URL) -> str:
    streams = "/".join(f"{s.lower()}@{kind}" for s in symbols for kind in FEEDS[feed])
    return f"{base_url}/{feed}/stream?streams={streams}"


class FeedRecorder:
    """Keeps one connection open until a given time and writes all it receives."""

    def __init__(
        self,
        url: str,
        directory: Path,
        *,
        file_seconds: float = FILE_SECONDS,
        max_silence: float = 30.0,
        check_seconds: float = 2.0,
        max_wait: float = 30.0,
    ) -> None:
        self.url = url
        self.directory = directory
        self.file_seconds = file_seconds
        self.max_silence = max_silence
        self.check_seconds = check_seconds
        self.max_wait = max_wait
        self.messages = 0
        self._run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%f")
        self._file: gzip.GzipFile | None = None
        self._file_number = 0
        self._file_ends = 0.0
        self._last_message = 0.0

    async def run(self, until: float) -> None:
        wait = 1.0
        try:
            while time.time() < until:
                received = self.messages
                try:
                    async with connect(self.url, compression=None) as socket:
                        self._note("open")
                        await self._receive(socket, until)
                    ended = "closed"
                except (OSError, WebSocketException) as error:
                    ended = f"lost: {error!r}"
                self._note(ended)
                wait = 1.0 if self.messages > received else min(2 * wait, self.max_wait)
                await asyncio.sleep(max(0.0, min(wait, until - time.time())))
        finally:
            if self._file is not None:
                self._file.close()

    async def _receive(self, socket: ClientConnection, until: float) -> None:
        self._last_message = time.time()
        watch = asyncio.create_task(self._watch(socket, until))
        try:
            async for message in socket:
                self._last_message = now = time.time()
                self._write(now, f'"m":{message!s}')
                self.messages += 1
        finally:
            watch.cancel()

    async def _watch(self, socket: ClientConnection, until: float) -> None:
        """Close at the end or when nothing arrives any more. Limit what a crash can lose."""

        while True:
            now = time.time()
            if now >= until or now - self._last_message > self.max_silence:
                await socket.close()
                return
            if self._file is not None:
                self._file.flush()
            await asyncio.sleep(min(self.check_seconds, max(until - now, 0.0)))

    def _note(self, text: str) -> None:
        self._write(time.time(), f'"note":{json.dumps(text)}')

    def _write(self, now: float, content: str) -> None:
        if self._file is None or now >= self._file_ends:
            if self._file is not None:
                self._file.close()
            self._file_ends = (now // self.file_seconds + 1) * self.file_seconds
            folder = self.directory / datetime.fromtimestamp(now, timezone.utc).date().isoformat()
            folder.mkdir(parents=True, exist_ok=True)
            self._file = gzip.open(
                folder / f"{self._run}.{self._file_number:06d}.jsonl.gz", "xb", compresslevel=6
            )
            self._file_number += 1
        self._file.write(f'{{"r":{int(now * 1000)},{content}}}\n'.encode())


async def record(
    symbols: Sequence[str], directory: Path, until: float, *, base_url: str = STREAM_URL
) -> dict[str, int]:
    """Record every feed of ``symbols`` until a Unix time. Return the messages of each feed."""

    recorders = {
        feed: FeedRecorder(feed_url(feed, symbols, base_url), directory / feed) for feed in FEEDS
    }
    await asyncio.gather(*(recorder.run(until) for recorder in recorders.values()))
    return {feed: recorder.messages for feed, recorder in recorders.items()}
