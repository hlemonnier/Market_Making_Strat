"""The recorder keeps every message and says when it was not connected."""

from __future__ import annotations

import asyncio
import gzip
import json
import time
import zlib

import pytest
from websockets.asyncio.server import serve

from data.binance.live_quotes import FeedRecorder, feed_url


def read_lines(directory):
    lines = []
    for path in sorted(directory.glob("*/*.jsonl.gz")):
        with gzip.open(path, "rt") as file:
            lines += [json.loads(line) for line in file]
    return lines


async def record_from(handler, directory, seconds=1.0, **options):
    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        options = {"check_seconds": 0.05, "max_wait": 0.05, **options}
        recorder = FeedRecorder(f"ws://127.0.0.1:{port}", directory, **options)
        await recorder.run(time.time() + seconds)
    return recorder


def test_quotes_and_trades_share_a_connection():
    assert feed_url("public", ["SOLUSDC", "SOLUSDT"], "wss://host") == (
        "wss://host/public/stream?streams="
        "solusdc@bookTicker/solusdc@trade/solusdt@bookTicker/solusdt@trade"
    )


@pytest.mark.asyncio
async def test_messages_are_kept_as_received_and_the_end_is_respected(tmp_path):
    sent = [{"stream": "solusdc@bookTicker", "data": {"u": i, "b": "61.9400"}} for i in range(50)]

    async def handler(socket):
        for message in sent:
            await socket.send(json.dumps(message))
        await socket.wait_closed()

    started = time.time()
    recorder = await record_from(handler, tmp_path, seconds=0.4)
    assert 0.4 <= time.time() - started < 2
    lines = read_lines(tmp_path)
    assert [line["m"] for line in lines if "m" in line] == sent
    assert recorder.messages == len(sent)
    assert [line["note"] for line in lines if "note" in line] == ["open", "closed"]
    assert all(1000 * started - 1 <= line["r"] <= 1000 * time.time() for line in lines)


@pytest.mark.asyncio
async def test_a_lost_connection_is_noted_and_opened_again(tmp_path):
    connections = []

    async def handler(socket):
        connections.append(socket)
        await socket.send(json.dumps({"n": len(connections)}))
        if len(connections) == 1:
            socket.transport.abort()
        await socket.wait_closed()

    await record_from(handler, tmp_path, seconds=2.0)
    lines = read_lines(tmp_path)
    notes = [line["note"] for line in lines if "note" in line]
    assert notes[0] == "open" and notes[1].startswith("lost") and notes[2:] == ["open", "closed"]
    assert lines[-2]["m"] == {"n": 2}


@pytest.mark.asyncio
async def test_a_silent_connection_is_replaced(tmp_path):
    connections = []

    async def handler(socket):
        connections.append(socket)
        await socket.wait_closed()

    await record_from(handler, tmp_path, seconds=1.0, max_silence=0.1)
    assert len(connections) > 2


@pytest.mark.asyncio
async def test_what_is_recorded_can_be_read_before_the_file_is_closed(tmp_path):
    """A container can be killed at any time. What was flushed must survive."""

    readable = []

    async def handler(socket):
        for i in range(12):
            await socket.send(json.dumps({"n": i}))
        await asyncio.sleep(0.3)
        for path in tmp_path.glob("*/*.jsonl.gz"):
            readable.extend(zlib.decompressobj(wbits=31).decompress(path.read_bytes()).splitlines())
        await socket.wait_closed()

    await record_from(handler, tmp_path, seconds=0.8)
    assert [json.loads(line).get("m") for line in readable] == [
        None,
        *({"n": i} for i in range(12)),
    ]


@pytest.mark.asyncio
async def test_files_are_cut_at_fixed_times(tmp_path):
    async def handler(socket):
        for i in range(12):
            await socket.send(json.dumps({"n": i}))
            await asyncio.sleep(0.04)
        await socket.wait_closed()

    await record_from(handler, tmp_path, seconds=0.8, file_seconds=0.2)
    assert len(list(tmp_path.glob("*/*.jsonl.gz"))) >= 3
    assert [line["m"]["n"] for line in read_lines(tmp_path) if "m" in line] == list(range(12))
