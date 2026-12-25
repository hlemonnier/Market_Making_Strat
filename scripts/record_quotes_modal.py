"""Record the live quotes and trades of SOLUSDC and SOLUSDT on Modal until 25 January 2027.

Modal, in Europe, because Binance refuses servers in the United States. It reads public market data:
no account, no key, no order. ``docs/research/solusdc_live_test.md`` says what the data is for.

Every hour has its own run, so a failed hour does not stop the next one. It starts five minutes early,
because Modal sometimes starts a scheduled run more than a minute late. After the end, runs return at
once. Needs ``pip install modal``.

    modal deploy scripts/record_quotes_modal.py          start, on schedule
    modal run scripts/record_quotes_modal.py::status     what is recorded, hour by hour
    modal volume get solusdc-quotes / logs/solusdc-quotes
    modal app stop solusdc-quotes                        stop early, or remove the schedule at the end
"""

import time
from datetime import datetime, timezone
from pathlib import Path

import modal

NAME = "solusdc-quotes"
SYMBOLS = ("SOLUSDC", "SOLUSDT")
END = datetime(2027, 1, 25, 0, 5, tzinfo=timezone.utc).timestamp()
HOUR = 3_600
EARLY_SECONDS = 360  # one minute more than the schedule asks for, for clocks that differ
OVERLAP_SECONDS = 60
MODULE = Path(__file__).resolve().parents[1] / "src/data/binance/live_quotes.py"

app = modal.App(NAME)
image = modal.Image.debian_slim(python_version="3.12").pip_install("websockets==15.0.1")
if modal.is_local():
    image = image.add_local_file(MODULE, "/root/live_quotes.py")
volume = modal.Volume.from_name(NAME, create_if_missing=True)


def run_end(now: float) -> float:
    """The end of the hour, or of the next one for a run that starts just before it."""

    return min((now + EARLY_SECONDS) // HOUR * HOUR + HOUR + OVERLAP_SECONDS, END)


@app.function(
    image=image,
    region="eu",
    cpu=0.125,
    memory=256,
    volumes={"/data": volume},
    schedule=modal.Cron("55 * * * *"),
    timeout=2 * HOUR,
    retries=modal.Retries(max_retries=10, initial_delay=1.0, backoff_coefficient=2.0),
)
def record() -> None:
    import asyncio

    from live_quotes import record as record_until  # type: ignore[import-not-found]

    until = run_end(time.time())
    if time.time() < until:
        print(asyncio.run(record_until(SYMBOLS, Path("/data"), until)))


@app.function(image=image, region="eu", cpu=0.5, memory=256, volumes={"/data": volume}, timeout=600)
def status(days: int = 2) -> None:
    """Files, size and notes of the last days. A healthy hour has one ``open`` per feed."""

    import gzip
    import json
    import zlib

    for feed in sorted(Path("/data").iterdir()):
        for folder in sorted(feed.iterdir())[-days:]:
            hours: dict[str, list[float]] = {}
            notes = []
            for path in sorted(folder.iterdir()):
                lines = 0
                last = 0
                try:
                    with gzip.open(path, "rt") as file:
                        for line in file:
                            lines += 1
                            if '"note":' in line[:40]:
                                notes.append(line.strip())
                            last = int(line[5:18])
                except (EOFError, zlib.error):
                    notes.append(f"{path.name} was cut")
                hour = path.name[9:11] if not last else time.strftime("%H", time.gmtime(last / 1e3))
                total = hours.setdefault(hour, [0, 0, 0.0])
                total[0] += 1
                total[1] += lines
                total[2] += path.stat().st_size / 1e6
            print(f"{feed.name} {folder.name}")
            for hour, (files, lines, size) in sorted(hours.items()):
                print(f"  {hour}h  {files} files  {lines} messages  {size:.1f} MB")
            print("  notes:", json.dumps(notes[-30:], indent=1))
