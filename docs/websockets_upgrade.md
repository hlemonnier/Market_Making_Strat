# websockets Upgrade Plan

## Goal
Eliminate the dependency on `websockets.legacy` APIs to silence deprecation
warnings and remain compatible with upcoming websockets 15. The target runtime
is the asyncio-native client introduced in websockets ≥ 12.

## Current State
- `data/binance/ws_stream.py` imports `websockets.connect` and
  `WebSocketClientProtocol` from `websockets.client`, which is an alias into the
  legacy API.
- Downstream code and tests assume the legacy protocol class for typing and
  close semantics.
- Pyproject currently pins `websockets` via an indirect dependency; no minimum
  version is declared.

## Migration Steps
1. **Dependency bump**
   - Add an explicit requirement `websockets>=12,<15` to `pyproject.toml` to lock
     in a supported range while the new API remains stable.
   - Update tooling environments (local, CI) to install the bumped version.

2. **Adopt asyncio client API**
   - Replace `websockets.connect(...)` with `async with connect(...)` from
     `websockets.asyncio.client`.
   - Use the new `ClientConnection` type instead of `WebSocketClientProtocol`
     for attributes and annotations.
   - Ensure we handle graceful shutdown with the context manager (`async with`)
     or manually call `await ws.close(code=1000)` when breaking the loop.

3. **Refactor connection lifecycle**
   - Update `_connect`, `_consume`, and `_close_connection` to work with the new
     client object: store the `ClientConnection` returned by `connect` and use
     `ws.recv()` or asynchronous iteration for reads.
   - Review exception handling: replace `ConnectionClosedError/OK` imports with
     the new `ConnectionClosed` hierarchy exposed from
     `websockets.exceptions` (still valid in ≥14).
   - Adjust any test doubles (e.g. fixtures) that mock `WebSocketClientProtocol`
     to mimic the new interface.

4. **Wiring and configuration**
   - Confirm ping/pong settings (`ping_interval`, `ping_timeout`) are accepted by
     the asyncio client helper; otherwise move to `PingInterval` policy via
     `Ping` dataclass provided in the new API.
   - If multiplex URLs remain unchanged, no REST rework is required.

5. **Testing & Validation**
   - Extend unit coverage around `_connect` and `_consume` using `pytest`'s
     `asyncio` support with a `websockets.testing.Server` (or custom stub) to
     catch regressions.
   - Run the V2 core regression pack plus a short manual smoke test against the
     live Binance stream to confirm no behavioral regressions.
   - Monitor runtime logs for any warnings about missing ping handlers after the
     change and iterate as needed.

## Rollout Considerations
- Ship behind a feature flag if we need to support both old and new clients
  temporarily (e.g. `settings.venue_config["ws"]["client_mode"]`).
- Communicate the dependency bump to downstream consumers who may vendor their
  own requirements (update README + changelog).
- Remove the legacy imports once the migration flag ships and delete fallback
  code paths to keep the codebase clean.
