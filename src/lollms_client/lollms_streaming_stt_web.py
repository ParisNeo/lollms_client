
"""
WebUI adapters for :mod:`lollms_client.lollms_streaming_stt`.

Provides two transport bindings built on the same :class:`StreamingSTTSession`
so a browser can consume live, self-correcting transcription:

* **SSE** — ``GET /stt/stream`` (server-side audio source) yields
  ``text/event-stream`` frames: the committed prefix plus the volatile tail.
* **WebSocket** — ``WS /stt/stream`` accepts JSON/binary messages:

  - ``{"type": "audio", "data": "<base64 PCM>"}`` — 16 kHz mono int16 chunk
  - ``{"type": "audio", "data": [..int samples..]}`` — optional array form
  - ``{"type": "stop"}`` — close the utterance and finish
  - ``{"type": "start", "language": "en"}`` — (re)start the session

  and pushes back one JSON object per :class:`StreamingSTTEvent` (see
  ``event.to_dict()``). The browser is expected to render ``committed`` as
  solid text and ``pending`` as dim text, replacing the tail on ``revision``.

Nothing here imports FastAPI at module level: both adapters are plain
generators / async callables, and :func:`build_stt_router` does the lazy
``fastapi`` import so the core library keeps zero web dependencies.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Optional

from lollms_client.lollms_streaming_stt import (
    StreamingSTTEvent,
    StreamingSTTSession,
)


def _open_session(
    stt: Any,
    *,
    language: Optional[str] = None,
    decode_interval: float = 0.75,
    stability_rounds: int = 2,
    model: Optional[str] = None,
) -> Any:
    """Opens the streaming session for ``stt`` — binding override first.

    Every :class:`~lollms_client.lollms_stt_binding.LollmsSTTBinding` exposes
    ``open_stream_session(...)``. Its default returns the portable
    rolling-window session, but a binding with a native streaming engine
    overrides it, so going through the binding here means the WebUI
    automatically uses the best available implementation. Only the kwargs the
    portable session understands are passed (a native override may not accept
    them).
    """
    opener = getattr(stt, "open_stream_session", None)
    if callable(opener):
        try:
            return opener(
                language=language,
                decode_interval=decode_interval,
                stability_rounds=stability_rounds,
                model=model,
            )
        except TypeError:
            # Native override with a different signature — call it plainly.
            return opener()
    # Bare duck-typed STT object (no binding base class): portable session.
    return StreamingSTTSession(
        stt,
        language=language,
        decode_interval=decode_interval,
        stability_rounds=stability_rounds,
        model=model,
    )


# ── SSE ────────────────────────────────────────────────────────────────────

def sse_stream_from_mic(
    stt: Any,
    *,
    language: Optional[str] = None,
    decode_interval: float = 0.75,
    stability_rounds: int = 2,
    model: Optional[str] = None,
    run_in_thread: bool = True,
) -> "AsyncIterator[str]":
    """Async generator of SSE frames from the local microphone.

    Use with FastAPI's ``StreamingResponse(..., media_type="text/event-stream")``.
    The session is opened through the binding (``open_stream_session``), so a
    native streaming binding is used when available; the portable
    rolling-window session is the fallback. The capture/decoder threads are
    stopped when the client disconnects (the generator's ``finally``).
    """
    session = _open_session(
        stt,
        language=language,
        decode_interval=decode_interval,
        stability_rounds=stability_rounds,
        model=model,
    )

    async def _iterate():
        session.start()
        try:
            while True:
                try:
                    event: StreamingSTTEvent = await asyncio.to_thread(
                        session._event_queue.get, True, 0.5
                    )
                except Exception:
                    continue
                if event is None:
                    break
                yield event.to_sse()
        finally:
            try:
                session.stop(finalize=False)
            except Exception:
                pass

    return _iterate()


def sse_events_from_session(session: StreamingSTTSession) -> "AsyncIterator[str]":
    """Async generator of SSE frames from an existing session (push mode).

    The caller owns the session lifecycle (started in push mode, fed from
    elsewhere, e.g. an ``AudioWorklet`` HTTP upload endpoint).
    """

    async def _iterate():
        for event in session.events():
            yield event.to_sse()

    return _iterate()


# ── WebSocket helper ───────────────────────────────────────────────────────

class STTWebSocketBridge:
    """Bridges a WebSocket connection to a :class:`StreamingSTTSession`.

    Framework-agnostic: ``send_json`` is any ``async callable(dict)``. The
    bridge accepts already-decoded inbound messages (``dict`` / ``bytes``) and
    forwards every session event to the client as JSON.
    """

    def __init__(
        self,
        stt: Any,
        send_json: Any,
        *,
        language: Optional[str] = None,
        decode_interval: float = 0.75,
        stability_rounds: int = 2,
        model: Optional[str] = None,
    ) -> None:
        self._stt = stt
        self._send_json = send_json
        self._language = language
        self._decode_interval = decode_interval
        self._stability_rounds = stability_rounds
        self._model = model
        # Binding override first: a native streaming binding returns its own
        # session; otherwise the portable rolling-window session is used.
        self._session = _open_session(
            stt,
            language=language,
            decode_interval=decode_interval,
            stability_rounds=stability_rounds,
            model=model,
        )
        self._closed = False
        self._outbound: "asyncio.Queue[dict]" = asyncio.Queue()
        self._pump_task: Optional[asyncio.Task] = None

    @property
    def session(self) -> StreamingSTTSession:
        return self._session

    async def start(self) -> None:
        """Starts the session in push mode and forwards events to the client.

        A dedicated pump task drains the outbound queue and awaits each send,
        so events are delivered in order and never lost to fire-and-forget
        task scheduling (which would race with ``stop``/``close``).
        """
        self._session.add_subscriber(self._on_event)
        self._session.start_push_mode()
        self._pump_task = asyncio.create_task(self._pump_outbound())

    def _on_event(self, event: StreamingSTTEvent) -> None:
        """Subscriber hook — enqueues the event for the pump task to send."""
        if self._closed:
            return
        self._outbound.put_nowait(event.to_dict())

    async def _pump_outbound(self) -> None:
        """Drains outbound payloads and awaits each send in order."""
        while True:
            payload = await self._outbound.get()
            try:
                if payload is None:
                    return
                await self._send(payload)
            finally:
                self._outbound.task_done()
            if self._closed:
                return

    async def _flush_outbound(self, timeout: float = 1.0) -> None:
        """Waits for the pump to deliver every queued payload."""
        try:
            await asyncio.wait_for(self._outbound.join(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    async def _send(self, payload: dict) -> None:
        try:
            await self._send_json(payload)
        except Exception:
            self._closed = True

    async def handle_message(self, message: Any) -> None:
        """Handles one inbound WebSocket message."""
        if isinstance(message, (bytes, bytearray)):
            self._session.feed_pcm(bytes(message))
            return
        if isinstance(message, str):
            try:
                message = json.loads(message)
            except json.JSONDecodeError:
                return
        if not isinstance(message, dict):
            return
        msg_type = str(message.get("type", "")).lower()
        if msg_type == "audio":
            data = message.get("data")
            if isinstance(data, str):
                self._session.feed_audio_b64(data)
            elif isinstance(data, (bytes, bytearray)):
                self._session.feed_pcm(bytes(data))
            elif isinstance(data, (list, tuple)):
                try:
                    self._session.feed_pcm(
                        b"".join(int(s).to_bytes(2, "little", signed=True) for s in data)
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
        elif msg_type == "stop":
            # Finalize the utterance, then flush the queued events (including
            # the ``final`` one) BEFORE announcing closure, so the client never
            # misses the transcript.
            await asyncio.to_thread(self._session.stop, True)
            await self._flush_outbound()
            await self._send({"type": "closed"})
            self._closed = True
        elif msg_type == "start":
            if isinstance(message.get("language"), str):
                self._session._language = message["language"]
        elif msg_type == "snapshot":
            await self._send({"type": "snapshot", **self._session.snapshot()})

    async def close(self) -> None:
        """Stops the session and stops forwarding events."""
        try:
            await asyncio.to_thread(self._session.stop, True)
        except Exception:
            pass
        await asyncio.sleep(0)
        self._closed = True
        self._outbound.put_nowait(None)
        if self._pump_task is not None:
            try:
                await asyncio.wait_for(self._pump_task, timeout=1.0)
            except Exception:
                self._pump_task.cancel()


# ── FastAPI router (optional, lazy import) ─────────────────────────────────

def build_stt_router(stt_provider: Any, prefix: str = "/stt") -> Any:
    """Builds a FastAPI ``APIRouter`` exposing the streaming STT endpoints.

    Args:
        stt_provider: A callable returning the active STT binding, or the
            binding instance itself.
        prefix: URL prefix for the router (default ``/stt``).

    Endpoints:
        * ``GET  {prefix}/stream`` — SSE from the server microphone.
        * ``WS   {prefix}/stream`` — WebSocket: PCM in, JSON events out.
        * ``GET  {prefix}/health`` — capability probe (does streaming work?).

    Raises:
        ImportError: when ``fastapi`` is not installed (the endpoint layer is
        optional; core streaming STT has no web dependency).
    """
    from fastapi import APIRouter, WebSocket, WebSocketDisconnect
    from fastapi.responses import StreamingResponse

    def _resolve_stt() -> Any:
        return stt_provider() if callable(stt_provider) else stt_provider

    router = APIRouter(prefix=prefix, tags=["stt"])

    @router.get("/health")
    async def stt_stream_health() -> dict:
        stt = _resolve_stt()
        native = False
        if stt is not None:
            probe = getattr(stt, "supports_native_streaming", None)
            if callable(probe):
                try:
                    native = bool(probe())
                except Exception:
                    native = False
        return {
            "streaming": stt is not None,
            "native_streaming": native,
            "mode": "native" if native else "self-correcting-rolling-window",
        }

    @router.get("/stream")
    async def stt_stream_sse(
        language: Optional[str] = None,
        decode_interval: float = 0.75,
        stability_rounds: int = 2,
    ) -> StreamingResponse:
        stt = _resolve_stt()
        if stt is None:
            return StreamingResponse(
                iter(["data: {\"kind\": \"error\", \"message\": \"No STT binding configured.\"}\n\n"]),
                media_type="text/event-stream",
            )
        generator = sse_stream_from_mic(
            stt,
            language=language,
            decode_interval=decode_interval,
            stability_rounds=stability_rounds,
        )
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.websocket("/stream")
    async def stt_stream_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        stt = _resolve_stt()
        if stt is None:
            await websocket.send_json(
                {"kind": "error", "message": "No STT binding configured."}
            )
            await websocket.close()
            return

        bridge = STTWebSocketBridge(stt, websocket.send_json)
        await bridge.start()
        try:
            while True:
                try:
                    message = await websocket.receive()
                except WebSocketDisconnect:
                    break
                if message.get("type") == "websocket.disconnect":
                    break
                if "bytes" in message and message["bytes"] is not None:
                    await bridge.handle_message(message["bytes"])
                elif "text" in message and message["text"] is not None:
                    await bridge.handle_message(message["text"])
        finally:
            await bridge.close()

    return router
