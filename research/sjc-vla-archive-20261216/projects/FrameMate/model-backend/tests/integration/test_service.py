import asyncio
import json
import threading
import time
import uuid
import weakref
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from framing.service import create_app

API_DIR = Path(__file__).resolve().parents[3] / "doc/api"
FRAME = (API_DIR / "examples/frame.jpg").read_bytes()
EXAMPLES = json.loads((API_DIR / "openapi-v1.json").read_text())["components"]["examples"]
PATH = "/v1/framing/analyze"
FALLBACK = {"status": "no_guidance", "reason": "low_confidence"}


def headers():
    return {"X-Frame-Id": str(uuid.uuid4()), "Content-Type": "image/jpeg"}


def wait_ready(client):
    for _ in range(200):
        if client.get("/healthz").json() == {"status": "ready"}:
            return
        time.sleep(0.01)
    pytest.fail("service failed to become ready")


def send(client):
    return client.post(PATH, content=FRAME, headers=headers())


def test_readiness_and_all_frozen_success_examples():
    warming = threading.Event()
    cases = iter(example["value"] for example in EXAMPLES.values())

    def load():
        assert warming.wait(3)
        return lambda rgb: next(cases)

    with TestClient(create_app(load, min_interval_s=0)) as client:
        try:
            for reply in (client.get("/healthz"), send(client)):
                assert (reply.status_code, reply.json()) == (503, {"code": "unavailable"})
        finally:
            warming.set()
        wait_ready(client)
        for example in EXAMPLES.values():
            header = headers()
            reply = client.post(PATH, content=FRAME, headers=header, follow_redirects=False)
            assert (reply.status_code, reply.json()) == (
                200, {**example["value"], "frame_id": header["X-Frame-Id"]})


def test_invalid_uploads_never_reach_model():
    seen = []
    with TestClient(create_app(lambda: seen.append)) as client:
        wait_ready(client)
        cases = [
            (headers() | {"Content-Type": "image/png"}, FRAME, 415, "unsupported_media_type"),
            ({"Content-Type": "image/jpeg"}, FRAME, 400, "invalid_frame_id"),
            (headers() | {"X-Frame-Id": str(uuid.uuid1())}, FRAME, 400, "invalid_frame_id"),
            (headers() | {"X-Frame-Id": str(uuid.uuid4()).upper()}, FRAME, 400, "invalid_frame_id"),
            (headers(), b"invalid", 400, "invalid_jpeg"),
            (headers(), iter([b"a" * 400_000, b"b" * 200_000]), 413, "frame_too_large"),
        ]
        for head, body, status, code in cases:
            reply = client.post(PATH, content=body, headers=head)
            assert (reply.status_code, reply.json()) == (status, {"code": code})
        assert not seen


def test_rate_limit_expires_and_echoes_new_id():
    with TestClient(create_app(lambda: lambda rgb: FALLBACK)) as client:
        wait_ready(client)
        first = send(client)
        assert first.status_code == 200
        limited = send(client)
        assert (limited.status_code, limited.json()) == (429, {"code": "rate_limited"})
        wait = int(limited.headers["Retry-After"])
        assert wait >= 1
        time.sleep(wait)
        recovered = send(client)
        assert recovered.status_code == 200
        assert first.json()["frame_id"] != recovered.json()["frame_id"]


def test_timeout_waits_for_native_cleanup_and_can_recover():
    released = threading.Event()
    inputs = []

    def analyze(rgb):
        inputs.append(weakref.ref(rgb))
        if len(inputs) == 1:
            released.wait(3)
        return FALLBACK

    with TestClient(create_app(lambda: analyze, min_interval_s=0, timeout_s=0.2)) as client:
        wait_ready(client)
        try:
            timeout = send(client)
            assert (timeout.status_code, timeout.json()) == (504, {"code": "inference_timeout"})
            assert send(client).status_code == 429
        finally:
            released.set()
        for _ in range(100):
            if inputs[0]() is None:
                break
            time.sleep(0.01)
        assert inputs[0]() is None
        assert send(client).status_code == 200


def test_model_error_and_invalid_result_have_frozen_error_response():
    results = iter([ValueError("private diagnostic"), {"status": "unknown"},
                    {"status": "ok", "scene": "night", "direction": "hold",
                     "box": {"left": float("nan"), "top": 0, "right": 1, "bottom": 1}},
                    {"status": "ok", "scene": "night", "direction": "hold",
                     "box": {"left": 1, "top": 0, "right": 1, "bottom": 1}}, FALLBACK])

    def analyze(rgb):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    with TestClient(create_app(lambda: analyze, min_interval_s=0)) as client:
        wait_ready(client)
        for _ in range(4):
            reply = send(client)
            assert (reply.status_code, reply.json()) == (500, {"code": "internal_error"})
        assert send(client).status_code == 200


def test_disconnect_after_submission_releases_only_when_forward_finishes():
    # Deliver real ASGI disconnect events while the mock native forward is busy.
    started = threading.Event()
    finish = threading.Event()
    inputs = []

    def analyze(rgb):
        inputs.append(weakref.ref(rgb))
        started.set()
        finish.wait(3)
        return FALLBACK

    async def run():
        app = create_app(lambda: analyze, min_interval_s=0)
        async with app.router.lifespan_context(app):
            request_headers = [(k.lower().encode(), v.encode()) for k, v in headers().items()]
            scope = {"type": "http", "http_version": "1.1", "scheme": "http",
                     "method": "POST", "path": PATH, "query_string": b"", "headers": request_headers}
            events = asyncio.Queue()
            replies = []

            async def sent(message):
                replies.append(message)

            # TestClient handles startup in other tests. Here synchronize with
            # the asynchronous readiness transition using the health route.
            for _ in range(100):
                await app({**scope, "method": "GET", "path": "/healthz"}, events.get, sent)
                if replies[-2]["status"] == 200:
                    break
                await asyncio.sleep(0.01)
            # An interrupted upload must never enqueue a partial frame.
            events.put_nowait({"type": "http.request", "body": FRAME[:32], "more_body": True})
            events.put_nowait({"type": "http.disconnect"})
            await app(scope, events.get, sent)
            assert not inputs
            events.put_nowait({"type": "http.request", "body": FRAME})
            task = asyncio.create_task(app(scope, events.get, sent))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                events.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(task, 0.5)
                assert inputs[0]() is not None
                await app(scope, events.get, sent)
                assert replies[-2]["status"] == 429
            finally:
                finish.set()
            for _ in range(100):
                if inputs[0]() is None:
                    break
                await asyncio.sleep(0.01)
            assert inputs[0]() is None
            events.put_nowait({"type": "http.request", "body": FRAME})
            await app(scope, events.get, sent)
            assert replies[-2]["status"] == 200

    asyncio.run(run())
