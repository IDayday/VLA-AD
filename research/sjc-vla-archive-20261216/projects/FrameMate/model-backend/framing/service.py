"""Single-process, in-memory framing service. Run one Uvicorn worker per PPU."""

import asyncio
import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress

import numpy as np
from fastapi import FastAPI, Request
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse

from .jpeg import MAX_BYTES, FrameError, decode_rgb
from .schemas import analysis_response

FrameAnalyzer = Callable[[np.ndarray], dict]
FRAME_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
logger = logging.getLogger(__name__)


def _load() -> FrameAnalyzer:
    from .pipeline import build_analyzer

    return build_analyzer()


def _error(status: int, code: str) -> JSONResponse:
    headers = {"Retry-After": "1"} if status == 429 else {}
    return JSONResponse({"code": code}, status_code=status, headers=headers)


async def _receive_frame(request: Request) -> np.ndarray:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise FrameError(413, "frame_too_large")
        data.extend(chunk)
    return decode_rgb(data)


def _analyze(analyzer: FrameAnalyzer, frame: np.ndarray, frame_id: str) -> JSONResponse:
    try:
        result = analysis_response.validate_python({**analyzer(frame), "frame_id": frame_id})
        return JSONResponse(result.model_dump())
    except Exception as exc:
        # Model exceptions can reference the input. Keep only the exception type.
        logger.error("Frame analysis failed (%s)", type(exc).__name__)
        return _error(500, "internal_error")


def create_app(loader: Callable[[], FrameAnalyzer] = _load, *, timeout_s: float = 2.2,
               min_interval_s: float = 0.5) -> FastAPI:
    analyzer = None
    receiving = False
    inflight = None
    next_start = 0.0
    worker = None

    def release_completed(future):
        nonlocal inflight
        if inflight is future:
            inflight = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal analyzer, worker
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="framing") as executor:
            worker = executor

            async def load_model():
                nonlocal analyzer
                try:
                    analyzer = await asyncio.get_running_loop().run_in_executor(executor, loader)
                except Exception:
                    # Only startup uses a traceback: it operates on local model
                    # assets and synthetic warm-up images, before accepting frames.
                    logger.exception("Model startup failed. Check model-backend/prepare_ppu.sh "
                                     "and prepare_scene.sh, PPU availability, then restart Uvicorn.")

            loading = asyncio.create_task(load_model())
            try:
                yield
            finally:
                await loading
                analyzer = None
                worker = None

    app = FastAPI(lifespan=lifespan, openapi_url=None, redirect_slashes=False)

    @app.get("/healthz")
    async def health():
        if analyzer is None:
            return _error(503, "unavailable")
        return {"status": "ready"}

    @app.post("/v1/framing/analyze")
    async def analyze(request: Request):
        nonlocal receiving, inflight, next_start
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "image/jpeg":
            return _error(415, "unsupported_media_type")
        frame_ids = request.headers.getlist("x-frame-id")
        if len(frame_ids) != 1 or not FRAME_ID.fullmatch(frame_ids[0]):
            return _error(400, "invalid_frame_id")
        if analyzer is None:
            return _error(503, "unavailable")
        if receiving or (inflight is not None and not inflight.done()):
            return _error(429, "rate_limited")

        # Admission and state changes run on the ASGI event loop. There is one
        # receiving slot and no queue. A timed-out native forward keeps its slot
        # until it finishes so a retry cannot overlap it on the accelerator.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        receiving = True
        disconnect = None
        try:
            async with asyncio.timeout_at(deadline):
                frame = await _receive_frame(request)
                now = loop.time()
                if now >= deadline:
                    return _error(504, "inference_timeout")
                if now < next_start:
                    return _error(429, "rate_limited")
                if await request.is_disconnected():
                    return _error(503, "unavailable")
                next_start = now + min_interval_s
                future = loop.run_in_executor(worker, _analyze, analyzer, frame, frame_ids[0])
                inflight = future
                future.add_done_callback(release_completed)
                del frame
                # The request stream has reached EOF. Its next ASGI event is
                # the disconnect. asyncio.wait leaves a running native job alone.
                disconnect = asyncio.create_task(request.receive())
                done, _ = await asyncio.wait((future, disconnect), return_when=asyncio.FIRST_COMPLETED)
                if future in done:
                    return future.result()
                return _error(503, "unavailable")
        except FrameError as exc:
            return _error(exc.status, exc.code)
        except ClientDisconnect:
            return _error(503, "unavailable")
        except TimeoutError:
            return _error(504, "inference_timeout")
        finally:
            receiving = False
            if disconnect is not None:
                disconnect.cancel()
                with suppress(asyncio.CancelledError):
                    await disconnect

    return app


app = create_app()
