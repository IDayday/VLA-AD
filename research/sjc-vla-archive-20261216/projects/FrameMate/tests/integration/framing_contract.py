"""Exercise either side of the frozen FrameMate contract using synthetic data only."""

import argparse
import asyncio
import io
import json
import math
import random
import sys
import uuid
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from jsonschema import Draft202012Validator, ValidationError
from PIL import Image

API_DIR = Path(__file__).resolve().parents[2] / "doc" / "api"
SPEC = json.loads((API_DIR / "openapi-v1.json").read_text(encoding="utf-8"))
ANALYZE = "/v1/framing/analyze"
HEALTH = "/healthz"
POST = SPEC["paths"][ANALYZE]["post"]
JPEG = POST["requestBody"]["content"]["image/jpeg"]
MAX_BYTES = JPEG["schema"]["maxLength"]
MAX_EDGE = JPEG["x-max-long-edge-px"]
FRAME = (API_DIR / JPEG["examples"]["syntheticFrame"]["externalValue"]).read_bytes()
EXAMPLES = {key: item["value"] for key, item in SPEC["components"]["examples"].items()}
FAILURES = ("429", "500", "503", "504")
CASES = (*EXAMPLES, *FAILURES)
FRAME_ID = POST["parameters"][0]["example"]


def resolve(item):
    if "$ref" not in item:
        return item
    node = SPEC
    for part in item["$ref"].removeprefix("#/").split("/"):
        node = node[part]
    return node


def schema_validator(schema):
    root = {"components": SPEC["components"], **schema}
    return Draft202012Validator(root, format_checker=Draft202012Validator.FORMAT_CHECKER)


def response_media(path, status):
    operation = POST if path == ANALYZE else SPEC["paths"][HEALTH]["get"]
    return resolve(operation["responses"][str(status)])["content"]["application/json"]


def validate_response(media, body, frame_id=None):
    schema_validator(media["schema"]).validate(body)
    if frame_id is not None and body.get("frame_id") != frame_id:
        raise ValueError("Response frame_id differs from X-Frame-Id")
    if body.get("status") == "ok":
        box = body["box"]
        if not all(math.isfinite(box[k]) for k in ("left", "top", "right", "bottom")):
            raise ValueError("Box coordinates must be finite")
        if box["left"] >= box["right"] or box["top"] >= box["bottom"]:
            raise ValueError("Box edges must be ordered")


def jpeg_error(data):
    if len(data) > MAX_BYTES:
        return 413, "frame_too_large"
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
            if max(image.size) > MAX_EDGE:
                return 413, "frame_too_large"
            if any(marker in {"APP1", "APP13", "COM"} for marker, _ in image.applist):
                return 400, "invalid_jpeg"
            image.load()
    except Image.DecompressionBombError:
        return 413, "frame_too_large"
    except (OSError, SyntaxError, ValueError):
        return 400, "invalid_jpeg"
    return None


def check():
    if jpeg_error(FRAME):
        raise ValueError("Shared JPEG failed the request contract")
    count = 0
    for path, methods in SPEC["paths"].items():
        for operation in methods.values():
            for status in operation["responses"]:
                media = response_media(path, status)
                samples = [resolve(item)["value"] for item in media.get("examples", {}).values()]
                if "example" in media:
                    samples.append(media["example"])
                if not samples:
                    raise ValueError(f"Missing example for {path} {status}")
                for body in samples:
                    validate_response(media, body, FRAME_ID if path == ANALYZE and status == "200" else None)
                    count += 1
    print(f"PASS v{SPEC['info']['version']} | {len(FRAME)}-byte JPEG | {count} response examples")


def mock_app(case, delay_ms):
    id_validator = schema_validator(POST["parameters"][0]["schema"])

    async def health(request):
        status = 503 if case == "503" else 200
        return web.json_response(response_media(HEALTH, status)["example"], status=status)

    async def analyze(request):
        if request.content_type != "image/jpeg":
            return web.json_response({"code": "unsupported_media_type"}, status=415)
        frame_id = request.headers.get("X-Frame-Id")
        if not id_validator.is_valid(frame_id):
            return web.json_response({"code": "invalid_frame_id"}, status=400)
        data = bytearray()
        async for chunk in request.content.iter_chunked(65536):
            if len(data) + len(chunk) > MAX_BYTES:
                return web.json_response({"code": "frame_too_large"}, status=413)
            data.extend(chunk)
        error = jpeg_error(data)
        if error:
            status, code = error
            return web.json_response({"code": code}, status=status)
        del data
        await asyncio.sleep(delay_ms / 1000)
        if case in FAILURES:
            status = int(case)
            headers = {"Retry-After": "2"} if status == 429 else {}
            return web.json_response(response_media(ANALYZE, status)["example"], status=status, headers=headers)
        return web.json_response({**EXAMPLES[case], "frame_id": frame_id})

    async def report(request, response):
        if request.path == ANALYZE:
            print(f"{request.method} {ANALYZE} -> {response.status}", flush=True)

    app = web.Application()
    app.add_routes([web.get(HEALTH, health), web.post(ANALYZE, analyze)])
    app.on_response_prepare.append(report)
    return app


async def exchange(client, base, path, expected_status, data=None, headers=None):
    method = "GET" if data is None else "POST"
    allowed = (expected_status,) if isinstance(expected_status, int) else expected_status
    async with client.request(method, base + path, data=data, headers=headers) as reply:
        if reply.status not in allowed:
            raise ValueError(f"{method} {path}: expected HTTP {allowed}, received {reply.status}")
        body = await reply.json()
        frame_id = headers["X-Frame-Id"] if path == ANALYZE and reply.status == 200 else None
        validate_response(response_media(path, reply.status), body, frame_id)
        if reply.status == 429:
            retry = reply.headers.get("Retry-After", "")
            if not retry.isascii() or not retry.isdecimal() or int(retry) < 1:
                raise ValueError("429 requires a positive Retry-After in seconds")
        return body


def match_example(body, name):
    expected = EXAMPLES[name]
    for key, value in expected.items():
        if key == "box":
            for edge, target in value.items():
                if not math.isclose(body[key][edge], target, abs_tol=1e-5):
                    raise ValueError(f"{name}: unexpected box.{edge}")
        elif key != "frame_id" and body.get(key) != value:
            raise ValueError(f"{name}: unexpected {key}")


def encoded_jpeg(image, **options):
    output = io.BytesIO()
    image.save(output, format="JPEG", **options)
    return output.getvalue()


async def probe(base, expected):
    base = base.rstrip("/")

    def frame_headers(media_type="image/jpeg"):
        return {"X-Frame-Id": str(uuid.uuid4()), "Content-Type": media_type}

    async with ClientSession(timeout=ClientTimeout(total=6)) as client:
        await exchange(client, base, HEALTH, (200, 503) if expected == "503" else 200)
        status = int(expected) if expected in FAILURES else 200
        body = await exchange(client, base, ANALYZE, status, FRAME, frame_headers())
        if expected in EXAMPLES:
            match_example(body, expected)
        if status == 200:
            noise = random.Random(0).randbytes(1024 * 1024 * 3)
            large = encoded_jpeg(Image.frombytes("RGB", (1024, 1024), noise), quality=95)
            wide = encoded_jpeg(Image.new("RGB", (MAX_EDGE + 4, (MAX_EDGE + 4) * 3 // 4)))
            tagged = Image.Exif()
            tagged[274] = 1
            with Image.open(io.BytesIO(FRAME)) as image:
                metadata = encoded_jpeg(image, exif=tagged)
            invalid_cases = [
                (400, "invalid_frame_id", FRAME, {"Content-Type": "image/jpeg"}),
                (400, "invalid_jpeg", b"not a JPEG", frame_headers()),
                (400, "invalid_jpeg", metadata, frame_headers()),
                (413, "frame_too_large", large, frame_headers()),
                (413, "frame_too_large", wide, frame_headers()),
                (415, "unsupported_media_type", FRAME, frame_headers("image/png")),
            ]
            for error_status, code, data, case_headers in invalid_cases:
                result = await exchange(client, base, ANALYZE, error_status, data, case_headers)
                if result["code"] != code:
                    raise ValueError(f"Expected {code}, received {result['code']}")
    print(f"PASS v{SPEC['info']['version']} | probe {base} | {expected or body.get('status')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("check", help="validate the shared JPEG and response examples offline")
    mock = modes.add_parser("mock", help="simulate the PPU on loopback for Android")
    mock.add_argument("--case", choices=CASES, default="landscapeLeft")
    mock.add_argument("--port", type=int, default=8000)
    mock.add_argument("--delay-ms", type=int, default=0)
    target = modes.add_parser("probe", help="simulate a phone against your service")
    target.add_argument("--base-url", default="http://127.0.0.1:8000")
    target.add_argument("--expect", choices=CASES, help="expected response when using a controlled model result")
    args = parser.parse_args()
    if args.mode == "check":
        check()
    elif args.mode == "mock":
        if args.delay_ms < 0:
            parser.error("--delay-ms must be nonnegative")
        web.run_app(mock_app(args.case, args.delay_ms), host="127.0.0.1", port=args.port, access_log=None)
    else:
        asyncio.run(probe(args.base_url, args.expect))


if __name__ == "__main__":
    try:
        main()
    except (ClientError, OSError, ValueError, KeyError, ValidationError) as error:
        sys.exit(str(error))
