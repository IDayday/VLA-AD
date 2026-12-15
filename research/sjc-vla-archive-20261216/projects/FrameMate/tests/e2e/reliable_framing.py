"""Exercise B10 follow, intact jitter and independent rejection cases via real HTTP."""

import argparse
import hashlib
import http.client
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from closed_loop_framing import Phone, wait_ready
from subject_framing import episode
from training.reframing.dataset import encode_view
from training.subject import world
from training.reliable import data


def negatives(rows):
    # New synthetic exposure/texture conditions paired with genuine, licensed outside-subject photos.
    controls = [r for r in rows if r["kind"] == "other"][:8]
    for i, row in enumerate(controls):
        rng = np.random.default_rng(int(row["sha256"][:16], 16))
        with data.read_photo(row) as photo:
            texture = np.asarray(photo.resize((480, 360)), dtype=np.float32)
        dark = np.clip(
            texture * ((10 + i) / 255) + rng.normal(1, 1.5, (360, 480, 1)), 0, 24
        ).astype("uint8")
        # A source-specific smooth color field keeps blank frames distinct across splits.
        color = rng.integers(60, 145, size=3)
        ramp_x = np.linspace(0, rng.uniform(-20, 35), 480)[None, :, None]
        ramp_y = np.linspace(0, rng.uniform(-20, 35), 360)[:, None, None]
        wall = (color + ramp_x + ramp_y).astype("uint8")
        for label, img in [("low_light", dark), ("no_subject", wall)]:
            yield (
                f"{label}-{i}",
                label,
                encode_view(Image.fromarray(img), (0, 0, 480, 360), (4, 3)),
            )
    for row in rows:
        if row["kind"] != "other":
            continue
        with data.read_photo(row) as photo:
            yield row["id"], "outside", encode_view(photo, (0, 0, *photo.size), (4, 3))


def observe(phone, jpeg):
    body, elapsed, status = phone.observe(jpeg)
    return dict(
        response=body,
        elapsed_ms=elapsed,
        http_status=status,
        jpeg_sha256=hashlib.sha256(jpeg).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True)
    p.add_argument("--split", choices=("dev", "blind", "blind2", "b09"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--cases", choices=("all", "positive", "aux", "full", "negative"), default="all"
    )
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.part < args.parts:
        p.error("invalid shard")
    url = urlsplit(args.base_url)
    if url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1"):
        p.error("Use a loopback service")
    rows = world.manifest("blind") if args.split == "b09" else data.manifest(args.split)
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=2.5)
    phone = Phone(conn)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    try:
        wait_ready(conn)
        with tmp.open("w") as stream:

            def emit(record):
                print(
                    json.dumps(record, separators=(",", ":")), file=stream, flush=True
                )

            for i, row in enumerate(r for r in rows if r["kind"] != "other"):
                if args.cases == "negative" or i % args.parts != args.part:
                    continue
                with data.read_photo(row) as photo:
                    aspect, poses = world.starts(row)
                    if args.cases != "aux":
                        for key, view in poses.items():
                            if args.cases == "full" and key != "full":
                                continue
                            trace = episode(
                                phone,
                                row,
                                photo,
                                aspect,
                                key,
                                view,
                                "follow",
                                args.model,
                            )
                            trace["split"] = args.split
                            emit(trace)
                    if args.cases in ("all", "aux"):
                        events = []
                        for v in data.jitter(row):
                            e = observe(phone, encode_view(photo, v, aspect))
                            events.append(dict(view=v, **e))
                        emit(
                            dict(
                                id=row["id"],
                                model=args.model,
                                split=args.split,
                                start="jitter",
                                events=events,
                            )
                        )
            if args.cases in ("all", "aux", "negative"):
                for i, (key, kind, jpeg) in enumerate(negatives(rows)):
                    if i % args.parts == args.part:
                        emit(
                            dict(
                                id=key,
                                model=args.model,
                                split=args.split,
                                start="reject",
                                kind=kind,
                                events=[observe(phone, jpeg)],
                            )
                        )
        tmp.replace(args.output)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
