"""Drive the B09 phone from raw v1 responses, scoring the visible annotated subject."""

import argparse
import hashlib
import http.client
import json
from pathlib import Path
from urllib.parse import urlsplit

from closed_loop_framing import Phone, wait_ready
from training.reframing.closed_loop import MAX_OBSERVATIONS
from training.reframing.dataset import encode_view
from training.subject.world import (
    manifest,
    move,
    pixel_box,
    read_photo,
    starts,
    visible,
)


def episode(phone, row, photo, aspect, start, view, arm, model):
    events = []
    subject = pixel_box(row)
    for i in range(MAX_OBSERVATIONS):
        jpeg = encode_view(photo, view, aspect)
        response, elapsed, status = phone.observe(jpeg)
        signal = response.get("direction", "no_guidance")
        repeated_stop = (
            events
            and events[-1]["signal"] == signal
            and signal in ("hold", "no_guidance")
        )
        final = repeated_stop or i == MAX_OBSERVATIONS - 1
        after = view if final or arm == "stay" else move(photo.size, view, signal)
        events.append(
            dict(
                view=view,
                after=after,
                visible=visible(subject, view),
                next_visible=visible(subject, after),
                signal=signal,
                response=response,
                elapsed_ms=elapsed,
                http_status=status,
                jpeg_sha256=hashlib.sha256(jpeg).hexdigest(),
            )
        )
        view = after
        if final:
            break
    return dict(
        id=row["id"],
        author=row["author_id"],
        kind=row["kind"],
        split=row["split"],
        model=model,
        arm=arm,
        start=start,
        aspect=aspect,
        events=events,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-url", required=True)
    cli.add_argument("--split", choices=["dev", "blind"], required=True)
    cli.add_argument("--arm", choices=["follow", "stay"], required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    url = urlsplit(args.base_url)
    if url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1"):
        cli.error("Use the loopback HTTP service")
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=2.5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".jsonl.partial")
    try:
        phone = Phone(conn)
        wait_ready(conn)
        with partial.open("w") as f:
            for row in manifest(args.split):
                with read_photo(row) as photo:
                    aspect, poses = starts(row)
                    for key, view in poses.items():
                        trace = episode(
                            phone, row, photo, aspect, key, view, args.arm, args.model
                        )
                        print(
                            json.dumps(trace, separators=(",", ":")), file=f, flush=True
                        )
        partial.replace(args.output)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
