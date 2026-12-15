"""Download NuRec via the verified personal proxy and meter this run's traffic."""

import argparse
import asyncio
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import runpy
import socket


ROOT = Path(__file__).resolve().parents[2]
PROXY = "http://127.0.0.1:7894"
CURL = "/mnt/workspace/curl_local/bin/curl"
REPO = "https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec/resolve"
BYTES_PER_GB = 1_000_000_000
BUFFER_MARGIN = 8 * 1024**2
CHUNK = 64 * 1024


def size(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


class MeasuredProxy:
    def __init__(self, limit):
        self.limit = limit
        self.read_bytes = 0
        self.stopped = asyncio.Event()
        self.writers = set()

    def close(self):
        self.stopped.set()
        for writer in self.writers:
            writer.close()

    async def pipe(self, source, target):
        while not self.stopped.is_set():
            block = await source.read(CHUNK)
            if not block:
                return
            available = len(block) if self.limit is None else max(0, self.limit - self.read_bytes)
            self.read_bytes += len(block)
            if available:
                target.write(block[:available])
            if self.limit is not None and self.read_bytes >= self.limit:
                self.stopped.set()
                return
            await target.drain()

    async def bridge(self, client_input, client_output):
        pair = [client_output]
        self.writers.add(client_output)
        try:
            if self.stopped.is_set():
                return
            upstream_input, upstream_output = await asyncio.open_connection("127.0.0.1", 7894, limit=CHUNK)
            pair.append(upstream_output)
            self.writers.add(upstream_output)
            pumps = [asyncio.create_task(self.pipe(client_input, upstream_output)),
                     asyncio.create_task(self.pipe(upstream_input, client_output))]
            await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
            for pump in pumps:
                pump.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
        except OSError:
            pass
        finally:
            for writer in pair:
                self.writers.discard(writer)
                writer.close()


async def download(args):
    suite = runpy.run_path(str(ROOT / "bin/fetch-suite"))
    scene = runpy.run_path(str(ROOT / "bin/fetch-scene"))
    full, filtered = [suite["read_manifest"](name) for name in ("public913", "eval875")]
    if len(full) != 913 or len(filtered) != 875 or any(full.get(clip) != row for clip, row in filtered.items()):
        raise ValueError("The pinned scene manifests disagree")
    token = scene["TOKEN"].read_text().strip()
    if not token or "\r" in token or "\n" in token:
        raise ValueError("Read-only dataset credential is unavailable")
    header = f"Authorization: Bearer {token}\n".encode()
    destinations = {clip: suite["CACHE"] / f"{row['uuid']}.usdz" for clip, row in full.items()}
    sizes = {clip: int(row["bytes"]) for clip, row in full.items()}
    targets = []
    if args.scope != "geometry":
        targets.extend(reversed(filtered))
    if args.scope != "v5":
        targets.extend(clip for clip in reversed(full) if clip not in filtered)
    pending = targets.copy()
    active, failures, published = {}, {}, []
    quota_bytes = None if args.unlimited else args.limit_gb * BYTES_PER_GB
    meter = MeasuredProxy(None if quota_bytes is None else quota_bytes - BUFFER_MARGIN)
    server = await asyncio.start_server(meter.bridge, "127.0.0.1", 0, limit=CHUNK, family=socket.AF_INET)
    relay = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"

    def publish(status):
        present = {clip for clip, path in destinations.items() if size(path) == sizes[clip]}
        if status == "no_more_eligible" and present.issuperset(targets):
            status = "complete"
        values = {"state": status, "scope": args.scope, "updated_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                  "traffic_limit_bytes": quota_bytes, "proxy_connection_bytes": meter.read_bytes,
                  "verified_total": len(present), "verified_v5": len(present & filtered.keys()),
                  "personal_verified": len(published), "personal_clips": published,
                  "active": {clip: size(path) for clip, path in active.items()}, "failed": failures}
        temporary = args.output / "status.json.tmp"
        temporary.write_text(json.dumps(values, indent=2) + "\n")
        temporary.replace(args.output / "status.json")

    async def transfer(clip):
        final, expected = destinations[clip], sizes[clip]
        part = final.with_suffix(".usdz.part")
        with (ROOT / "work" / f"{clip}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            if size(final) == expected or meter.stopped.is_set():
                return
            active[clip] = part
            try:
                row = full[clip]
                url = f"{REPO}/{row['revision']}/{row['path']}"
                reason = "partial_size"
                for attempt in range(3):
                    if meter.stopped.is_set() or size(part) >= expected:
                        break
                    process = await asyncio.create_subprocess_exec(
                        CURL, "--silent", "--fail", "--location", "--retry", "0", "--continue-at", "-",
                        "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "120",
                        "--proxy", relay, "--noproxy", "", "--proto", "=https", "--proto-redir", "=https",
                        "--header", "@-", "--output", str(part), "--write-out", "%{http_code}", url,
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    result, _ = await process.communicate(header)
                    reason = f"curl_{process.returncode}_http_{result.decode().strip()}"
                    if size(part) >= expected or process.returncode not in scene["TRANSPORT_ERRORS"]:
                        break
                    await asyncio.sleep(2**attempt)
                if size(part) == expected:
                    if await asyncio.to_thread(scene["valid"], part, row):
                        part.replace(final)
                        published.append(clip)
                        print("VERIFIED", clip, len(published), flush=True)
                        return
                    reason = "lfs_checksum"
                if not meter.stopped.is_set():
                    failures[clip] = reason
                    print("INCOMPLETE", clip, reason, flush=True)
            finally:
                del active[clip]

    async def worker():
        while pending and not meter.stopped.is_set() and len(failures) < 6:
            clip = pending.pop(0)
            if size(destinations[clip]) != sizes[clip]:
                await transfer(clip)

    async def report_progress():
        while True:
            publish("running")
            await asyncio.sleep(15)

    async with server:
        reporting = asyncio.create_task(report_progress())
        quota = asyncio.create_task(meter.stopped.wait())
        jobs = asyncio.gather(*(worker() for _ in range(args.jobs)))
        try:
            await asyncio.wait([jobs, quota], return_when=asyncio.FIRST_COMPLETED)
            limit_hit = meter.stopped.is_set()
            if limit_hit:
                meter.close()
            await jobs
            publish("limit_reached" if limit_hit else ("blocked" if failures else "no_more_eligible"))
        finally:
            quota.cancel()
            reporting.cancel()
            meter.close()
            await asyncio.gather(quota, reporting, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    quota = parser.add_mutually_exclusive_group(required=True)
    quota.add_argument("--limit-gb", type=int, help="Authorized decimal GB for this run")
    quota.add_argument("--unlimited", action="store_true", help="Meter traffic with no total limit")
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3, 4))
    parser.add_argument("--scope", choices=("all", "v5", "geometry"), default="all")
    args = parser.parse_args()
    if args.limit_gb is not None and args.limit_gb < 1:
        parser.error("Supply a positive, authorized GB limit")
    if os.environ.get("HTTPS_PROXY") != PROXY:
        parser.error("Run under the verified /mnt/workspace/net-run proxy entry")
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT / "runs"):
        parser.error("Put status and usage records under the project runs directory")
    args.output.mkdir(mode=0o700)
    with (ROOT / "work/nurec-personal-budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(download(args))


if __name__ == "__main__":
    main()
