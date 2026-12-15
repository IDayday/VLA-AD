"""Record inclusive quota crossings using the same read-only sample as the public watcher."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, "/mnt/workspace/codex-quota-monitor")
import watch

RECORDS = Path(__file__).resolve().parents[1] / "records"
SOCKET = Path(os.environ.get("CODEX_HOME") or watch.DEFAULT_CODEX_HOME) / "app-server-control/app-server-control.sock"


async def main(threshold, record):
    previous = None
    account = None
    failures = 0
    while True:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            sample = await asyncio.wait_for(watch.query(SOCKET), timeout=15)
        except (OSError, TimeoutError, watch.QueryError) as error:
            failures += 1
            if failures >= 3:
                print(json.dumps({"utc": now, "event": "query_failed", "kind": type(error).__name__}), flush=True)
                return 3
        else:
            failures = 0
            if previous is not None and sample.account_id != account:
                print(json.dumps({"utc": now, "event": "account_changed"}), flush=True)
                return 4
            if previous != sample.remaining or sample.remaining <= threshold:
                row = {"utc": now, "remaining": sample.remaining, "resets_utc": sample.resets_at_utc,
                       "event": "wind_down" if sample.remaining <= threshold else "monitoring"}
                with (RECORDS / record).open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                if sample.remaining <= threshold:
                    print(json.dumps(row), flush=True)
                    return 0
            previous, account = sample.remaining, sample.account_id
        await asyncio.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, choices=range(1, 101), default=60)
    parser.add_argument("--record", choices=("quota-resume-samples.jsonl", "quota-45-samples.jsonl"), default="quota-resume-samples.jsonl")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.threshold, args.record)))
