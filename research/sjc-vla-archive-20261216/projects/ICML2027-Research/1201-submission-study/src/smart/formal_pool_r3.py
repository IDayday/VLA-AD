"""Launch one worker per leased PPU and accept the complete SMART recording-by-seed grid."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from official import ROOT, sha256


HERE = Path(__file__).resolve().parent


def write(path, value):
    new = path.with_suffix(".partial")
    new.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    new.replace(path)


def run(protocol, output, ranks, smoke_receipt):
    raw_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(raw_devices) != ranks or len(set(raw_devices)) != ranks or "" in raw_devices:
        raise ValueError(f"Expected {ranks} different assigned PPUs")
    policy = json.loads(protocol.read_bytes())
    smoke = json.loads(smoke_receipt.read_bytes())
    if (smoke.get("certificate_revision"), smoke.get("status"), smoke.get("physical_ranks"),
            smoke.get("unique_real_recordings")) != ("r3", "accepted", ranks, 2):
        raise ValueError("A complete r3 acceptance receipt for both known fixtures is required")
    if len(smoke["rank_receipts"]) != ranks or any(
            sha256(Path(path)) != digest for path, digest in smoke["rank_receipts"].items()):
        raise ValueError("A linked physical-rank acceptance has changed")
    rows = json.loads((ROOT / policy["dataset"]).read_bytes())["scenarios"]
    keyset = {f"{case['token']}-{seed}" for seed in policy["draws"] for case in rows}
    if len(keyset) < ranks:
        raise ValueError("More worker processes than complete recording/seed pairs")
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    workers = []
    try:
        for rank, device in enumerate(raw_devices):
            argv = ["/bin/bash", str(HERE / "run.sh"), str(HERE / "formal_r3.py"),
                    "--protocol", str(protocol), "--output", str(output), "--rank", str(rank),
                    "--world-size", str(ranks), "--device", "cuda"]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "SMART_DEVICE": "cuda",
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
            with (logs / f"rank-{rank:02}.log").open("ab") as log:
                workers.append(subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT))
        status = [worker.wait() for worker in workers]
    except BaseException:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            worker.wait()
        raise
    if any(status):
        raise RuntimeError(f"Nonzero SMART ranks: {status}")
    key_sizes = Counter()
    sources = {}
    missing = []
    differences = []
    h = sha256(protocol)
    peak = {}
    for rank in range(ranks):
        receipt = json.loads((output / f"RANK-{rank:02}.json").read_bytes())
        if receipt["protocol_sha256"] != h:
            raise ValueError("Rank used a different protocol")
        peak[rank] = receipt["cuda_max_allocation_bytes"]
        for key, digest in receipt["cases"].items():
            source = output / "rows" / f"{key}.json"
            if sha256(source) != digest:
                raise ValueError(f"Changed SMART artifact {source}")
            key_sizes[key] += 1
            sources[key] = digest
            result = json.loads(source.read_bytes())
            if result["errors"]:
                missing.append({"run": key, "proposal_errors": result["errors"]})
            for horizon, item in result["horizons"].items():
                for endpoint, equal in item["matches_exhaustive"].items():
                    if not equal:
                        differences.append([key, horizon, endpoint])
    if set(key_sizes) != keyset or set(key_sizes.values()) != {1}:
        raise ValueError("Incomplete or repeated recording/draw coverage")
    status = "complete_with_discrepancies" if differences else "accepted"
    write(output / ("ACCEPTED.json" if not differences else "REJECTED.json"),
          {"status": status, "protocol_sha256": h, "smoke_receipt_sha256": sha256(smoke_receipt),
           "draw_units": len(sources), "recordings": len(rows),
           "sources_sha256": sources, "unequal_results": differences, "missing_native_proposals": missing,
           "ranks": ranks, "max_cuda_allocation_bytes_by_rank": peak})
    if differences:
        raise ValueError("Full output receipts are available; at least one early result differs from exhaustive.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--ranks", type=int, default=16)
    cli.add_argument("--smoke-receipt", type=Path, required=True)
    args = cli.parse_args()
    if (ROOT / "results/smart") not in args.output.resolve().parents:
        cli.error("Output must stay within results/smart")
    run(args.protocol, args.output, args.ranks, args.smoke_receipt)
