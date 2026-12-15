"""Driver placement and telemetry shared by both training schedulers."""

from collections import Counter, defaultdict
import json
from statistics import median


def driver_replicas(card_pairs, replicas):
    pairs_by_card = defaultdict(list)
    for card, pair in card_pairs:
        pairs_by_card[card].append(pair)
    leaders = {}
    for pairs in pairs_by_card.values():
        owners = [pair[0] for pair in pairs[:replicas]]
        for index, pair in enumerate(pairs):
            for lane in pair:
                leaders[lane] = owners[index % len(owners)]
    return leaders


def configure_driver(cfg, root, first_lane, base_port, size, wait_ms=0.):
    cfg["batched_driver"] = dict(
        root=str(root / f"batch-driver-{cfg['driver_device']}-{first_lane}"),
        port=base_port + first_lane * 12 + 5,
        owner=cfg["index"] == first_lane,
        size=size, wait_ms=wait_ms,
    )


def inference_window(root, begin, end):
    batches = []
    for path in sorted(root.glob("batch-driver-*/inference.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if begin <= row["started_at"] < end:
                batches.append(row)
    counts = Counter(row["size"] for row in batches)
    attempts = 0
    hits = 0
    for path in sorted(root.glob("lane-*/prefetch.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if begin <= row["started_at"] < end:
                attempts += 1
                hits += int(row["hit"])
    renderer_requests = 0
    renderer_errors = 0
    for path in sorted(root.glob("lane-*/renderer-prefetch.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if begin <= row["started_at"] < end:
                renderer_requests += 1
                renderer_errors += row["error"] is not None
    return dict(batch_counts=dict(sorted(counts.items())), decisions=sum(row["size"] for row in batches),
                median_call_seconds=median(row["inference_s"] for row in batches) if batches else None,
                prefetch_hits=hits, prefetch_rollouts=attempts,
                renderer_prefetch_requests=renderer_requests, renderer_prefetch_errors=renderer_errors)
