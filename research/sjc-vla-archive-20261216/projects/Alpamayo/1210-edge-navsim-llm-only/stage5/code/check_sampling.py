"""Verify exact source counts and epoch, rank, and tail behavior on the actual rosters."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from sampling import SOURCES, epoch_order, exposure_counts, pool_indices
from screen import STAGE, digest, read, write


def check_roster(run):
    receipt = read(run / "roster-accepted.json")
    roster = run / "roster.json"
    if digest(roster) != receipt["roster_sha256"]:
        raise ValueError(f"Unexpected roster hash at {run}")
    rows = read(roster)
    pools = pool_indices(rows)
    counts = exposure_counts(pools)
    assert counts == receipt["per_epoch_by_source"] and len(rows) == receipt["unique_pool_rows"]
    seed = receipt["sampler_seed"]
    labels = np.empty(len(rows), dtype=np.int8)
    for group, source in enumerate(SOURCES):
        labels[pools[source]] = group

    schedules = []
    recoveries = []
    cycles, carry = divmod(counts["NAVSIM"], len(pools["NAVSIM"]))
    for epoch in (0, 1):
        order = epoch_order(pools, seed, epoch)
        assert np.array_equal(order, epoch_order(pools, seed, epoch))
        assert labels[order[-1]] == 1
        picked = [order[labels[order] == group] for group in range(3)]
        assert dict(zip(SOURCES, map(len, picked), strict=True)) == counts
        for i in range(cycles):
            nav_length = len(pools["NAVSIM"])
            assert np.array_equal(np.sort(picked[0][i * nav_length:(i + 1) * nav_length]), pools["NAVSIM"])
        if carry:
            assert np.unique(picked[0][-carry:]).size == carry
        assert np.array_equal(np.sort(picked[1]), pools["SimScale-PDM"])
        assert np.unique(picked[2]).size == counts["SimScale-Recovery"]
        schedules.append(sha256(order.astype("<i8", copy=False).tobytes()).hexdigest())
        recoveries.append(np.sort(picked[2]))
    assert schedules[0] != schedules[1]
    assert not np.array_equal(recoveries[0], recoveries[1])

    tail = receipt["tail_active"]
    padded = receipt["zero_weight_slots"]
    steps = receipt["optimizer_steps_per_epoch"]
    assert steps * 96 == sum(counts.values()) + padded
    return dict(run=str(run), epoch_sha256=schedules, navsim_full_draws_per_epoch=cycles,
                navsim_partial_draw_size=carry, recovery_without_replacement=True,
                effective_tail=tail, zero_weight_padding=padded), rows


def check_loader(run, rows):
    from accelerate.data_loader import BatchSamplerShard
    from alpamayo2_edge.config import Alpamayo2EdgeConfig
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import BatchSampler, SequentialSampler

    cfg = OmegaConf.load(run / "config/multicard-smoke.yaml")
    checkpoint = STAGE / "runs/dsw-smoke/checkpoint-4"
    model_cfg = Alpamayo2EdgeConfig.from_pretrained(checkpoint)
    model_cfg.name_or_path = str(checkpoint)
    dataset = instantiate(cfg.data.train_dataset, _partial_=True, _convert_="partial")(model_config=model_cfg)
    collator = instantiate(cfg.data.collator, _partial_=True, _convert_="partial")(model_config=model_cfg)
    assert rows == dataset.rows
    assert dataset.batch == 96 and len(dataset) == 192
    valid = len(dataset.order)
    groups = {
        source: index for index, source in enumerate([
            ("pdm" if "_pdm_" in rows[row][1] else "recovery") if rows[row][0] == "simscale4" else rows[row][0]
            for row in dataset.order
        ])
    }
    for source, index in groups.items():
        batch = collator([dataset[index]])
        steps = int(batch["traj_data"]["valid_steps"])
        assert steps == (64 if source == "navsim6" else 40)
        assert batch["traj_data"]["ego_future_xyz"].shape[-2] == steps
    rank_batches = [
        list(BatchSamplerShard(BatchSampler(SequentialSampler(dataset), 1, False),
                              num_processes=48, process_index=rank, split_batches=False))
        for rank in range(48)
    ]
    assert all(len(items) == 4 for items in rank_batches)
    actual = [item[0] for items in rank_batches for item in items]
    assert sorted(actual) == list(range(192))
    for start in (0, 96):
        weight = sum(dataset.row_at(i)[1] for i in range(start, start + 96))
        assert abs(weight - 96) < 1e-9
    assert all(dataset.row_at(i)[1] == 0 for i in range(valid, 192))
    dataset.set_epoch(1)
    assert np.array_equal(dataset.order, epoch_order(dataset.pools, 42, 1))
    return dict(actual_loader_sources=sorted(groups), simulated_ranks=len(rank_batches),
                rank_microbatches=len(rank_batches[0]), physical_tail_slots=192 - valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, default=STAGE / "runs/40-40-20")
    parser.add_argument("--short", type=Path, default=STAGE / "runs/48card-mix-preflight")
    parser.add_argument("--check-loader", action="store_true")
    args = parser.parse_args()
    formal, _ = check_roster(args.formal)
    short, rows = check_roster(args.short)
    result = dict(status="PASS", formal=formal, multicard_smoke=short)
    if args.check_loader:
        result["loader"] = check_loader(args.short, rows)
    write(STAGE / "records" / ("sampler-loader-accepted.json" if args.check_loader else "sampler-accepted.json"), result)
    print(result, flush=True)
