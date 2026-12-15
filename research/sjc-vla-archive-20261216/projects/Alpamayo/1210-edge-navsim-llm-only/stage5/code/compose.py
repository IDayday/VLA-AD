"""Verify the screened sources and freeze a reproducible training roster."""

import argparse
from hashlib import sha256
from math import ceil
from pathlib import Path

from sampling import exposure_counts, pool_indices
from screen import NAV_INDEX, STAGE, digest, read, write


def training_sources(data):
    navsim = read(data / "navsim-summary.json")
    simscale = read(data / "simscale-summary.json")
    if (navsim["status"], simscale["status"], simscale["navtest_parent_overlap"]) != ("PASS", "PASS", 0):
        raise ValueError("The completed data screens are required")
    groups = {}
    hashes = {"navsim-summary": digest(data / "navsim-summary.json"),
              "simscale-summary": digest(data / "simscale-summary.json")}
    for split in ("TRAIN", "TUNE"):
        path = NAV_INDEX / f"{split}.json"
        if digest(path) != navsim["old_full_index_sha256"][split]:
            raise ValueError(f"Full NAVSIM roster changed: {split}")
        full = read(path)
        if len(full) != navsim["by_split"][split]["valid_6p4s"]:
            raise ValueError(f"Unexpected number of full NAVSIM targets for {split}")
        groups[f"{split}-6p4s"] = [["navsim6", split, *row] for row in full]
    for filename, target_hash in (("navsim-4s.json", navsim["recovered_sha256"]),
                                 ("simscale-4s.json", simscale["roster_sha256"])):
        if digest(data / filename) != target_hash:
            raise ValueError(f"Screened roster changed: {filename}")
        hashes[filename] = target_hash
    short = read(data / "navsim-4s.json")
    synthetic = read(data / "simscale-4s.json")
    for split in ("TRAIN", "TUNE"):
        group = [["navsim4", *row] for row in short if row[0] == split]
        if len(group) != navsim["by_split"][split]["valid_4s"]:
            raise ValueError(f"Unexpected number of recovered targets for {split}")
        groups[f"{split}-4s"] = group
    for family in ("pdm", "recovery"):
        group = [["simscale4", *row] for row in synthetic if f"reaction_{family}_" in row[0]]
        if len(group) != simscale["by_family"][family]["selected"]:
            raise ValueError(f"Unexpected number of SimScale targets for {family}")
        groups[family] = group
    ids = [(row[1] if row[0] == "simscale4" else "navsim", row[2])
           for group in groups.values() for row in group]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicated training identity")
    return groups, hashes


def selected_rows(groups, mode):
    if mode == "multicard-smoke":
        # The smaller pools still wrap NAVSIM, sample part of Recovery and
        # produce a partially filled second update across the three nodes.
        counts = {**{name: 8 for name in groups}, "pdm": 42, "recovery": 25}
    else:
        counts = {name: len(group) for name, group in groups.items()}

    rows = []
    for name, group in groups.items():
        count = counts[name]
        if not 0 <= count <= len(group):
            raise ValueError(f"{name} request {count} is outside the screened supply {len(group)}")
        if count == len(group):
            rows.extend(group)
        else:
            ranked = sorted(group, key=lambda row: sha256(f"42/{row[1]}/{row[2]}".encode()).digest())
            rows.extend(ranked[:count])
    return rows, counts


def compose(out, mode, data=STAGE / "data", *, global_batch=96, epochs=None):
    groups, hashes = training_sources(data)
    rows, counts = selected_rows(groups, mode)
    per_source = exposure_counts(pool_indices(rows))
    total = sum(per_source.values())
    roster = out / "roster.json"
    write(roster, rows)
    steps = ceil(total / global_batch)
    if epochs is None:
        epochs = 2 if mode == "multicard-smoke" else 8
    return dict(status="PASS", mode=mode, roster=str(roster), roster_sha256=digest(roster),
                sources_sha256=hashes, number_available={key: len(value) for key, value in groups.items()},
                pool_counts=counts, unique_pool_rows=len(rows), per_epoch_by_source=per_source,
                real_samples_per_epoch=total, samples_per_full_update=global_batch,
                tail_active=total % global_batch, zero_weight_slots=steps * global_batch - total,
                optimizer_steps_per_epoch=steps, epochs=epochs, total_optimizer_steps=steps * epochs,
                warmup_steps=ceil(.04 * steps * epochs), sampler_seed=42, epoch_anchor="SimScale-PDM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=("formal", "multicard-smoke"))
    args = parser.parse_args()
    out = args.out.resolve()
    receipt = compose(out, args.mode)
    write(out / "roster-accepted.json", receipt)
    print(receipt, flush=True)
