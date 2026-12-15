"""Deterministic 40:40:20 epochs measured by one complete PDM pass."""

import numpy as np


SOURCES = ("NAVSIM", "SimScale-PDM", "SimScale-Recovery")


def pool_indices(rows):
    pools = {name: [] for name in SOURCES}
    for index, row in enumerate(rows):
        if row[0] in ("navsim6", "navsim4"):
            source = "NAVSIM"
        elif row[0] == "simscale4" and "_pdm_" in row[1]:
            source = "SimScale-PDM"
        elif row[0] == "simscale4" and "_recovery_" in row[1]:
            source = "SimScale-Recovery"
        else:
            raise ValueError(f"Unexpected source in the mixed roster: {row[:2]}")
        pools[source].append(index)
    result = {key: np.asarray(value, dtype=np.int64) for key, value in pools.items()}
    exposure_counts(result)
    return result


def exposure_counts(pools):
    nav, pdm, recovery = (len(pools[key]) for key in SOURCES)
    if not nav or not pdm or pdm % 2 or recovery < pdm // 2:
        raise ValueError("40:40:20 needs nonempty NAVSIM, an even PDM pool, and at least half as many Recovery rows")
    return dict(zip(SOURCES, (pdm, pdm, pdm // 2), strict=True))


def epoch_order(pools, seed, epoch):
    """Shuffle the source interleave independently of the per-source permutations."""
    counts = exposure_counts(pools)
    source_rng, nav_rng, pdm_rng, recovery_rng = [
        np.random.default_rng(stream) for stream in np.random.SeedSequence([seed, epoch]).spawn(4)
    ]
    nav = pools["NAVSIM"]
    cycles, tail = divmod(counts["NAVSIM"], len(nav))
    nav_rows = [nav_rng.permutation(nav) for _ in range(cycles)]
    if tail:
        nav_rows.append(nav_rng.permutation(nav)[:tail])
    supply = (
        np.concatenate(nav_rows),
        pdm_rng.permutation(pools["SimScale-PDM"]),
        recovery_rng.permutation(pools["SimScale-Recovery"])[:counts["SimScale-Recovery"]],
    )
    mix = np.empty(sum(counts.values()), dtype=np.int8)
    # Reserve one PDM slot for the boundary so exhausting PDM ends the epoch.
    mix[:-1] = np.repeat(np.arange(len(SOURCES), dtype=np.int8),
                         (counts["NAVSIM"], counts["SimScale-PDM"] - 1, counts["SimScale-Recovery"]))
    source_rng.shuffle(mix[:-1])
    mix[-1] = 1
    result = np.empty(len(mix), dtype=np.int64)
    for index, rows in enumerate(supply):
        result[mix == index] = rows
    return result
