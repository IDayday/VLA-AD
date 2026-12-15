"""Inspect the files required to resume a stage-five optimizer checkpoint."""

from stat import S_ISREG
from time import monotonic, sleep

from screen import TRANSIENT, retry


def checkpoint_files(world_size):
    rng = (["rng_state.pth"] if world_size == 1 else
           [f"rng_state_{rank}.pth" for rank in range(world_size)])
    return ["model.safetensors", "config.json", "tokenizer.json", "optimizer.pt",
            "scheduler.pt", "trainer_state.json", *rng]


def checkpoint_receipt(folder, world_size):
    files = {}
    for name in checkpoint_files(world_size):
        try:
            info = retry((folder / name).stat)
        except FileNotFoundError:
            continue
        if S_ISREG(info.st_mode) and info.st_size > 0:
            files[name] = info.st_size
    return files


def wait_for_checkpoint(folder, world_size, timeout=60):
    """Allow the shared filesystem time to expose files written by other ranks."""
    expected = set(checkpoint_files(world_size))
    deadline = monotonic() + timeout
    while True:
        try:
            files = checkpoint_receipt(folder, world_size)
        except OSError as error:
            if error.errno not in TRANSIENT or monotonic() >= deadline:
                raise
        else:
            missing = expected - files.keys()
            if not missing:
                return files
            if monotonic() >= deadline:
                raise RuntimeError(f"Incomplete checkpoint at {folder}: {', '.join(sorted(missing))}")
        sleep(1)
