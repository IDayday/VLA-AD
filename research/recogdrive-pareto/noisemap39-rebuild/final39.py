"""One final NavTest evaluation after complete RL and validation-only selection."""
import json
import os
from pathlib import Path

import torch

from eval39 import validate_native
from review39 import atomic
from rl39 import load_model
from train39 import BOUNDS


def main():
    out = Path(os.environ["OUT39"])
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        torch.distributed.init_process_group(backend=os.environ.get("R39_DISTRIBUTED_BACKEND", "nccl"))
    frozen = out / "private/final-source.json"
    if rank == 0 and not frozen.exists():
        atomic(frozen, json.loads((out / "private/rl-selected-checkpoint.json").read_text()))
    if world > 1:
        torch.distributed.barrier()
    selection = json.loads(frozen.read_text())
    step = selection["step"]
    event = out / "public/final/native-test" / f"step-{step:07d}.json"
    if not event.exists():
        model = load_model(selection["checkpoint"], torch.device("cuda", local), frozen=True)
        validate_native(model, out=out, step=step, observation_packs=Path(os.environ["R39_OBSERVATION_PACKS"]),
                        bounds=BOUNDS, bank=Path(os.environ["BANK_ROOT"]), metrics=Path(os.environ["R39_TEST_METRICS"]),
                        seed=390901, stage="final", split="test")
    if rank == 0:
        result = json.loads(event.read_text())
        atomic(out / "public/final/completion.json", dict(
            status="completed", selected_step=step, selection_criterion=selection["criterion"],
            scenes=result["scenes"], native_K=1, pdms=100 * result["metric_sums"][0] / result["scenes"],
            pdms_scale="0_to_100", test_used_for_selection=False, learned_scorer=False))
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    os.umask(0o077)
    main()
