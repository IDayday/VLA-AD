"""Share the remaining main-seed chunks across lanes at the end of the run."""
import os
import time

from pipeline import CHUNK, predictions, publish, settings, try_lock
from prepare import WORK, read

OFFSETS = {
    "dlcecowzv1nijwr0-master-0": 0,
    "dlc1w5979ncgqbmd-master-0": 64,
    "dlcodvw972lndntg-master-0": 128,
}
TOTAL_LANES = 160


def gpu_worker(phase, lane, lanes):
    from infer import Runner

    assert phase == "main"
    node = os.environ["COMPUTE_POOL_NODE"]
    assert lanes == (32 if OFFSETS[node] == 128 else 64)
    global_lane = OFFSETS[node] + lane
    tokens, names, seeds = settings(phase)
    root = WORK/phase
    cases = read(WORK/"cases.json")
    plan = read(WORK/"tail-main.json")
    assert plan["status"] == "accepted"
    chunks = [names[i:i+CHUNK] for i in range(0,len(names),CHUNK)]
    blocks = plan["blocks"]
    assigned = blocks[global_lane::TOTAL_LANES]
    other = [block for i, block in enumerate(blocks) if i % TOTAL_LANES != global_lane]
    runner = None
    own = 0
    start = time.monotonic()
    while True:
        missing = False
        for token, indices in assigned + other:
            pending = [i for i in indices if not predictions(root,token,i).exists()]
            if not pending:
                continue
            missing = True
            with try_lock(root/"gpu-tail-lock"/token/f"{indices[0]:03d}.lock") as locked:
                pending = [i for i in pending if not predictions(root,token,i).exists()]
                if not locked or not pending:
                    continue
                if runner is None:
                    runner = Runner()
                case = cases[token]
                inputs = runner.scene(case)
                with runner.visit():
                    for i in pending:
                        rows = [runner.run(inputs,case,name,seeds) for name in chunks[i]]
                        publish(predictions(root,token,i),rows)
                        own += len(rows)
                print(phase,lane,token,pending,own,round(time.monotonic()-start,1),flush=True)
        if not missing:
            return
        time.sleep(2)
