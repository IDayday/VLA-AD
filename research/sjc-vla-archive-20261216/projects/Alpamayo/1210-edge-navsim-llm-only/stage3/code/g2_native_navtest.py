"""Score the G2 CoC checkpoints with the same native inference as the frozen group."""

import argparse
import json
import os
from pathlib import Path
import socket

import run_evaluation
from reeval_job import PROTOCOL, SEED, runtime, summarize_evidence
from stage2_job import ELIGIBILITY, NODES, read, stamp, supervise, write
from vit_job import EPOCHS, GROUP, RECORDS, RUNS, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epoch", type=int, choices=range(1, EPOCHS + 1))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    host = socket.gethostname()
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    elif (host not in {f"{node}-master-0" for node in NODES} or not ELIGIBILITY.is_file()
          or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 16):
        raise RuntimeError("G2 NAVTEST requires an accepted 16-card worker")

    epoch = args.epoch
    dest = checkpoint(epoch)
    training = read(RECORDS / f"train-ready-{epoch:02}.json")
    if training["status"] != "PASS" or Path(training["checkpoint"]) != dest:
        raise RuntimeError(f"Missing accepted G2 checkpoint for epoch {epoch}")
    if not args.smoke:
        preflight = read(RECORDS / f"dsw-native-epoch-{epoch:02}.json")
        fields = ("status", "epoch", "step", "checkpoint", "protocol", "seed", "coverage", "nonempty_coc", "boundaries_at_budget")
        expected_preflight = ("PASS", epoch, training["step"], str(dest), PROTOCOL, SEED, 3, 3, 0)
        if tuple(preflight[key] for key in fields) != expected_preflight:
            raise RuntimeError(f"The same-checkpoint CoC generation smoke has not passed for G2 epoch {epoch}")
    output = RUNS / "native-navtest" / (f"dsw-epoch-{epoch:02}" if args.smoke else f"epoch-{epoch:02}")
    run_evaluation.SEL = runtime()

    def run():
        return run_evaluation.run(f"{GROUP}-native-navtest", epoch, dest, "TEST", output,
                                  workers_per_card=1 if args.smoke else 4, smoke=args.smoke, seed=SEED)

    scores = run() if args.smoke else supervise(f"g2-coc-navtest-e{epoch:02}", 3 * 380,
                                                lambda: sum(read(output / "progress.json")["blocks"].values()), run)
    expected = 3 if args.smoke else 12146
    concurrency = (1, 2) if args.smoke else (4, 32)
    if any((scores[key]["coverage"], scores[key]["seed"]) != (expected, SEED) for key in ("v1", "v2")):
        raise RuntimeError(f"Incomplete G2 native CoC scoring at epoch {epoch}")
    if (scores["gpu_processes_per_card"], scores["cpu_scorers_total"]) != concurrency:
        raise RuntimeError(f"Unexpected G2 native scoring concurrency at epoch {epoch}")

    evidence = summarize_evidence(output, args.smoke)
    if args.smoke and (evidence["nonempty_coc"], evidence["boundaries_at_budget"]) != (expected, 0):
        raise RuntimeError(f"CoC must be nonempty and end naturally in each smoke scene: {evidence}")
    row = dict(status="PASS", epoch=epoch, step=training["step"], checkpoint=str(dest), eval_node=host,
               seed=SEED, pdms=scores["v1"]["value"], epdms=scores["v2"]["value"], protocol=PROTOCOL,
               eval_seconds=scores["seconds"], observed_scoring_overlap=scores["observed_scoring_overlap"],
               acceptance=str(output / "accepted.json"), generated_coc=str(output / "coc"), accepted_at=stamp(),
               **evidence)
    prefix = "dsw-native" if args.smoke else "navtest"
    write(RECORDS / f"{prefix}-epoch-{epoch:02}.json", row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
