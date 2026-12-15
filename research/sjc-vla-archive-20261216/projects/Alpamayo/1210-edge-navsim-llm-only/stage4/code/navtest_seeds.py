"""Full NAVTEST with a fixed variant and additional seed."""

import argparse
import json

import run_evaluation
from benchmark_inputs import EPOCH, RECORDS, ROOT, SEEDS, VARIANTS, require_worker, weights
from reeval_job import PROTOCOL, runtime, summarize_evidence
from stage2_job import STAGE, read, stamp, supervise, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seed", choices=SEEDS[1:], type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    host = require_worker(args.smoke)
    with_coc = args.variant == "coc"
    dest = weights(args.variant)
    prefix = "dsw-navtest" if args.smoke else "navtest"
    output = ROOT / "runs" / prefix / args.variant / str(args.seed)
    run_evaluation.SEL = runtime() if with_coc else STAGE.parent / "work/evaluation"

    def run():
        return run_evaluation.run(f"edge1210-frozen-{args.variant}-e04", EPOCH, dest, "TEST", output,
                                  workers_per_card=1 if args.smoke else 4, smoke=args.smoke, seed=args.seed)

    scores = run() if args.smoke else supervise("navtest", 3 * 380,
                                                lambda: sum(read(output / "progress.json")["blocks"].values()), run)
    coverage = 3 if args.smoke else 12146
    if any((scores[key]["coverage"], scores[key]["seed"]) != (coverage, args.seed) for key in ("v1", "v2")):
        raise RuntimeError("Incomplete additional-seed NAVTEST scoring")
    if (scores["gpu_processes_per_card"], scores["cpu_scorers_total"]) != ((1, 2) if args.smoke else (4, 32)):
        raise RuntimeError("Unexpected additional-seed NAVTEST concurrency")
    evidence = summarize_evidence(output, args.smoke) if with_coc else dict(coverage=coverage)
    row = dict(status="PASS", variant=args.variant, epoch=EPOCH, seed=args.seed, checkpoint=str(dest),
               node=host, pdms=scores["v1"]["value"], epdms=scores["v2"]["value"], accepted_at=stamp(),
               protocol=PROTOCOL if with_coc else "nav_anchored", acceptance=str(output / "accepted.json"), **evidence)
    write(RECORDS / f"{prefix}-{args.variant}-{args.seed}.json", row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
