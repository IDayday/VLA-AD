"""Submit the standard dual-score evaluator with an integrated primary-seed loss stream."""
import math
from pathlib import Path
from statistics import fmean

from campaign import ROOT, RECORDS, SEED, STAGE, TASK, eval_key, require_node, source
from poollib.common import atomic, read
from verify_frozen import verify

BATCH4 = TASK.parent/"1127-batch4-edge-navsim-posttraining"
LOSS_FIELDS = ("future_traj_ce", "expert_diffusion")


def eval_dependencies():
    return [ROOT/"evaluation.py", ROOT/"generation.py", STAGE/"loss/measure.py",
            STAGE/"loss/data.json", RUN_CONFIG, TASK/"code/generation.py", TASK/"code/score_stream.py",
            BATCH4/"selection/code"/"run_evaluation.py", BATCH4/"selection/code"/"generation.py",
            BATCH4/"selection/code"/"visuals.py"]


RUN_CONFIG = STAGE/"runs/navtrain-b64-e06/config.yaml"


def runtime(combined):
    home = ROOT/("runtime-combined" if combined else "runtime-standard")
    (home/"code").mkdir(parents=True, exist_ok=True)
    (home/"runtime/mpl").mkdir(parents=True, exist_ok=True)
    for link, target in {
        home/"index": BATCH4/"selection/index",
        home/"code/generation.py": ROOT/"generation.py" if combined else TASK/"code/generation.py",
        home/"code/score_stream.py": TASK/"code/score_stream.py",
    }.items():
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except FileExistsError:
            assert link.resolve() == target
    return home


def evaluate(epoch, seed, smoke=False):
    import run_evaluation

    if not smoke:
        require_node()
    assert (epoch, seed) != (6, SEED) or smoke
    assert seed in (SEED, SEED+1, SEED+2)
    combined = seed == SEED
    out = ROOT/("smoke-eval" if smoke else "eval")/eval_key(epoch, seed)
    path = source(epoch)
    frozen = verify(TASK.parent/"public/models/Alpamayo2-Edge", path) if not smoke else None
    run_evaluation.SEL = runtime(combined)
    scores = run_evaluation.run("edge-frozen-vision", epoch, path, "TEST", out,
                                workers_per_card=1 if smoke else 4, smoke=smoke, seed=seed)
    coverage = 3 if smoke else 12146
    assert scores["identity"]["checkpoint"] == str(path)
    assert scores["identity"]["seed"] == seed and scores["identity"]["candidates"] == 1
    assert scores["identity"]["observation_sha"] == read(STAGE/"loss/data.json")["navtest_sha"]
    for key, metric in (("v1", "PDMS"), ("v2", "ePDMS")):
        value = scores[key]
        assert (value["seed"], value["coverage"], value["metric"]) == (seed, coverage, metric)
        assert 0 <= value["value"] <= 100
    receipt = dict(status="PASS", epoch=epoch, seed=seed, coverage=coverage,
                   pdms=scores["v1"]["value"], epdms=scores["v2"]["value"],
                   acceptance=str(out/"accepted.json"), checkpoint=str(path),
                   seconds=scores["seconds"], frozen=frozen)
    if combined:
        expected = {row[0] for row in read(STAGE/"loss/data/TEST.json")}
        if smoke:
            expected.intersection_update(row[0] for row in read(BATCH4/"selection/index/TEST.json")[:3])
        losses = {}
        for block in sorted((out/"loss").glob("*.json")):
            rows = read(block)
            assert not losses.keys() & rows.keys()
            losses.update(rows)
        assert expected and losses.keys() == expected
        assert all(len(row)==2 and all(math.isfinite(x) and x >= 0 for x in row) for row in losses.values())
        means = {name:fmean(row[i] for row in losses.values()) for i,name in enumerate(LOSS_FIELDS)}
        atomic(out/"losses.json", dict(status="PASS", fields=LOSS_FIELDS, coverage=len(expected),
                manifest=read(STAGE/"loss/data.json")["manifests"]["TEST.json"], means=means, rows=losses))
        receipt["test_loss"] = dict(coverage=len(expected), **means, source=str(out/"losses.json"))
    atomic(RECORDS/("smoke-eval.json" if smoke else f"{eval_key(epoch, seed)}.json"), receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    evaluate(6, SEED, smoke=True)
