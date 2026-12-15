"""Build the shared-queue DAG for matched three-seed A/F and ordinary evaluation."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "frozen/workflow_v1"
sys.path.insert(0, str(KERNELS))
from b21_common_v1 import B22, read, ref, save, stamp

POOL = Path("/mnt/workspace/compute-pool")
TASKS = POOL / "pools/main/tasks"
CODE = ROOT / "code"
GATE = "b23_workflow_real16_v1"
DSW = ROOT / "engineering/workflow_dsw_v2/DSW_ACCEPTANCE.json"
SEEDS = (20261026, 20261027, 20261028)


def submit(task, command, *, after=(), needs=(), files=(), priority=23, gpus=16, cpus=80, mem=400, exclusive=False):
    if (TASKS / (task + ".json")).exists():
        return task
    args = [str(POOL / "bin/pool"), "submit", "--id", task, "--group", "b23_workflow_v1",
            "--gpus", str(gpus), "--cpus", str(cpus), "--mem-gb", str(mem), "--priority", str(priority),
            "--timeout-seconds", "43200", "--stall-seconds", "1800"]
    if exclusive:
        args.append("--exclusive")
    for dep in after:
        args += ["--after", dep]
    for need in needs:
        args += ["--require-status", need]
    command = list(command)
    for file in dict.fromkeys([command[0], *sorted(KERNELS.glob("*.py")), *files]):
        args += ["--code", str(file)]
    args += ["--", "{python}", "-u", "-B", *map(str, command)]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    print(task, flush=True)
    return task


def make_gate():
    assert read(DSW)["status"] == "PASS_B23_DSW_WORKFLOW"
    folder = ROOT / "engineering/workflow_real16_v1"
    config = folder / "config.json"
    if not config.exists():
        cfg = read(DSW.parent / "config.json")
        cfg.update(name="B23_real16_workflow", workflow_root=str(folder), global_batch=32, engineering_only=True)
        save(config, cfg)
    submit(GATE, [CODE / "workflow_gate.py", config], files=[config, DSW], priority=7)


def prepare_bank(bank, merge):
    bank_file = ROOT / "libraries" / bank / "COMPLETE.json"
    runs = ROOT / "workflows" / bank / "v1"
    if bank == "spherical_k32":
        assert read(runs / "COMPLETE.json")["status"] == "PASS_B23_WORKFLOW_INPUTS"
        return runs, ()
    task = submit(f"b23_workflow_{bank}_prepare_v1", [CODE / "prepare_workflow.py", bank_file, runs],
                  after=[merge] if merge else [], files=[bank_file], gpus=0, cpus=8, mem=24)
    return runs, [task]


def dispatch(bank, merge):
    runs, ready = prepare_bank(bank, merge)
    selected_scripts = [CODE / "selected_policy.py", CODE / "evaluate_policy_v2.py"]
    native_prefix = B22 / "final_TEST/raw_v1/COMPLETE.json"
    working = tuple(s for s in SEEDS if bank != "spherical_k32" or s != 20261027)
    train = {}
    tune_choices = []
    tune_tasks = []
    for seed in working:
        base = f"b23_workflow_{bank}_s{seed}_"
        config = runs / f"s{seed}.json"
        wf = runs / f"s{seed}"
        name = f"B23_{bank}_s{seed}"
        known = [config] if config.is_file() else []
        train_conditions = [GATE, *ready]
        weights = []
        if bank == "spherical_k32":
            source = read(config)["reused_A"]
            w = read(source)["weights"]
            weights = ["--weights", w["path"]]
            known.extend([Path(source), Path(w["path"])])
        else:
            first = submit(base + "A_v1", [KERNELS / "b21_A_job_v3.py", "--config", config],
                           after=train_conditions, files=known)
            train_conditions = [first]
        apred = submit(base + "preview_train_tune_v1",
                     [KERNELS / "b21_prediction_v1.py", "pool", "--config", config,
                      "--population", "TRAIN_TUNE", "--processes", "2", *weights],
                     after=train_conditions, files=known, cpus=96)
        fit = submit(base + "F_v1", [KERNELS / "b21_F_job_v2.py", "--config", config],
                     after=[apred], files=known, cpus=64)
        tc = submit(base + "choices_tune_v1", [KERNELS / "b21_F_choices_v2.py", "pool", "--config", config,
                      "--population", "TUNE"], after=[fit], files=known, cpus=48, mem=180)
        train[seed] = dict(config=config, wf=wf, prefix=base, weights=weights, known=known,
                           fit=fit, preview=apred, name=name, tune=tc)
        tune_tasks.append(tc)
        tune_choices.append(wf / "F_choices/TUNE/formal/COMPLETE.json")
    if bank == "spherical_k32":
        replay = None
    else:
        replay = submit(f"b23_workflow_{bank}_tune_selected_v1",
                        [CODE / "selected_policy.py", "launch", next(iter(train.values()))["config"], "TUNE",
                         runs / "selected_TUNE_v1", *tune_choices],
                        after=tune_tasks, files=selected_scripts, cpus=160, mem=450)
    for s in train.values():
        config, wf, prefix = s["config"], s["wf"], s["prefix"]
        ev = submit(prefix + "eval_tune_v2", [CODE / "evaluate_policy_v2.py", config, "TUNE",
                     wf / "F_choices/TUNE/formal/COMPLETE.json"], after=[replay or s["tune"]],
                     files=selected_scripts, gpus=0, cpus=22, mem=45, priority=20)
        frozen = submit(prefix + "freeze_v2", [KERNELS / "b21_F_freeze_v1.py", "--config", config],
                        after=[ev], gpus=0, cpus=2, mem=2, priority=20)
        s["eval_TUNE"], s["freeze"] = ev, frozen
        preview_test = submit(prefix + "preview_test_v2",
                    [KERNELS / "b21_prediction_v1.py", "pool", "--config", config, "--population", "TEST",
                     "--conditions", native_prefix, "--processes", "2", *s["weights"]],
                    after=[frozen], files=s["known"], cpus=96)
        for pop, deps, extra in [("TRAIN", [frozen], []),
                                 ("TEST", [preview_test], ["--scene-prefix", native_prefix])]:
            s[f"choice_{pop}"] = submit(prefix + f"choices_{pop.lower()}_v2",
                    [KERNELS / "b21_F_choices_v2.py", "pool", "--config", config, "--population", pop, *extra],
                    after=deps, files=s["known"], cpus=48, mem=180)
    for pop in ("TRAIN", "TEST"):
        choices = [s["wf"] / f"F_choices/{pop}/formal/COMPLETE.json" for s in train.values()]
        after = [s[f"choice_{pop}"] for s in train.values()]
        replay = None
        if bank != "spherical_k32":
            replay = submit(f"b23_workflow_{bank}_selected_{pop.lower()}_v2",
                         [CODE / "selected_policy.py", "launch", next(iter(train.values()))["config"], pop,
                          runs / f"selected_{pop}_v1", *choices],
                         after=after, files=selected_scripts, cpus=160, mem=450)
        for s, cm, own in zip(train.values(), choices, after):
            s[f"eval_{pop}"] = submit(s["prefix"] + f"eval_{pop.lower()}_v2",
                           [CODE / "evaluate_policy_v2.py", s["config"], pop, cm], after=[replay or own],
                           files=selected_scripts, gpus=0, cpus=22, mem=65, priority=20)
    save(ROOT / "resources" / "workflow_dispatch" / f"{bank}_v2.json", dict(
         status="SUBMITTED_B23_MATCHED_WORKFLOW", bank=bank, time=stamp(), merge=merge,
         paths={str(k): {a: str(b) if isinstance(b, Path) else b for a, b in val.items()
                         if a not in ("known","weights")} for k, val in train.items()}))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--gate", action="store_true")
    p.add_argument("--bank")
    p.add_argument("--merge")
    a = p.parse_args()
    if a.gate:
        make_gate()
    if a.bank:
        dispatch(a.bank, a.merge)
