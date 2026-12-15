"""Run the published fast NavSafe evaluator with the original Edge driver."""
import argparse
from pathlib import Path
import subprocess
import time

from common import BASE, DRIVER, DRIVER_PY, NAVSAFE, REC, TASK, WORK, digest, progress, read, write

SEED = 20261122


def execute(model, checkpoint, target, name, scenes=None):
    directory = target.parent
    directory.mkdir(parents=True, exist_ok=True)
    expected = read(REC/"data.json")["base"]["model.safetensors"]
    if model != "baseline":
        proof = read(checkpoint.parent/"accepted.json")
        assert proof["status"] == "PASS"
        expected = proof["sha256"]
    assert expected == digest(checkpoint/"model.safetensors")
    config = directory/"driver.json"
    write(config, dict(group="edge", checkpoint=str(checkpoint)))
    args = [str(NAVSAFE/"fast/run"),"--driver",str(DRIVER),"--driver-python",str(DRIVER_PY),
            "--driver-config",str(config),"--seed",str(SEED),"--frames",str(19 if scenes else 1200),
            "--layout","1/1/1" if scenes else "2/2/1","--output",str(target)]
    if scenes:
        scene_list = directory/"smoke-scenes.txt"
        scene_list.write_text("\n".join(scenes) + "\n")
        args += ["--list",str(scene_list),"--audit"]
    expected_tokens = set(scenes or (p.name for p in (NAVSAFE/"data/full_test").iterdir() if p.is_dir()))
    assert len(expected_tokens) == (len(scenes) if scenes else 280)
    if not (target/"result.json").exists():
        with (directory/f"{name}.log").open("a") as log:
            child = subprocess.Popen(args, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
            try:
                progress(0,len(expected_tokens),name)
                while child.poll() is None:
                    time.sleep(8)
                    progress(len(list((target/"receipts").glob("*.json"))),len(expected_tokens),name)
                if child.returncode:
                    raise RuntimeError(f"NavSafe return code {child.returncode}. See {directory}/{name}.log")
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
    result = read(target/"result.json")
    cfg = result["config"]
    assert result["status"] == "COMPLETE" and cfg["seed"] == SEED and cfg["mode"] == "fast" and cfg["harmonizer"]
    assert cfg["driver"]["sha256"] == digest(DRIVER) and cfg["driver"]["config_sha256"] == digest(config)
    assert set(cfg["starts"]) == expected_tokens == {r["token"] for r in result["rows"]}
    assert result["harmonized"] > 0
    if scenes:
        assert all(row["calls"] > 0 and row["trajectory"] for row in result["rows"])
        assert all(row["status"] == "scored" or row["termination"] == "trace_exhausted"
                   for row in result["rows"])
    else:
        assert result["summary"]["scored"] == len(expected_tokens)
        assert [cfg[k] for k in ("lanes","renderers","drivers")] == [2,2,1] and len(cfg["devices"]) == 16
    record = dict(status="PASS",checkpoint=str(checkpoint), checkpoint_sha256=expected,seed=SEED,
                  coverage=len(expected_tokens), summary=result["summary"],result=str(target/"result.json"))
    write(directory/f"{name}-accepted.json",record)
    progress(len(expected_tokens),len(expected_tokens),name)
    print(record,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model",choices=["baseline","e1","e2","e3","e4"])
    p.add_argument("--attempt",default="v1")
    args = p.parse_args()
    directory = WORK/"navsafe"/args.model/args.attempt
    cp = BASE if args.model=="baseline" else WORK/"train"/f"epoch-{int(args.model[1]):02d}"/"native"
    if args.model == "baseline":
        execute(args.model,cp,directory/"smoke","smoke",["03b66343e1ac5d68"])
    execute(args.model,cp,directory/"evaluation","full")


if __name__ == "__main__":
    main()
