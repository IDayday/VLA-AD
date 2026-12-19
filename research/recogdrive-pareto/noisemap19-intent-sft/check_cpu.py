"""Run from the repo with Python 3 and NumPy. Writes only to a temporary directory."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np

import bank_scan
import plot_gap

ROOT = Path(__file__).resolve().parent


def run(module, *args, extra=None):
    result = subprocess.run([sys.executable, "-B", str(ROOT / (module + ".py")), *args],
                            check=True, capture_output=True, text=True,
                            env={**os.environ, **(extra or {})})
    return result.stdout


def catalog_test(folder):
    # Tiny replica of the existing sibling IntentBank format, including a held-out log.
    (folder / "meta").mkdir()
    (folder / "COMPLETE.json").write_text(json.dumps(
        dict(complete=True, schema="navtrain-intent-8-v1")))
    rows = [dict(log=f"log{i}_a_b", token=f"frame{i}") for i in range(4)]
    manifest = folder / "meta/train103.json"
    manifest.write_text(json.dumps(rows))
    pair = bank_scan.straight_pair(12.)
    data = dict(tokens=[r["token"] for r in rows], split=[0, 0, 0, 2],
                group=[0, 1, 2, 3, 4, 5], offset=[0, 2, 3, 4, 6],
                selected=[2, 3, 2, 3, 2, 3], mask=[0, 0, 0, 1, 0, 0],
                plan=np.tile(pair, (3, 1, 1)), continuous=np.zeros((6, 10)))
    for key, value in data.items():
        np.save(folder / (key + ".npy"), value, allow_pickle=False)
    env = dict(BANK_ROOT=str(folder), LABEL_ROOT=str(folder))
    x = json.loads(run("bank_scan", "--catalog", "--limit", "7", "--draws", "64", extra=env))
    assert x["counts"] == dict(empty=1, single=1, multi=1) and x["multi_logs"] == 1
    assert len(x["G_log_equal"]) == 100 and max(x["G_log_equal"]) > 0.
    rows[3]["log"] = rows[0]["log"]
    manifest.write_text(json.dumps(rows))
    try:
        run("bank_scan", "--catalog", extra=env)
    except subprocess.CalledProcessError as error:
        assert "source log crossing folds" in error.stderr
    else:
        raise AssertionError("Log crossing folds was accepted")
    print("PASS: synthetic catalog, masks, split isolation and leakage rejection")


def main():
    if not __debug__:
        raise RuntimeError("Do not run checks with -O")
    for module in ("condition_gap", "paired_targets", "bank_scan", "paired_control", "legacy"):
        print(run(module, "--self-test").strip())
    expected = json.loads((ROOT / "synthetic_gap.json").read_text())
    actual = bank_scan.demo()
    assert len(expected["rows"]) == len(actual["rows"]) == 3
    for a, b in zip(actual["rows"], expected["rows"]):
        assert a["peak_t"] == b["peak_t"]
        np.testing.assert_allclose(a["G"], b["G"], rtol=0., atol=1.e-9)
        np.testing.assert_allclose([a["G_at_sampling_t"][str(t)] for t in bank_scan.INFERENCE],
                                   [b["G_at_sampling_t"][str(t)] for t in bank_scan.INFERENCE],
                                   rtol=0., atol=1.e-8)
    drawing = (ROOT / "synthetic_gap.svg").read_text().strip()
    assert ElementTree.fromstring(drawing).tag.endswith("svg")
    assert plot_gap.svg() == drawing
    print("PASS: published synthetic curves and SVG")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        catalog_test(folder)
        path = folder / "bank.npz"
        np.savez(path, plans=bank_scan.norm_odo(bank_scan.straight_pair(12.)),
                 labels=[2, 3], alpha_bar=bank_scan.alpha_schedule())
        r = json.loads(run("condition_gap", "--bank", str(path), "--times", "5", "12"))
        assert [v["t"] for v in r["steps"]] == [5, 12]
        y = np.tile(np.arange(8), (3, 2, 1))
        np.savez(path, executed=y, F=np.ones_like(y), support=np.ones((3,8)), group=[1,1,2])
        result = json.loads(run("paired_control", str(path)))
        assert result["paired"]["stable_two_frames"] == 3
        print("PASS: NPZ diagnostic entry points")


if __name__ == "__main__":
    main()
