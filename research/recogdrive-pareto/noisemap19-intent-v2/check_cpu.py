"""Offline CPU checks. Reads public aggregates, or synthetic inputs only."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

import audit_v1
import mf_export
import p2_bank
import report_v2
import train_v2

HERE = Path(__file__).resolve().parent


def check():
    if not __debug__:
        raise ValueError("Use python without -O")
    for p in HERE.glob("*.py"):
        ast.parse(p.read_text())
    for p in HERE.glob("*.sh"):
        subprocess.run(["bash", "-n", str(p)], check=True)
    actual = audit_v1.compute()
    expected = json.loads((HERE / "derived.json").read_text())
    def compare(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                compare(a[k], b[k])
        else:
            np.testing.assert_allclose(a, b, atol=1.e-12, rtol=1.e-12)
    compare(actual, expected)
    for m in ("bank_v2", "probe_v1", "report_v2", "mf_export", "retry_decision", "retry_oof",
              "p2_schedule", "router_lab"):
        args = [] if m in ("bank_v2", "retry_decision") else ["--self-test"]
        subprocess.run([sys.executable, "-B", str(HERE / (m+".py")), *args], check=True)
    rng = np.random.default_rng(1919)
    t = rng.random((32, 2, 25, 6))
    t[..., :3] = np.floor(8*t[..., :3])
    t[..., 3] = t[..., 3] > .1
    t[:, :, 1:9, 0] = np.arange(8)
    t[:, :, 9:, 0] = np.repeat(np.arange(8), 2)
    s = rng.random((32,8)) < .4
    s[0] = False
    a = train_v2.joint_metrics(t.transpose(1,0,2,3), [dict(support=x) for x in s], t.transpose(1,0,2,3))
    b = report_v2.compute(t, t, s)
    for k in a.keys() & b.keys():
        np.testing.assert_allclose(a[k], b[k], equal_nan=True)
    assert train_v2.ARMS == report_v2.ARMS
    item = dict(ids=np.arange(4), bins={0:[0], 1:[1,2,3]}, p=np.arange(4),
                labels=[0,1,1,1], score=np.array([.4,.3,.3,1.])[:,None])
    def picks(arm):
        u = np.random.default_rng(2)
        return np.array([train_v2.draw_target(item, arm, u) for _ in range(600)])
    x, y = picks("equal"), picks("quality")
    np.testing.assert_array_equal(x[:,1], y[:,1])
    assert (y[:,0] == 3).sum() > (x[:,0] == 3).sum()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        token = "0123456789abcdef"
        noise = mf_export.noise_for(token, 91, 16)
        mf_export.store_bank(root, token, 91, np.zeros_like(noise), np.full(8,.125), noise)
        assert p2_bank.read_export(root, token, 91)[0].shape == (128,8,3)
        try:
            p2_bank.read_export(root, token, 137)
            raise AssertionError("Unexpected seed accepted")
        except ValueError:
            pass
        # Run the shell archive path from raw synthetic inputs, including an empty frame.
        rows = []
        (root/"roads").mkdir()
        for i in range(3):
            z = np.zeros((3,8,3), dtype="f")
            z[1,:,0] = np.arange(1,9)*2.
            rows.append(dict(token=str(i).zfill(16), idx=i, log=f"s{i}_a_b", gt=z[-1].tolist()))
            track = np.zeros((3,41,3))
            track[:,5::5] = z
            score = np.ones((3,7))
            if i == 1:
                score[:2] = 0.
            np.savez(root/"roads"/f"{i}.npz", p=z, x=track, score=score,
                     F=score[:,1] > .99, source=np.arange(3))
        (root/"samples.json").write_text(json.dumps(dict(natural=rows, turn=[], pilot=[], fit=[],
                                                          cal=rows, eval=[])))
        env = dict(os.environ, LAST=temp, WORK=temp, PILOT82=temp, LIMIT="")
        for task in ("tokens", "archive"):
            subprocess.run(["bash", str(HERE/"p2_pipeline.sh"), task, "cal"], env=env, check=True)
        result = json.loads((root/"cal-archive-search.json").read_text())
        assert result["reference"]["empty"]["frames"] == 1
        assert result["arms"]["uniform"]["frame_counts"]["repeat_strict_any"] == 0
    print("PASS: public recomputation, v2 training/report parity, sampler, MF bridge and archive pipeline")


if __name__ == "__main__":
    check()
