"""Synthetic rollover, retention and model-selection tests; no driving scores."""
import os, json, tempfile
from pathlib import Path
import torch
from cadence import epochs

assert epochs(49) == (1, 5, 20, 49)
assert epochs(100)[-1] == 100
assert epochs(200) == (
    1,
    5,
    20,
    50,
    100,
    110,
    120,
    130,
    140,
    150,
    160,
    170,
    180,
    190,
    200,
)
assert epochs(222)[-3:] == (210, 220, 222)
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    os.environ["P1"] = tmp
    import retain, evaluate_retained as evaluator

    name = "D0-19"
    task = d / "formal" / name
    src = task / "checkpoints"
    src.mkdir(parents=True)
    (task / "config.json").write_text(
        json.dumps(dict(steps=2, arm="D0", seed=19, epochs=200, probe=False))
    )

    def entry(n, val, target, score=None):
        with (task / "progress.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        phase="epoch",
                        epoch=n,
                        step=n * 2,
                        metrics={"val/loss_epoch": val},
                    )
                ),
                file=f,
            )
        torch.save(
            dict(
                epoch=n - 1,
                global_step=n * 2,
                state_dict={"example": torch.tensor([n])},
                loops={"counter": n},
                optimizer_states=[{}],
                lr_schedulers=[{}],
            ),
            target,
        )
        if score is not None:
            report = d / "curves" / str(n) / name / "report.json"
            report.parent.mkdir(parents=True)

            def data(v):
                return dict(
                    solo={"PDMS": v, "F": 1 - v},
                    control={"keys": 1, "scenes": 128, "paired": {"both_correct": v}},
                    coverage={"0-64": {"classes": 1 - v}},
                )

            report.write_text(json.dumps({"1-0": data(score), "2-0": data(1 - score)}))
        assert not retain.track(name)

    base = d / "sota" / name
    best = src / "best-epoch=99-step=200.ckpt"
    last = src / "last.ckpt"
    entry(100, 0.5, best, 0.4)
    old = retain.load(base / "index.json")["best"]["val_loss"]
    best.unlink()
    entry(110, 0.6, last)
    count, jobs = evaluator.pending([name], 200, True)
    assert count == 8 and list(jobs) == [110]
    ck = jobs[110][0][1]
    assert retain.inspect(ck, 110, 2)
    entry(111, 0.3, last)
    assert (
        retain.inspect(ck, 110, 2)
        and retain.digest(base / old["file"]) == old["sha256"]
    )
    assert 111 not in evaluator.pending([name], 200, False)[1]
    entry(120, 0.3, last, 0.7)
    ids = retain.load(base / "index.json")
    assert ids["best"]["val_loss"]["epoch"] == 111
    assert (
        ids["best"]["dev_solo_PDMS"]["epoch"] == 120
        and ids["best"]["dev_solo_F"]["epoch"] == 100
    )
    assert len(ids["pending"]) == 0
    stale = src / "bad.ckpt"
    stale.write_bytes(b"partial")
    try:
        retain.archive(stale, base, 130, 2, True)
    except Exception:
        pass
    else:
        raise AssertionError("incomplete checkpoint accepted")
    assert not list(base.glob("epoch130*.json"))
    print(
        "PASS: schedule, held-out independence, tie, rollover, incomplete write and off-grid best"
    )
