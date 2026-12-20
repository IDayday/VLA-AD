"""Refit only the fixed FullR readout at pre-specified post-training endpoints."""

import argparse
from pathlib import Path
import json
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from intent_model import create
import extract
import fit_value
from single_result import config, resolve
from formal_data import order, selector, hash_file


def refresh(root, step, action, rank, probe):
    _, cfg = config(root, "FullR")
    epoch = cfg["epoch"]
    assert (cfg["mode"] == "formal" and step in (1202, 3606) and not probe) or (
        cfg["mode"] == "dry" and step == 16 and probe and action == "rows"
    )
    src = extract.P1 / "route-value" / str(epoch) / "full"
    dest = root / ("refresh-probe" if probe else "refresh") / str(step)
    path, h = resolve(root, "Refresh", step)
    if action == "rows":
        assert 0 <= rank < 16

        def current(arm, e):
            assert arm == "FullR" and e == epoch
            obj = torch.load(path, map_location="cpu", weights_only=True)
            assert (
                obj["source"] == cfg["start"]
                and obj["step"] == step
                and obj["arm"] == arm
            )
            a = create("D0", "stage2")
            a.load_state_dict(
                {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()},
                strict=True,
            )
            return a.cuda().eval(), h

        args = SimpleNamespace(
            epoch=epoch, model="FullR", out=dest, world=16, rank=rank, test=probe
        )
        with patch.object(extract, "checkpoint", side_effect=current):
            extract.generate(args)
        for kind in ("train", "held"):
            name = f"{kind}-{rank}.npz"
            with np.load(dest / name) as data, np.load(src / name) as old:
                width = len(data["row"])
                assert width == (1 if probe else len(old["row"]))
                assert str(data["sha"]) == h
                np.testing.assert_array_equal(data["row"], old["row"][:width])
                np.testing.assert_array_equal(data["keys"], old["keys"])
                for key in ["x", "pi"]:
                    np.testing.assert_allclose(
                        data[key], old[key][:width], rtol=0, atol=1e-6
                    )
        print("refresh rows verified", step, rank, flush=True)
        return
    assert action == "fit" and not probe
    training, fit = order()
    _, info = selector(src, epoch, fit)
    assert info == cfg["selector"] and not set(training) & set(fit)
    with np.load(dest / "labels.npz") as d:
        assert str(d["sha"]) == h
        np.testing.assert_array_equal(np.sort(d["row"]), np.sort(fit))
        assert d["score"].shape == (8192, 25, 9)
    if not (dest / "fit.json").exists():
        fit_value.run(dest)
    before = json.loads((src / "fit.json").read_bytes())
    after = json.loads((dest / "fit.json").read_bytes())
    assert after["generator"] == h and after["labels"] == hash_file(dest / "labels.npz")
    for key in (
        "training_hash",
        "validation_hash",
        "split",
        "logs",
        "training_frames",
        "training_calls",
    ):
        assert before[key] == after[key]
    summary = dict(
        step=step,
        original=info,
        start=cfg["start"],
        checkpoint=h,
        inputs_preserved=True,
        train_disjoint=True,
        train_slots=8192 * 25,
        supervision=8192 * 24,
        readout=hash_file(dest / "fit.json"),
        weights=[x["weights"] for x in after["seeds"]],
        code=hash_file(__file__),
    )
    f = dest / "receipt.json"
    if f.exists():
        assert json.loads(f.read_bytes()) == summary
    else:
        f.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(step, h, summary["train_slots"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("step", type=int)
    a.add_argument("action", choices=["rows", "fit"])
    a.add_argument("--rank", type=int, default=0)
    a.add_argument("--probe", action="store_true")
    refresh(**vars(a.parse_args()))
