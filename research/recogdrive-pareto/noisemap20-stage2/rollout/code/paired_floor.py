"""Single change to the actor scoring rollout, with the original teacher, proxy and inference."""

from pathlib import Path
from unittest.mock import patch
import argparse
import hashlib
import json
import types

HERE = Path(__file__).parent


def sig(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tuned(ckpt, arm, paths):
    import intent_grpo

    a, standard = intent_grpo.build(ckpt, arm, paths)
    h = a.action_head
    for obj in [h, h.old_policy]:
        assert (
            obj.min_sampling_denoising_std == 0.04
            and obj.min_logprob_denoising_std == 0.1
        )
        assert (
            obj.eval_min_sampling_denoising_std == 0.0001
            and obj.eval_randn_clip_value == 1
        )
        assert obj.randn_clip_value == 5
    h.min_sampling_denoising_std = 0.01
    assert h.old_policy.min_sampling_denoising_std == 0.04
    settings = {
        **standard,
        "grpo_min_sampling_denoising_std": 0.01,
        "teacher_min_sampling_denoising_std": 0.04,
        "tuning": sig(HERE / "protocol.md"),
        "intervention": sig(Path(__file__)),
    }
    return a, settings


def main(args):
    import pilot_train
    import parity

    args.root.mkdir(exist_ok=True, parents=True)
    if args.kind == "parity":
        assert args.arm in ("D0", "B")
        with patch.object(parity, "build", tuned):
            parity.check(
                types.SimpleNamespace(
                    arm=args.arm, out=args.root / f"parity-{args.arm}.json", graph=True
                )
            )
        return
    proof = args.root / ("parity-D0.json" if args.arm == "D0" else "parity-B.json")
    report = json.loads(proof.read_bytes())
    assert any(m["graph"] and m["grad_relative_l2"] < 0.004 for m in report["modes"])
    with patch.object(pilot_train, "build", tuned):
        pilot_train.train(
            types.SimpleNamespace(
                arm=args.arm, work=args.root / "train", steps=args.steps
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("kind", choices=["parity", "train"])
    parser.add_argument("arm", choices=["A", "B", "D0"])
    parser.add_argument("--steps", type=int, default=192)
    main(parser.parse_args())
