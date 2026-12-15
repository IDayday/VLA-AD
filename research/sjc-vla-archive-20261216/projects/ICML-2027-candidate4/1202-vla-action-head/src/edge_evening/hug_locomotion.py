"""Apply the passed source-only nonnegative-speed projection to the real HUG controller input."""

import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import json
from pathlib import Path

import numpy as np
import torch


TASK = Path(__file__).resolve().parents[2]
STUDY = TASK / "runtime/edge-local-locomotion"
PACKAGE = STUDY / "deployment"
ALIAS = "local-nonnegative-if-forward"
POLICIES = TASK / "runtime/edge-evening/policies"
HOME = POLICIES / ALIAS
BASE = POLICIES / "local-nominee/isolated/policy.json"
MAIN = "behavior-pull-e80-r400"
DIRECT = "drivor-mean"
FROZEN = Path(__file__).with_name("hug_fixed_readout.py")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if read(path) != value:
            raise ValueError(f"Frozen rollout entry changed at {path}")
    else:
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def import_from(name, path):
    spec = spec_from_file_location(name, path)
    item = module_from_spec(spec)
    spec.loader.exec_module(item)
    return item


def prepare():
    import physical
    import local_locomotion as study

    passed = STUDY / "paired.json"
    receipt = read(passed)
    a = STUDY / "full-A.json"
    if (receipt["status"] != "SOURCE_PRESERVATION_PASSED" or receipt["frozen"] != sha(STUDY / "freeze.json")
            or (read(a)["rows"], read(a)["recordings"]) != (72075, 85)):
        raise ValueError("The full-source physical condition has not passed its earlier registered rule")
    contents = ["import numpy as np\nimport torch\n", f"BACKWARD={study.BACKWARD!r}\nFORWARD_SUM={study.FORWARD_SUM!r}\n"]
    contents.extend(inspect.getsource(fn) for fn in (physical.wrap, physical.inverse_controls, physical.integrate, study.chords, study.triggers))
    module = PACKAGE / "physical_primitives.py"
    PACKAGE.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join(contents)
    if module.is_file() and module.read_text() != text:
        raise ValueError("Changed the original physical primitives")
    if not module.is_file():
        module.write_text(text)
    assets = [a, passed, STUDY / "freeze.json", BASE, FROZEN, module, Path(physical.__file__), Path(study.__file__)]
    config = HOME / "policy.json"
    save(config, {"name": ALIAS, "assets": {str(p.relative_to(TASK)): sha(p) for p in assets},
                  "primitive_module": str(module.relative_to(TASK))})
    plugin = Path(__file__).resolve()
    save(HOME / "hug-entry.json", {"kind": "custom", "method": ALIAS, "weights": str(config), "weights_sha256": sha(config),
                                  "plugin": str(plugin), "plugin_sha256": sha(plugin)})


class Readout:
    def __init__(self, checkpoint):
        d = read(checkpoint)
        if d["name"] != ALIAS or any(sha(TASK / file) != h for file, h in d["assets"].items()):
            raise ValueError("Changed fixed conditional reconstruction or source preservation results")
        self.physical = import_from("frozen_local_kinematics", TASK / d["primitive_module"])
        self.policy = import_from("frozen_local_hug_policy", FROZEN).load_policy(BASE)

    @torch.inference_mode()
    def project(self, base, anchor, aux):
        *_, flags = self.physical.triggers(base, anchor)
        index = np.flatnonzero(flags)
        plans = base.copy()
        if len(index):
            pose = torch.from_numpy(base[index]).unsqueeze(1)
            actual = torch.from_numpy(aux[index])
            command = self.physical.inverse_controls(pose, actual, False)
            plans[index] = self.physical.integrate(command, actual, True)[:, 0].numpy()
        return plans, flags

    @torch.inference_mode()
    def __call__(self, z, q, aux):
        details = self.policy.details(z, q, aux)["options"]
        original = details[MAIN]
        output, active = self.project(original, details[DIRECT], aux.detach().cpu().numpy())
        before, _ = self.physical.chords(original)
        after, _ = self.physical.chords(output)
        self.last_rollout = {"triggered": active.tolist(),
                             "negative_segments_before": (before < self.physical.BACKWARD).sum(1).tolist(),
                             "negative_segments_after": (after < self.physical.BACKWARD).sum(1).tolist()}
        return torch.from_numpy(output)


def load_policy(checkpoint_path, device=None):
    return Readout(checkpoint_path)


def smoke():
    import physical
    import local_locomotion as study
    from capture import bound_train, past_state

    torch.set_num_threads(6)
    engine = load_policy(HOME / "policy.json")
    tokens, _, _, _, (base, anchor) = study.cohort("confirm")
    truth = study.triggers(base, anchor)[-1]
    wanted = np.r_[np.flatnonzero(truth)[:4], np.flatnonzero(~truth)[:4]]
    source, rows, _, proof = bound_train("sft-g2", "confirm", study.BASE / "frozen-policy.json")
    index = {k: i for i, k in enumerate(source.tokens.astype(str))}
    take = np.asarray([index[k] for k in tokens[wanted]])
    obs = source.gather(take)
    state = torch.from_numpy(past_state(rows[take]))
    options = engine.policy.details(obs["z"], obs["query"], state)["options"]
    p, q = options[MAIN], options[DIRECT]
    _, _, _, active = study.triggers(p,q)
    if not np.array_equal(active, truth[wanted]) or int(active.sum()) != 4:
        raise ValueError("The real held-out capture did not reproduce the physical gate")
    expected = p.copy()
    aux = state[active]
    expected[active] = physical.integrate(physical.inverse_controls(torch.from_numpy(p[active])[:, None], aux, False), aux, True)[:,0].numpy()
    actual = engine(obs["z"], obs["query"], state).numpy()
    if not np.array_equal(actual.view(np.uint32), expected.view(np.uint32)) or not np.array_equal(actual[~active].view(np.uint32), p[~active].view(np.uint32)):
        raise ValueError("The packaged projector differs from the original physical computation")
    save(HOME / "heldout-parity.json", {"status": "REAL_HELDOUT_BITWISE_PHYSICAL_READOUT", "source_feature_binding": proof,
                                        "rows": len(wanted), "corrected": int(active.sum()), "tokens": tokens[wanted].tolist(),
                                        "weights": sha(HOME / "policy.json"), "unchanged_remaining": int((~active).sum())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke"))
    args = parser.parse_args()
    (prepare if args.action == "prepare" else smoke)()
