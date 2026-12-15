"""Run a true paired-source command and real gradient before formal matched labeling."""

import numpy as np
import torch

from anchor_explore import TASK, read, unchanged
from bc_expand import atomic_file, bind
from offset_selector_actor import BANK, OffsetPolicy, causal_features, choose, paths
from offset_selector_pack import EXTERNAL, actual_capture, certified, natural
from offset_selector_train import ACTOR, ROOT, SEEDS, fit_models, normalization, register
from navhard_six_drivor_actor import DrivoRCommittee


def real_case():
    torch.set_num_threads(1)
    root, controls = register("smoke")
    forecasts = EXTERNAL / "fit/forecasts.json"
    physical = read(forecasts)
    files = actual_capture("fit", physical["true_features"])
    paired = physical["exact_observation_binding"][:8]
    ix = [i["capture_row"] for i in paired]
    moved_features = {k: np.load(p, allow_pickle=False, mmap_mode="r")[ix, 1] for k, p in files.items()}
    z = torch.from_numpy(moved_features["z"]).view(torch.bfloat16)
    q = torch.from_numpy(moved_features["q"]).view(torch.bfloat16)
    aux = torch.from_numpy(moved_features["aux"])
    with np.load(certified(physical["commands"]), allow_pickle=False) as f:
        if ix != f["indices"][:8].tolist():
            raise ValueError("Mismatched actual command manifest")
        commands = np.stack([f[k][:8, 1] for k in BANK], axis=1)
    native = [read(forecasts.parent / "native-scores" / (r["sides"]["moved"]["token"]+".json")) for r in paired]
    current = np.asarray([[r["policy_scores"]["moved"][k]["source_Diagnostic_noEC"] for k in BANK] for r in native])
    names = [record["recording"] for record in paired]
    array, _ = natural("fit")
    array.update({"moved_causal": causal_features(z, commands, aux).numpy(), "moved_idm": 100*current,
                  "moved_shift_m": np.asarray([r["recorded_physical_offset_m"] for r in native], dtype=np.float32)})
    center, std = normalization(array)
    network = fit_models(array, "offset-idm", center, std, 2)
    weights = []
    for seed, head in zip(SEEDS, network, strict=True):
        file = root / f"{seed}.pt"
        atomic_file(file, lambda stream: torch.save(head.state_dict(), stream))
        weights.append(bind(file))
    rule = {"mode": "learned-gain", "estimated_shift_m": .25, "estimated_idm_gain": 0.}
    settings = root / "engineering-actor.json"
    unchanged(settings, {"bank": list(BANK), "committee": controls["committee"], "committee_program": controls["committee_program"],
                         "models": weights, "features": {"mean": center.tolist(), "std": std.tolist()},
                         "rule": rule, "selector_actor": bind(ACTOR), "engineering_only": True})
    committee = DrivoRCommittee(controls["committee"])
    policy = OffsetPolicy(settings, committee=committee)
    modes = []
    with torch.inference_mode():
        for k in range(len(ix)):
            x = (z[k:k+1],q[k:k+1],aux[k:k+1])
            replay = paths(committee, *x)
            if not np.array_equal(replay[0].view(np.uint32), commands[k].view(np.uint32)):
                raise ValueError("The engineering replay changed a real physical complete command")
            mode = choose(policy.infer(causal_features(x[0], replay, x[2])), rule)
            result = policy(*x).numpy()
            if not np.array_equal(result.view(np.uint32), replay[:, mode[0]].view(np.uint32)):
                raise ValueError("Live actor emitted a trajectory outside its exact currently observed bank")
            modes.append(int(mode[0]))
    unchanged(root / "engineering-complete.json", {
        "own_actual_entry": bind(settings), "smoke_true_observations": len(ix), "recordings": len(set(names)),
        "real_native_action_labels_used_on_true_shifted_observations": True, "train_steps_per_seed": 2,
        "all_candidate_bitwise_parity": len(ix)*3, "chosen_full_actor_bitwise_parity": len(ix), "chosen_index": modes,
        "not_a_source_scientific_claim": True, "not_using_unmatched_parent_controls": True,
    })
    print("true same-frame source",len(ix),"chosen",modes,flush=True)


if __name__ == "__main__":
    real_case()
