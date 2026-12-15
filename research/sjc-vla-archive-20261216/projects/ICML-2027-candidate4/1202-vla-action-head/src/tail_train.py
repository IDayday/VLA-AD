"""Train identical direct heads with different treatments of the low-return identifiers."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

import continuous_train
from direct_actor import coordinates, trajectory_loss
from score_pack import digest
from tail_orbit import tail_objective
from train_data import utilities
from train_direct import dump


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    args, _ = parser.parse_known_args()
    binding = json.loads(args.recipe.read_text())["common"]["tail_source_sha256"]
    if binding != digest(Path(__file__).with_name("tail_orbit.py")):
        raise ValueError("The loss differs from the registered gradient calibration")
    seen = hashlib.sha256()
    teachers = hashlib.sha256()

    def step(model, critic, bank, batch, cfg, tail_rng):
        scenes, ids, feedback = batch
        rows = scenes.flatten()
        plans = model(bank.z[rows].float(), bank.mask[rows], bank.aux[rows])
        demos = bank.gt[rows]
        values = utilities(feedback, bank.has_v1, cfg.v1_weight)[0].reshape(len(rows), -1)
        matches = ids[:, None].expand(-1, 2, -1).reshape(len(rows), -1)
        actions = bank.poses[matches]
        distance = (coordinates(actions) - coordinates(demos)[:, None]).norm(dim=-1)
        teacher_at = (values - cfg.teacher_regularization * distance).argmax(dim=1)
        row = torch.arange(len(rows), device=rows.device)
        teacher_ids = matches[row, teacher_at]
        for item in (scenes, ids):
            seen.update(item.detach().cpu().contiguous().numpy().tobytes())
        teachers.update(teacher_ids.detach().cpu().contiguous().numpy().tobytes())
        bc = trajectory_loss(plans, demos)
        distillation = trajectory_loss(plans, bank.poses[teacher_ids])
        target = (1-cfg.teacher_weight)*bc + cfg.teacher_weight*distillation
        if cfg.mode == "distill":
            preference = plans.sum() * 0
            nearest = (coordinates(actions) - coordinates(plans)[:, None]).norm(dim=-1).argmin(1)
            regret = (values.amax(1) - values[row, nearest]).mean()
        else:
            with torch.autocast(device_type=plans.device.type, enabled=False):
                preference, regret = tail_objective(plans.float(), actions.float(), values.float(), matches,
                                                   cfg.mode, margin=cfg.margin, band=cfg.top_band, generator=tail_rng)
        loss = target + cfg.pref_weight * preference
        return loss, {"cloning": bc, "distill": distillation, "preference": preference, "true_nearest_regret": regret}

    continuous_train.main(step_function=step, extra_sources=("tail_train.py", "tail_orbit.py", "level_loss.py"))
    done = json.loads((args.out / "complete.json").read_text())
    source = Path(done["config"]["init"])
    dump(args.out / "tail-exposure.json", {"observed_scene_and_action_sha256": seen.hexdigest(),
        "unpermuted_teacher_ids_sha256": teachers.hexdigest(), "scene_exposures": done["scene_exposures"],
        "initial_sha256": digest(source), "final_sha256": digest(args.out / "weights.pt")})


if __name__ == "__main__":
    main()
