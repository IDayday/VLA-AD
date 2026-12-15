"""Verify the accepted nCoC path and 40-step masks with a real saved model."""

from pathlib import Path
from types import MethodType

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from joint import JointModel
from partial_joint import PartialJointModel
from screen import read, write
from source_data import ROOT as STAGE
from stage5_state import checkpoint_files, checkpoint_receipt
from verify_frozen import verify


def on_device(value, device):
    if isinstance(value, dict):
        return {key: on_device(item, device) for key, item in value.items()}
    return value.to(device) if isinstance(value, torch.Tensor) else value


def run_one(model, dataset, collator, index):
    inputs = on_device(collator([dataset[index]]), model.device)
    torch.manual_seed(720)
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        result = model(**inputs)
    derivatives = torch.autograd.grad(result.loss, (result.supervised_logits, result.logits), retain_graph=True)
    steps = int(inputs["traj_data"]["valid_steps"])
    if steps == 40 and torch.count_nonzero(derivatives[1][:, 40:]):
        raise ValueError("The masked expert suffix received a loss derivative")
    names = ("vlm.model.language_model.layers.0.input_layernorm.weight",
             "expert.action_out_proj.weight")
    params = dict(model.named_parameters())
    gradients = torch.autograd.grad(result.loss, [params[name] for name in names])
    if not all(torch.isfinite(g).all() and torch.count_nonzero(g) for g in gradients):
        raise ValueError("Missing finite language or expert parameter gradients")
    output = (result.loss, result.vlm_ce, result.expert_diffusion,
              result.supervised_logits, result.logits[:, :steps], *derivatives)
    return [value.detach().float().cpu() for value in output], [g.detach().float().cpu() for g in gradients]


def errors(a, b):
    for left, right in zip(a, b, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    return [float((left - right).abs().max()) for left, right in zip(a, b, strict=True)]


def main():
    checkpoint = STAGE / "runs/dsw-smoke/train/checkpoint-4"
    cfg = OmegaConf.load(STAGE / "runs/dsw-smoke/config/smoke.yaml")
    model = PartialJointModel.from_pretrained(
        str(checkpoint), dtype="float32", attn_implementation="sdpa", training_stage="joint",
        qk_gradient_layout=False, require_complete_weights=True,
    ).to("cuda").train()
    dataset = instantiate(cfg.data.train_dataset, _partial_=True, _convert_="partial")(model_config=model.config)
    collator = instantiate(cfg.data.collator, _partial_=True, _convert_="partial")(model_config=model.config)
    complete_new = run_one(model, dataset, collator, 2)
    model._forward_joint = MethodType(JointModel._forward_joint, model)
    complete_old = run_one(model, dataset, collator, 2)
    old_repeat = run_one(model, dataset, collator, 2)
    del model._forward_joint
    complete_errors = errors(complete_new[0], complete_old[0])
    repeat_errors = errors(complete_old[0], old_repeat[0])
    parameter_errors = dict(
        stage5_vs_original=[float((a - b).abs().max()) for a, b in zip(complete_new[1], complete_old[1], strict=True)],
        repeated_reference=[float((a - b).abs().max()) for a, b in zip(complete_old[1], old_repeat[1], strict=True)],
    )

    partial_initial = run_one(model, dataset, collator, 0)
    original_fuse = model._fuse_training_trajectories
    original_expert = model.masked_expert

    def change_dummy_ids(ids, trajectory):
        result = original_fuse(ids, trajectory)
        invalid = ids.eq(model.config.traj_ids["future_pad"]).nonzero(as_tuple=True)[1][80:]
        result[:, invalid] = model.config.traj_ids["future_id0"] + 127
        return result

    def change_dummy_actions(action, *args):
        varied = action.clone()
        varied[:, 40:] = 31.5
        return original_expert(varied, *args)

    model._fuse_training_trajectories = change_dummy_ids
    model.masked_expert = change_dummy_actions
    partial_varied = run_one(model, dataset, collator, 0)
    partial_errors = errors(partial_initial[0], partial_varied[0])
    if partial_initial[0][3].shape[0] != 80 or partial_initial[0][4].shape != (1, 40, 2):
        raise ValueError("Short supervised shape differs from the 80-token and 40-action protocol")

    audit = read(STAGE / "runs/dsw-smoke/train/training-audit-01.json")
    isolation = audit["isolated_expert_backward"]
    if isolation != dict(llm_grad=False, lm_head_grad=False, expert_grad=True):
        raise ValueError("Missing DSW expert-loss gradient isolation")
    files = checkpoint_receipt(checkpoint, 1)
    if len(files) != len(checkpoint_files(1)):
        raise ValueError("The single-card checkpoint is incomplete")
    frozen = verify(Path(cfg.model.pretrained_model_name_or_path), checkpoint)
    write(STAGE / "records/dsw-objectives.json", dict(
        status="PASS", full_path_max_error=complete_errors, full_repeat_max_error=repeat_errors,
        short_suffix_max_error=partial_errors, parameter_backward_diff=parameter_errors,
        supervised_tokens=80, supervised_steps=40, isolation=isolation, checkpoint=str(checkpoint),
        checkpoint_files=files, frozen=frozen, real_training_rows=read(STAGE / "runs/dsw-smoke/roster.json"),
    ))


if __name__ == "__main__":
    main()
