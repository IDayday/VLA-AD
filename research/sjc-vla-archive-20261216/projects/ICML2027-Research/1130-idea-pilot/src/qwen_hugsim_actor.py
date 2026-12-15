"""Serve the native IL control or the scheduled single-head Qwen-Drive fork."""

from multiprocessing.connection import Connection
import sys
from time import perf_counter
import traceback
from unittest.mock import patch

from qwen_hugsim_protocol import schedule
from qwen_runtime import PreparedScene, QwenPilot, input_signature, np, signature, torch
from hug_capture import requested_times
from hugsim_actor import History
from policy import Policy


@torch.no_grad()
def native_action(policy, inputs, seed):
    sample = policy.model.planning_expert.sample
    evidence = {}

    def record(**kwargs):
        evidence["expert_noise_sha256"] = signature(kwargs["noise"])
        return sample(**kwargs)

    with patch.object(policy.model.planning_expert, "sample", record):
        result = policy.model.plan_from_inputs(inputs, mode="reasoning_planning", num_samples=1, seed=seed)
    return result.trajectory, {"reasoning": result.reasoning, **evidence}


def serve(connection, mode):
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The HUGSIM actor requires one bound device")
    device = torch.cuda.get_device_properties(0)
    policy = Policy("il") if mode == "native" else QwenPilot("both")
    connection.send({"status": "READY", "device": device.name, "uuid": str(device.uuid), "mode": mode})
    history = None
    while True:
        kind, *args = connection.recv()
        if kind == "QUIT":
            return
        if kind == "BEGIN":
            case, arm = args
            if arm["kind"] != mode:
                raise ValueError("Actor mode and arm disagree")
            history = History()
            step = 0
            connection.send({"status": "BEGIN", "session_seed": case["seed"]})
            continue
        if kind == "END":
            history = None
            connection.send({"status": "END"})
            continue
        if kind != "STEP" or history is None:
            raise RuntimeError(f"Unexpected HUGSIM actor command {kind}")
        started = perf_counter()
        rgb, info = args
        scene = history.scene(rgb, info)
        phase, head, action_seed = schedule(case, arm, step)
        inputs = policy.model.processor(scene, with_reasoning=True, device="cpu")
        input_hash = input_signature(inputs)
        if mode == "native":
            plan, turn_info = native_action(policy, inputs, action_seed)
        else:
            gpu_inputs = {name: value.to(policy.model.device) if torch.is_tensor(value) else value
                          for name, value in inputs.items()}
            prepared = PreparedScene(gpu_inputs, {}, input_hash)
            turn = policy.generate(prepared)
            action, = policy.plan_batch(prepared, turn, (action_seed,), head=head)
            plan = np.asarray(action["native_trajectory"], dtype=np.float32)
            turn_info = {**turn.receipt, "expert_noise_sha256": action["expert_noise_sha256"]}
        if plan.shape != (50, 3) or not np.isfinite(plan).all():
            raise ValueError("The HUGSIM actor produced an invalid native trajectory")
        points = plan[4:40:5, :2]
        control = np.column_stack((-points[:, 1], points[:, 0]))
        evidence = {"step": step, "phase": phase, "head": head, "action_seed": action_seed,
                    "request_sequence": case["seed"] + step, "processed_input_sha256": input_hash,
                    "camera_history_timestamps_us": {key: list(map(int, value))
                        for key, value in requested_times(history, int(scene.token)).items()},
                    "ego_history_timestamps_us": [int(item[0]) for item in history.motion],
                    "navigation_raw": int(info["command"]), "nav_command": int(scene.nav_command),
                    "observation_timestamp_us": int(scene.token), "native_trajectory": plan.tolist(),
                    "control_plan_right_forward": control.tolist(), "turn": turn_info}
        # The existing simulator checks this field as an ordering counter. The audited seed is evidence.action_seed.
        connection.send({"status": "STEP", "plan": control, "choice": 0, "candidate_count": 1,
                         "inference_seed": evidence["request_sequence"], "forced_candidates": [],
                         "milliseconds": 1000 * (perf_counter() - started), "evidence": evidence})
        step += 1


if __name__ == "__main__":
    with Connection(int(sys.argv[2])) as pipe:
        try:
            serve(pipe, sys.argv[1])
        except EOFError:
            pass
        except Exception:
            pipe.send({"status": "FAILED", "error": traceback.format_exc()})
            raise
