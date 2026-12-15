"""Shared real-cache model and scoring path for all paired arms."""

import copy, json, lzma, os, pickle, time, types, sys
from pathlib import Path
import numpy as np
import torch
from navsim.agents.recogdrive.recogdrive_diffusion_planner import (
    ReCogDriveDiffusionPlanner,
    ReCogDriveDiffusionPlannerConfig,
    GRPOConfig,
    PDMScorerConfig,
    BatchFeature,
)

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("TRAIN_FEATURES", "/data/train_features"))
WEIGHT = Path(
    os.environ.get("IL_CKPT", "/data/ReCogDrive_Diffusion_Planner_2B_IL.ckpt")
)
METRICS = Path(os.environ.get("METRIC_ROOT", "/data/metrics")) / "metric_cache_train"
KEYS = [
    "pdms",
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "history_comfort",
    "driving_direction_compliance",
]
G = 16
if int(np.__version__.split(".")[0]) == 1:
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)


def retry(fn):
    for i in range(6):
        try:
            return fn()
        except OSError as exc:
            if exc.errno not in [116, 5, 110, 11] or i == 5:
                raise
            time.sleep(0.3 * (i + 1))


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp" + str(os.getpid()))
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False))
    tmp.replace(path)


def metric(r):
    return METRICS / r["log"] / "unknown" / r["token"] / "metric_cache.pkl"


def load_cache(r):
    def read():
        with lzma.open(metric(r), "rb") as f:
            return pickle.load(f)

    return retry(read)


def batch(rows, device):
    xs = []
    for r in rows:
        t = r["token"]
        x = retry(
            lambda: torch.load(
                CACHE / t[:2] / (t + ".pt"), map_location="cpu", weights_only=True
            )
        )
        assert x["token"] == t
        xs.append(x["features"])

    def stack(k):
        return torch.stack([x[k] for x in xs]).to(device, dtype=torch.float32)

    h = stack("last_hidden_state")
    assert h.shape == (len(xs), 2800, 1536)
    input = BatchFeature(
        data=dict(
            his_traj=stack("history_trajectory").flatten(1),
            status_feature=stack("status_feature"),
            action=torch.tensor(
                [r["gt"] for r in rows], device=device, dtype=torch.float32
            ),
        )
    )
    return h, input, [r["token"] for r in rows]


def make_model(rows, device="cpu"):
    cfg = ReCogDriveDiffusionPlannerConfig(
        diffusion_model_cfg=dict(
            num_heads=8,
            head_dim=48,
            num_layers=16,
            output_dim=512,
            dropout=0.0,
            attention_bias=True,
            norm_eps=1e-5,
            interleave_attention=True,
        ),
        input_embedding_dim=384,
        planner_dim=384,
        vlm_size="small",
        grpo=False,
        use_jepa=False,
        use_vggt=False,
        allow_random_init=False,
    )
    opts = GRPOConfig(
        sample_time=G,
        use_core_pareto_grpo=True,
        reward_mode="core_pareto",
        reference_kl_coeff=0.02,
        reference_kl_chunk_size=16,
        bc_coeff_start=0.1,
        bc_coeff_end=0.05,
        bc_anneal=True,
        bc_anneal_epochs=5,
        normalize_advantage_batch=False,
        advantage_clip_abs=5.0,
        metric_cache_path=str(METRICS),
        reference_policy_checkpoint=str(WEIGHT),
        scorer_config=PDMScorerConfig(
            progress_weight=5.0, ttc_weight=5.0, comfortable_weight=2.0
        ),
    )
    cfg.grpo_cfg = opts
    m = ReCogDriveDiffusionPlanner(cfg)
    w = retry(lambda: torch.load(WEIGHT, map_location="cpu", weights_only=False))[
        "state_dict"
    ]
    assert all(k.startswith("agent.action_head.") for k in w)
    m.load_state_dict(
        {k.removeprefix("agent.action_head."): v for k, v in w.items()}, strict=True
    )
    cfg.grpo = True
    m._init_stage3_runtime(opts)
    m.metric_cache_loader = types.SimpleNamespace(
        metric_cache_paths={r["token"]: metric(r) for r in rows}
    )
    m._init_stage3_oracle(opts)
    m.old_policy = copy.deepcopy(m).eval().requires_grad_(False)
    assert not any(p.requires_grad for p in m.old_policy.parameters())
    return m.float().to(device)


def attach_scorer(m, verify=False):
    def reward(self, pred, tokens, cache, return_components=False, **kw):
        return ReCogDriveDiffusionPlanner.reward_fn(
            self,
            pred,
            tokens,
            cache,
            return_components=return_components,
            strict_submetrics=True,
            required_submetrics=tuple(KEYS),
            missing_submetric_policy="error",
            use_batched_pdm_scoring=True,
            use_exact_array_pdm_state_conversion=False,
            pdm_shadow_check=verify,
            pdm_shadow_max_samples=16,
            pdm_shadow_max_abs_diff=1e-5,
        )

    m.reward_fn = types.MethodType(reward, m)
