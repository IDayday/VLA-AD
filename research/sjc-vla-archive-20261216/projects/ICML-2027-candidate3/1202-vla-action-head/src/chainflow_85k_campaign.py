"""Run and score the complete project TUNE panel under the accepted 16-card protocol."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import chainflow_85k as runner
from chainflow_85k import CACHE, SOURCE, SOURCE_COMMIT, TASK, VLM_REVISION, WEIGHT_SHA
from chainflow_85k import as_json, atomic_npz, digest, merge, predict, published, read, roster, verify_inputs


WORLD = 16
PANEL = "tune"
GATE = TASK / "runs/chainflow-85k-16gate-v1"
OUTPUT = TASK / "runs/chainflow-85k-tune-v1"
NATIVE = TASK / "evidence/native/chainflow-85k"
VERSIONS = ("v1.1", "v2.2")
WAVES = (1, 2, 3, 4)
SCHEDULE = CACHE / "tune-waves.json"


def gate():
    path = GATE / "ACCEPTANCE.json"
    accepted = read(path)
    signature = tuple(accepted[name] for name in (
        "status", "panel", "tokens", "source_commit", "source_checkpoint_sha256", "internvl_revision",
    ))
    if signature != ("PASS", "gate", 48, SOURCE_COMMIT, WEIGHT_SHA, VLM_REVISION):
        raise RuntimeError("The 16-card gate used a different released checkpoint or source")
    ranks = accepted["ranks"]
    if len(ranks) != WORLD or [rank["rank"] for rank in ranks] != list(range(WORLD)) or any(
        rank["world"] != WORLD or rank["samples"] != 3 or rank["repeat_max_abs"] != 0
        or not rank["has_flash_attn_in_published_vlm"] or rank["strict_stage2_state_keys"] != 843 for rank in ranks
    ):
        raise RuntimeError("The gate did not match the DSW checkpoint and per-rank replay contract")
    inputs = {str(path): digest(path)}
    for version in VERSIONS:
        source = NATIVE / "gate" / version
        summary = read(source / "summary.json")
        seal = read(source / "seal.json")
        if (summary["split"], summary["version"], summary["tokens"], summary["seal_sha256"]) != (
                "TRAIN", version, 48, digest(source / "seal.json")) or (
                seal["policies"][0]["predictions_sha256"] != accepted["predictions_sha256"]):
            raise RuntimeError(f"The native gate lacks complete accepted coverage under {version}")
        inputs[str(source / "summary.json")] = digest(source / "summary.json")
    return inputs


def environment():
    shared = TASK.parents[1] / "Alpamayo/1121-first-baselines/work"
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (SOURCE, SOURCE / "nuplan-devkit", CACHE / "deps",
            shared / "navsim/deps", shared / "hugsim/runtime/deps", TASK / "cache/vlm-deps"))),
        PYTHONDONTWRITEBYTECODE="1", NUPLAN_MAPS_ROOT="/mnt/data/navsim/maps", NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
        CHAINFLOW_ENABLE_RAY="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HYDRA_FULL_ERROR="1",
        XDG_CACHE_HOME=str(CACHE / "xdg"), HF_MODULES_CACHE=str(CACHE / "hf_modules"),
        TMPDIR=str(CACHE / "tmp"), TORCH_HOME=str(CACHE / "xdg/torch"), MPLCONFIGDIR=str(CACHE / "xdg/matplotlib"),
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
    )
    return env


def runtime_probe():
    command = """
import json
import sys
from importlib.metadata import version
from navsim.agents.chainflow_vla.chainflow_vla_agent import ChainFlowVLAAgent
from navsim.agents.internvl_agent import InternVLHiddenStateFeatureBuilder
from transformers import AutoConfig
from flash_attn import flash_attn_func
cfg = AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True)
print(json.dumps({'status': 'PASS', 'model_type': cfg.model_type, 'modules': {
    key: version(key) for key in ('torch', 'torchvision', 'transformers', 'diffusers', 'timm',
                                  'platformdirs', 'accelerate', 'lmdeploy', 'flash-attn')
}}))
"""
    result = subprocess.check_output([sys.executable, "-B", "-c", command, str(CACHE / "official-recg-vlm")], cwd=SOURCE,
                                     env=environment(), text=True)
    proof = json.loads(result.rstrip().splitlines()[-1])
    published(TASK / "evidence/chainflow-85k/DLC-RUNTIME.json", as_json(proof))
    print(result, end="", flush=True)


def wave_path(wave):
    return OUTPUT / f"wave-{wave:02d}"


def wave_catalog(wave):
    return CACHE / "tune-waves" / f"wave-{wave:02d}"


def freeze_waves():
    rows, frozen = roster(PANEL)
    if len(rows) != 17475 or any(row["split"] != "TUNE" for row in rows):
        raise RuntimeError("The complete benchmark requires exactly the local TUNE roster")
    base = read(runner.OUTPUT_ROSTER / "PROVENANCE.json")
    ordered = sorted(rows, key=lambda row: (row["log_name"], row["frame_index"], row["token"]))
    plan = {"world": WORLD, "complete_roster_sha256": frozen, "scenes": len(rows), "waves": {}}
    for index, wave in enumerate(WAVES):
        start = len(ordered) * index // len(WAVES)
        end = len(ordered) * (index + 1) // len(WAVES)
        batch = ordered[start:end]
        catalog = wave_catalog(wave)
        stored = catalog / f"{PANEL}.json"
        published(stored, as_json(batch))
        split = {"sha256": digest(stored), "tokens": len(batch)}
        published(catalog / "PROVENANCE.json", as_json({
            **base, "panels": {PANEL: split}, "complete_roster_sha256": frozen,
        }))
        plan["waves"][str(wave)] = split
    published(SCHEDULE, as_json(plan))
    print(json.dumps(plan))


def use_wave(wave):
    plan = read(SCHEDULE)
    rows, full_identity = roster(PANEL)
    if plan["complete_roster_sha256"] != full_identity or plan["scenes"] != len(rows) or plan["world"] != WORLD:
        raise RuntimeError("Wave schedule is not bound to the frozen complete TUNE population")
    runner.OUTPUT_ROSTER = wave_catalog(wave)
    subset, partition = roster(PANEL)
    if plan["waves"][str(wave)] != {"sha256": partition, "tokens": len(subset)}:
        raise RuntimeError(f"Wave {wave} no longer matches its sealed membership")
    return partition


def infer_wave(wave, gate_files):
    verify_inputs()
    path = wave_path(wave)
    partition = use_wave(wave)
    previous = None
    if wave != WAVES[0]:
        res = wave_path(wave - 1) / "ACCEPTANCE.json"
        prior = read(res)
        if prior["status"] != "PASS" or prior["predictions_sha256"] != digest(res.parent / "PREDICTIONS.npz"):
            raise RuntimeError(f"Preceding wave {wave - 1} is incomplete")
        previous = digest(res)
    published(path / "PREREGISTRATION.json", as_json({
        "gates": gate_files, "wave": wave, "wave_roster_sha256": partition, "world": WORLD,
        "schedule_sha256": digest(SCHEDULE), "previous_wave_acceptance_sha256": previous,
    }))
    subprocess.run([
        sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={WORLD}",
        str(Path(__file__).resolve()), "rank-predict", "--wave", str(wave),
    ], check=True, cwd=SOURCE, env=environment())
    merge(PANEL, path, WORLD)


def combine():
    import numpy as np

    rows, identity = roster(PANEL)
    tokens = [row["token"] for row in rows]
    indexes = {token: i for i, token in enumerate(tokens)}
    poses = np.full((len(rows), 8, 3), np.nan, dtype=np.float32)
    seen = set()
    schedule = read(SCHEDULE)
    if schedule["complete_roster_sha256"] != identity or schedule["scenes"] != len(rows):
        raise RuntimeError("Full TUNE wave schedule changed")
    wave_results = []
    for wave in WAVES:
        here = wave_path(wave)
        receipt = here / "ACCEPTANCE.json"
        prior = read(receipt)
        expected = schedule["waves"][str(wave)]
        forecast = here / "PREDICTIONS.npz"
        if (prior["status"], prior["roster_sha256"], prior["tokens"], prior["source_checkpoint_sha256"],
                prior["source_commit"], prior["internvl_revision"], prior["predictions_sha256"]) != (
            "PASS", expected["sha256"], expected["tokens"], WEIGHT_SHA, SOURCE_COMMIT, VLM_REVISION, digest(forecast),
        ):
            raise RuntimeError(f"Wrong identity or incomplete wave {wave}")
        expected_tokens = [row["token"] for row in read(wave_catalog(wave) / f"{PANEL}.json")]
        with np.load(forecast, allow_pickle=False) as decoded:
            token = decoded["token"].tolist()
            if token != expected_tokens or any(key in seen or key not in indexes for key in token):
                raise RuntimeError(f"Wrong, duplicated or out-of-split tokens in wave {wave}")
            poses[[indexes[key] for key in token]] = decoded["poses"]
            seen.update(token)
        wave_results.append({"acceptance": str(receipt), "sha256": digest(receipt), "tokens": len(expected_tokens)})
    if seen != indexes.keys() or not np.isfinite(poses).all():
        raise RuntimeError("The registered waves failed to cover the complete TUNE panel")
    result = OUTPUT / "PREDICTIONS.npz"
    atomic_npz(result, token=np.array(tokens), poses=poses, interval=0.5,
               coordinate_system="ego_relative_x_y_heading")
    source = read(runner.OUTPUT_ROSTER / "PROVENANCE.json")["inputs"][str(runner.DATA)]
    published(OUTPUT / "PANEL.json", as_json({"split": "TUNE", "tokens": tokens, "source_sha256": source}))
    published(OUTPUT / "POLICIES.json", as_json({
        "policies": [{"name": "chainflow-vla-85k", "path": str(result.resolve()), "interval": 0.5}],
    }))
    published(OUTPUT / "ACCEPTANCE.json", as_json({
        "status": "PASS", "split": "TUNE", "panel": PANEL, "tokens": len(rows), "roster_sha256": identity,
        "predictions_sha256": digest(result), "waves": wave_results,
        "source_checkpoint_sha256": WEIGHT_SHA, "internvl_revision": VLM_REVISION, "source_commit": SOURCE_COMMIT,
    }))
    print(f"Accepted complete TUNE prediction coverage across {len(WAVES)} waves", flush=True)


def score_tune(workers):
    result = read(OUTPUT / "ACCEPTANCE.json")
    if (result["status"], result["panel"], result["tokens"], result["predictions_sha256"]) != (
            "PASS", PANEL, 17475, digest(OUTPUT / "PREDICTIONS.npz")):
        raise RuntimeError("TUNE inference coverage differs")
    for version in VERSIONS:
        target = NATIVE / PANEL / version
        for phase in ("seal", "score", "merge"):
            subprocess.run([
                sys.executable, "-B", str(TASK / "src/native/score_many.py"), phase,
                "--workers", str(workers), "--version", version, "--split", "TUNE",
                "--predictions", str(OUTPUT / "POLICIES.json"), "--panel", str(OUTPUT / "PANEL.json"),
                "--output", str(target),
            ], check=True, cwd=TASK)
        for panel in (None, "dev", "confirmation"):
            label = PANEL if panel is None else panel
            report = TASK / "evidence/chainflow-85k" / f"{label}-{version}.json"
            args = [] if panel is None else ["--select-panel", panel]
            subprocess.run([
                sys.executable, "-B", str(TASK / "src/chainflow_85k_report.py"), "--panel", PANEL,
                "--version", version, "--output", str(report), *args,
            ], check=True, cwd=TASK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("runtime-probe", "verify-gate", "freeze-waves", "infer",
                                         "rank-predict", "combine", "score"))
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--wave", type=int, choices=WAVES)
    args = parser.parse_args()
    if (args.phase in {"infer", "rank-predict"}) != (args.wave is not None):
        parser.error("Only infer and rank-predict use --wave")
    if args.phase == "runtime-probe":
        runtime_probe()
        return
    if args.phase == "freeze-waves":
        freeze_waves()
        return
    if args.phase == "rank-predict":
        if int(os.environ.get("WORLD_SIZE", "0")) != WORLD:
            raise RuntimeError("TUNE worker requires the registered 16-rank launcher")
        use_wave(args.wave)
        predict(PANEL, wave_path(args.wave))
        return
    gate_files = gate()
    if args.phase == "infer":
        infer_wave(args.wave, gate_files)
    elif args.phase == "combine":
        combine()
    elif args.phase == "score":
        if not 0 < args.workers < len(os.sched_getaffinity(0)):
            raise RuntimeError("Workers must fit the authorized CPU allocation")
        score_tune(args.workers)
    else:
        print("ChainFlow 85k exact 16-card and native gate evidence verified", flush=True)


if __name__ == "__main__":
    main()
