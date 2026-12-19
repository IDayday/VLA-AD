"""Private, frozen ManeuverFlow-TF candidate export for NAVSIM v1 NavTrain.

Run in the upstream environment. No GT, score, test token, P1 model, or
precomputed visual embedding is accepted as model input. See MF_SETUP.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

REV = "738ac91138bf033e0a7de312310fd1f1d946478b"
WEIGHTS = "checkpoints/maneuverflow_tf_0.906.pt"
SHA = "0d780bdf95253e08ad2a0048bcdfe984108f048a60961f9c1cc21dca1844becc"


def verify(repo):
    current = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                      text=True).strip()
    if current != REV:
        raise ValueError("Expected official ManeuverFlow checkout at " + REV)
    ckpt = repo / WEIGHTS
    if ckpt.stat().st_size != 643879555:
        raise ValueError("Expected the actual 643879555-byte LFS checkpoint, not its pointer")
    h = hashlib.sha256()
    with ckpt.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != SHA:
        raise ValueError("ManeuverFlow SHA-256 mismatch")
    return ckpt


def read_tokens(path):
    tokens = [s.strip() for s in path.read_text().splitlines() if s.strip()]
    if not tokens or len(set(tokens)) != len(tokens) or not all(
            re.fullmatch(r"[a-f0-9]{16}", t) for t in tokens):
        raise ValueError("Need one unique 16-digit lowercase hex NAVSIM token per line")
    return tokens


def noise_for(token, seed, repeats):
    """Stable across scene order, shard count and prefix length."""
    key = hashlib.sha256(f"mf-base-v1/{token}/{seed}".encode()).digest()[:16]
    gen = np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))
    return gen.standard_normal((repeats, 8, 8, 3)).transpose(1, 0, 2, 3).astype("f")


def store_bank(folder, token, seed, p, pi, noise):
    if (p.shape != noise.shape or p.ndim != 4 or p.shape[0] != 8 or p.shape[2:] != (8, 3)
            or pi.shape != (8,) or (pi < 0).any() or not np.isclose(pi.sum(), 1)
            or not all(np.isfinite(x).all() for x in (p, pi, noise))):
        raise ValueError("Unexpected generation geometry, probability, or non-finite output")
    with (folder / (token + ".npz")).open("xb") as f:
        np.savez(f, p=p.astype("f"), pi=pi.astype("f"), noise=noise.astype("f"),
                 token=token, seed=np.int64(seed), revision=REV)


def prepare(repo, ckpt, tokens, device):
    sys.path.insert(0, str(repo))
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import yaml
    from navsim.common.dataloader import SceneLoader, SceneFilter
    import inspect
    if repo not in Path(inspect.getfile(SceneLoader)).resolve().parents:
        raise RuntimeError("A different NAVSIM installation is active")
    cfg = repo / "navsim/planning/script/config/common"
    rule = yaml.safe_load((cfg / "train_test_split/scene_filter/navtrain.yaml").read_text())
    if not rule.get("tokens") or not set(tokens).issubset(rule["tokens"]):
        raise ValueError("All requested rows must appear in upstream NavTrain")
    scene_filter = SceneFilter(tokens=tokens, **{k: rule[k] for k in
                               ("num_history_frames", "num_future_frames", "frame_interval",
                                "has_route", "log_names")})
    conf = OmegaConf.load(cfg / "agent/maneuverflow_agent.yaml")
    conf.config.inference_device = device
    conf.checkpoint_path = str(ckpt)
    agent = instantiate(conf)
    agent.initialize()
    agent.eval().requires_grad_(False)
    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    loader = SceneLoader(data_path=root / "navsim_logs/trainval",
                         sensor_blobs_path=root / "sensor_blobs/trainval",
                         scene_filter=scene_filter, sensor_config=agent.get_sensor_config())
    if set(loader.tokens) != set(tokens):
        raise ValueError(f"Missing {len(set(tokens) - set(loader.tokens))} requested NavTrain inputs")
    return agent, loader


def solve(model, context, logits, families, source):
    """Official one-step M³F, ending before Metric Prism, ECFR or selection."""
    import torch
    route = model._build_maneuver_route(logits, families.shape[1], families)
    pos = model.hypothesizer.meanflow_generator.bev_position_embedding.weight[None]
    t = torch.ones(len(logits), device=logits.device)
    velocity, _, _ = model._evaluate_m3f(
        z=source, r=torch.zeros_like(t), t=t, c_state=context["status_feat"].unsqueeze(1),
        c_bev=context["bev_feat"] + pos, c_agent=context["agent_feat"],
        maneuver_component_weights=route)
    return model._flow_features_to_physical_trajectory(source - velocity)


def generate(model, features, noise, check=False):
    import torch
    from unittest.mock import patch
    perception, ctx = model._forward_perception(features)
    logits = perception["maneuver_component_logits"]
    if tuple(logits.shape) != (1, 8) or not model._has_mgmp_prior():
        raise RuntimeError("Expected one scene, eight classes and checkpoint-backed M-GMP")
    audit = {}
    if check:
        official = model.inference(features)
        recovered = solve(model, ctx, logits, official["base_hypothesis_maneuver_component_indices"],
                          official["mgmp_source_states"])
        ref = official["generated_base_hypotheses"]
        torch.testing.assert_close(recovered, ref, atol=1e-4, rtol=1e-5)
        audit["official_base_max_abs"] = float((recovered - ref).abs().max())
    # Each shard uses at most 64 proposals. Inject only standardized Gaussian
    # draws. The official sampler retains all displacement / angle operations.
    chunks = []
    for start in range(0, noise.shape[1], 8):
        eps = torch.as_tensor(noise[:, start:start+8], dtype=logits.dtype, device=logits.device)
        k = eps.shape[1]
        family = torch.arange(8, device=logits.device)[None, :]
        draws = {"xy": eps[None, ..., :2], "heading": eps[None, ..., 2]}
        with patch.object(model, "_mgmp_iid_random_codes", return_value=draws) as sample:
            z = model._sample_mgmp(family, k, seq_len=8, dtype=logits.dtype)
            sample.assert_called_once()
        ids = family.repeat_interleave(k, dim=1)
        traj = solve(model, ctx, logits, ids, z)
        if check and not start:
            solo = solve(model, ctx, logits, ids[:, :1], z[:, :1])
            torch.testing.assert_close(solo, traj[:, :1], atol=1e-3, rtol=1e-4)
            audit["single_vs_pool_max_abs"] = float((solo - traj[:, :1]).abs().max())
        chunks.append(traj.reshape(8, k, 8, 3).float().cpu().numpy())
    return np.concatenate(chunks, axis=1), logits.float().softmax(-1)[0].cpu().numpy(), audit


def self_test():
    with TemporaryDirectory() as d:
        dest = Path(d)
        token = "0123456789abcdef"
        path = dest / "ids.txt"
        path.write_text(token + "\n")
        assert read_tokens(path) == [token]
        e = noise_for(token, 19, 16)
        np.testing.assert_array_equal(noise_for(token, 19, 5), e[:, :5])
        assert not np.array_equal(e, noise_for(token, 37, 16))
        store_bank(dest, token, 19, np.zeros_like(e), np.full(8, .125), e)
        with np.load(dest / (token + ".npz"), allow_pickle=False) as a:
            assert a["p"].shape == (8, 16, 8, 3) and a["token"].item() == token
            np.testing.assert_array_equal(a["noise"], e)
    print("Passed CPU token, seed, prefix and NPZ schema checks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--tokens", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--repeats", type=int, default=16)
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    repo = args.repo.resolve()
    ckpt = verify(repo)
    if args.check_only:
        print(REV, SHA)
        return
    out = args.out and args.out.resolve()
    if (not args.tokens or not out or out.exists() or repo in out.parents or
            not 1 <= args.repeats <= 256 or not 0 <= args.seed < 2**63):
        ap.error("Supply --tokens, a fresh external --out, repeats 1..256 and a nonnegative seed")
    os.umask(0o077)
    import torch
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    tokens = read_tokens(args.tokens)
    agent, loader = prepare(repo, ckpt, tokens, args.device)
    device = next(agent.parameters()).device
    out.mkdir(parents=True)
    with torch.no_grad():
        for i, token in enumerate(tokens):
            inp = loader.get_agent_input_from_token(token)
            features = {}
            for builder in agent.get_feature_builders():
                features.update(builder.compute_features(inp))
            features = {k: v.unsqueeze(0).to(device) for k, v in features.items()}
            noise = noise_for(token, args.seed, args.repeats)
            p, pi, audit = generate(agent.model, features, noise, check=i == 0)
            if i == 0:
                audit.update(revision=REV, checkpoint_sha256=SHA, scenes=len(tokens),
                             repeats=args.repeats, seed=args.seed, numpy=np.__version__,
                             torch=str(torch.__version__), device=str(device))
                audit_first = audit.copy()
                print(audit, flush=True)
            store_bank(out, token, args.seed, p, pi, noise)
            if (i + 1) % 32 == 0:
                print(f"{i+1}/{len(tokens)}", flush=True)
    # Completion marker. Ignore partial exports lacking this file.
    (out / "manifest.json").write_text(json.dumps(audit_first, indent=2) + "\n")


if __name__ == "__main__":
    main()
