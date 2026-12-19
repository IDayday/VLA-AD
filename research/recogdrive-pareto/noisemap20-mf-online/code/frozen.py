"""Cache observation contexts, never rollout targets or rewards. Official TF route and one-step generator."""
import argparse, hashlib, json, os, time, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import torch
import mf_export as mf

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(1)
repo = Path(os.environ["MF"])
root = Path(os.environ["O"])
bank = Path(os.environ["BANK"])
fields = ["status_feat", "bev_feat", "agent_feat"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def load_model():
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    c = OmegaConf.load(
        repo / "navsim/planning/script/config/common/agent/maneuverflow_agent.yaml"
    )
    c.config.inference_device = "cuda"
    c.checkpoint_path = str(mf.verify(repo))
    a = instantiate(c)
    a.initialize()
    a.eval().requires_grad_(False)
    assert a.model._has_mgmp_prior()
    return a.model


def tokens(fold):
    return mf.read_tokens(bank / (fold + ".txt"))


def build_view(folds):
    # Private links to the original logs keep SceneLoader's input bounded.
    logs = {
        r["token"]: r["log"]
        for r in json.loads((Path(os.environ["PILOT82"]) / "samples.json").read_text())[
            "natural"
        ]
    }
    seen = set()
    seen_logs = set()
    source = Path(os.environ["OPENSCENE_DATA_ROOT"])
    data = root / "inputs" / ("-".join(folds))

    def link(a, b):
        assert a.exists()
        if not b.exists():
            b.symlink_to(a)
        assert b.resolve() == a.resolve()

    tgt = data / "navsim_logs/trainval"
    tgt.mkdir(exist_ok=True, parents=True)
    for sub in ["maps", "sensor_blobs"]:
        link(source / sub, data / sub)
    for f in folds:
        rows = tokens(f)
        assert len(rows) == dict(train=570, cal=167, eval=263)[f] and seen.isdisjoint(
            rows
        )
        seen.update(rows)
        fold_logs = {logs[t] for t in rows}
        groups = {s.rsplit("_", 2)[0] for s in fold_logs}
        assert seen_logs.isdisjoint(groups)
        seen_logs.update(groups)
        for s in fold_logs:
            link(source / "navsim_logs/trainval" / (s + ".pkl"), tgt / (s + ".pkl"))
    os.environ["OPENSCENE_DATA_ROOT"] = str(data)


def write(path, data):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(path)


@torch.inference_mode()
def generate(model, ctx, z, eps):
    device = ctx["logits"].device
    k = torch.as_tensor(z, device=device, dtype=torch.long)
    e = torch.as_tensor(eps, device=device, dtype=torch.float32)
    assert e.shape == (*k.shape, 8, 3)
    raw = {"xy": e[:, :, None, :, :2], "heading": e[:, :, None, :, 2]}
    with patch.object(model, "_mgmp_iid_random_codes", return_value=raw) as m:
        source = model._sample_mgmp(k, 1, seq_len=8, dtype=torch.float32)
        m.assert_called_once()
    return mf.solve(model, ctx, ctx["logits"], k, source).float().cpu().numpy()


def load(fold):
    path = root / (fold + ".npz")
    spec = json.loads(path.with_suffix(".json").read_text())
    assert (
        spec["file"] == digest(path)
        and spec["checkpoint"] == mf.SHA
        and spec["revision"] == mf.REV
    )
    with np.load(path, allow_pickle=False) as f:
        assert f["token"].tolist() == tokens(fold)
        return {k: torch.from_numpy(f[k]).cuda() for k in [*fields, "logits"]}


@torch.inference_mode()
def cache(folds):
    torch.manual_seed(24890)
    start = time.monotonic()
    build_view(folds)
    ck = mf.verify(repo)
    agent, loader = mf.prepare(repo, ck, sum((tokens(n) for n in folds), []), "cuda")
    model = agent.model
    device = next(agent.parameters()).device
    builders = agent.get_feature_builders()

    def inputs(t):
        x = loader.get_agent_input_from_token(t)
        fs = {}
        for b in builders:
            fs.update(b.compute_features(x))
        return fs

    print("model ready", round(time.monotonic() - start, 2), flush=True)
    for fold in folds:
        dest = root / (fold + ".npz")
        if dest.with_suffix(".json").exists():
            load(fold)
            continue
        a = time.monotonic()
        ts = tokens(fold)
        outputs = {k: [] for k in [*fields, "logits"]}
        errors = []
        with ThreadPoolExecutor(3) as reader:
            queue = [reader.submit(inputs, t) for t in ts[:4]]
            for j, t in enumerate(ts):
                data = queue.pop(0).result()
                if j + 4 < len(ts):
                    queue.append(reader.submit(inputs, ts[j + 4]))
                features = {k: v.unsqueeze(0).to(device) for k, v in data.items()}
                obs, c = model._forward_perception(features)
                c["logits"] = obs["maneuver_component_logits"]
                for k in outputs:
                    result = c[k][0].cpu().numpy()
                    assert result.dtype == np.float32 and np.isfinite(result).all()
                    outputs[k].append(result)
                if j in (0, len(ts) - 1) or j % 128 == 0:
                    e = mf.noise_for(t, 91, 16)
                    ref, pi, test = mf.generate(model, features, e, j == 0)
                    z = np.repeat(np.arange(8), 8)[None]
                    pred = generate(model, c, z, e[:, :8].reshape(1, 64, 8, 3))
                    error = float(np.abs(pred - ref[:, :8].reshape(1, 64, 8, 3)).max())
                    assert error < 1e-4
                    errors.append(dict(**test, cached_vs_production=error))
                    print(
                        fold,
                        j + 1,
                        "/",
                        len(ts),
                        round(time.monotonic() - a, 1),
                        errors[-1],
                        flush=True,
                    )
        write(
            dest,
            dict(
                token=np.array(ts), **{k: np.stack(rows) for k, rows in outputs.items()}
            ),
        )
        with np.load(bank / (fold + "-91.npz"), allow_pickle=False) as prior:
            assert ts == prior["token"].tolist()
            probs = torch.as_tensor(np.stack(outputs["logits"])).softmax(-1).numpy()
            err = float(np.abs(probs - prior["pi"]).max())
            agree = int((probs.argmax(1) == prior["pi"].argmax(1)).sum())
        spec = dict(
            file=digest(dest),
            revision=mf.REV,
            checkpoint=mf.SHA,
            scenes=len(ts),
            feature_shapes={k: list(rows[0].shape) for k, rows in outputs.items()},
            seconds=time.monotonic() - a,
            route_max_abs=err,
            top1_agree=agree,
            official=errors,
            python=sys.version.split()[0],
            torch=str(torch.__version__),
            numpy=np.__version__,
        )
        print(fold, spec, flush=True)
        assert err < 0.002 and agree >= len(ts) - 1
        dest.with_suffix(".json").write_text(
            json.dumps(spec, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    cache(sys.argv[1:])
