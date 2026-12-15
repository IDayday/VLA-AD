"""Physics-constrained residual readout for a frozen, trained continuous Edge action head."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "edge_student"))
from model import DirectActor, make_head


def embed(p):
    return torch.stack((p[..., 0] / 5, p[..., 1] / 2, 1.5 * torch.sin(p[..., 2]),
                        1.5 * (torch.cos(p[..., 2]) - 1)), dim=-1).flatten(-2)


def latent_states(bundle, weights, method, mask=None):
    head = make_head(method)
    head.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    head.eval().requires_grad_(False)
    z, query, aux = (np.load(bundle / f"{k}.npy", mmap_mode="r") for k in ("z", "query", "aux"))
    rows = np.arange(len(aux)) if mask is None else np.asarray(mask)
    contexts, controls, actions = [], [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            ix = rows[start:start + 32]
            zs, q = (torch.from_numpy(np.asarray(a[ix])).view(torch.bfloat16) for a in (z, query))
            state = torch.from_numpy(np.asarray(aux[ix]))
            context = head.scene(zs, q, state)
            ctrl = head.control(context).float()
            act = DirectActor.integrate(state, ctrl)
            if start == 0 and not torch.equal(act, head(zs, q, state)):
                raise ArithmeticError("Residual base failed to reproduce the normal action head entry point")
            contexts.append(context.numpy())
            controls.append(ctrl.numpy())
            actions.append(act.numpy())
    return np.concatenate(contexts), np.concatenate(controls), np.concatenate(actions)


def pca(context):
    flat = context.reshape(-1, context.shape[-1]).astype(np.float64)
    mean = flat.mean(0)
    centered = flat - mean
    vals, vecs = np.linalg.eigh(centered.T @ centered / len(flat))
    direction = vecs[:, -24:][:, ::-1].copy()
    # Give eigenvectors a deterministic orientation without using the action labels.
    anchors = np.abs(direction).argmax(0)
    direction *= np.sign(direction[anchors, np.arange(direction.shape[1])])
    return {"mean": mean, "directions": direction, "scales": np.sqrt(np.maximum(vals[-24:][::-1], 1e-4))}


def basis(context, transform):
    projection = (context - transform["mean"]) @ transform["directions"] / transform["scales"]
    time = np.broadcast_to(np.linspace(-1, 1, 8), projection.shape[:2])[..., None]
    return np.concatenate([np.ones_like(time), time, np.clip(projection, -8, 8)], axis=-1)


def jacobian(controls, aux):
    def decoded(c, a):
        return embed(DirectActor.integrate(a[None], c[None]))[0]
    derivative = torch.func.vmap(torch.func.jacfwd(decoded, argnums=0))
    result = []
    for start in range(0, len(aux), 64):
        c = torch.as_tensor(controls[start:start + 64], dtype=torch.float64)
        a = torch.as_tensor(aux[start:start + 64], dtype=torch.float64)
        result.append(derivative(c, a).numpy())
    return np.concatenate(result)


def design(jac, context):
    # 32 physical output coordinates, then all hidden directions for each of two controls.
    array = np.einsum("nktc,ntd->nkdc", jac, context, optimize=True)
    return array.reshape(len(array), 32, -1)


def systems(matrix, targets, delta, groups, shuffled, near):
    m = matrix.reshape(-1, matrix.shape[-1])
    gram = m.T @ m
    scale = np.maximum(np.diag(gram), max(np.max(np.diag(gram)) * 1e-8, 1e-10))
    gram[np.diag_indices_from(gram)] += .20 * scale
    factor = cho_factor(gram)
    def solve(y):
        return cho_solve(factor, m.T @ y.reshape(-1))
    base, step = solve(targets), solve(delta)
    coefs = {"original": np.zeros_like(base)}
    max_error = 0.
    for name, masks in (("structured", groups), ("shuffled", shuffled)):
        block = np.stack([solve((masks == j)[:, None] * delta) for j in range(4)])
        for mask in range(16):
            active = np.array([(mask >> j) & 1 for j in range(4)])
            coefs[f"{name}-{mask:02}"] = base + active @ block
        take = np.array([bool((1 << g) & 6) for g in masks])
        direct = solve(targets + take[:, None] * delta)
        max_error = max(max_error, float(np.max(np.abs(direct - coefs[f"{name}-06"]))))
    for j in range(16):
        coefs[f"global-{j:02}"] = base + (j / 15) * step
    coefs["student-fit"] = base + solve(near[:, None] * delta)
    if max_error > 2e-8:
        raise ArithmeticError(f"Direct tangent-system refit differs by {max_error}")
    return coefs, solve, max_error


def roll(controls, state, directions, array):
    corrections = directions @ array.reshape(directions.shape[-1], 2)
    applied = .35 * np.tanh(corrections / .35)
    with torch.inference_mode():
        poses = DirectActor.integrate(torch.as_tensor(state, dtype=torch.float32),
                                      torch.tensor(controls + applied, dtype=torch.float32)).numpy()
    return poses, applied
