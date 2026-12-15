"""Native finite policy interventions for portable, recording-balanced teacher allocations."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_solve
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "edge_tangent"))
from head import DirectActor, basis, design, embed, jacobian, latent_states, pca, roll
sys.path.insert(0, str(SRC / "edge_teacher"))
from features import read_metadata
from transfer import read, sha, write
from roster import OUT as ROSTER, TASK

ROOT = TASK / "runtime/edge-adjoint"
STUDENT = TASK / "runtime/edge_student"
SOURCE = TASK / "runtime/edge-teacher-source/fit"
CONTRACT = TASK / "research/edge-portable-supervision.md"
SOURCE_STUDENT = ("release", 270991)
TARGETS = [("release", 270992), ("release", 270993), ("sft-g2", 270992), ("sft-g2", 270993)]


def root(bone, seed):
    return ROOT / f"{bone}-{seed}"


def ordered_tokens(role):
    if role == "fresh":
        return read(ROOT / "extra-confirm.json")["selected"]
    return read(ROSTER / f"{role}.json")


def fresh_bundle(bone):
    location = ROOT / f"fresh-bundle-{bone}"
    if (location / "complete.json").is_file():
        return location
    sys.path.insert(0, str(SRC / "edge_full_controls"))
    # Load explicitly because the cold-feature and full-corpus readers share a basename.
    import importlib.util
    spec = importlib.util.spec_from_file_location("adjoint_full_observations", SRC / "edge_full_controls/features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mapped, _, _, ready = module.bound_train(bone, "confirm")
    tokens = np.asarray(ordered_tokens("fresh"))
    index = {str(t): i for i, t in enumerate(mapped.tokens)}
    ids = np.asarray([index[t] for t in tokens], dtype=int)
    location.mkdir(parents=True, exist_ok=True)
    z = np.lib.format.open_memmap(location / "z.npy", mode="w+", dtype=np.uint16, shape=(len(ids), 132, 2048))
    q = np.lib.format.open_memmap(location / "query.npy", mode="w+", dtype=np.uint16, shape=(len(ids), 2048))
    for j in range(0, len(ids), 32):
        data = mapped.gather(ids[j:j + 32])
        vis = data["z"].view(torch.uint16).numpy()
        query = data["query"].view(torch.uint16).numpy()
        z[j:j + len(vis)] = vis
        q[j:j + len(vis)] = query
    z.flush()
    q.flush()
    np.save(location / "aux.npy", read_metadata("TRAIN", tokens, ["aux"])["aux"])
    np.save(location / "token.npy", tokens)
    write(location / "complete.json", {"rows": len(ids), "source_ready_sha": ready, "fresh_roster": sha(ROOT / "extra-confirm.json")})
    return location


def activation(bone, seed, role):
    folder = root(bone, seed)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (role + "-states.npz")
    weight_folder = STUDENT / "grid-v1" / bone / f"drivor-v1-{seed}"
    weight = weight_folder / "weights.pt"
    r = read(weight_folder / "complete.json")
    if r["weights_sha256"] != sha(weight) or r["identity"]["seed"] != seed or r["identity"]["method"] != "drivor-v1":
        raise ValueError("Incorrect neural VLA seed or supervised fit")
    tokens = np.asarray(ordered_tokens(role))
    if file.exists():
        with np.load(file) as z:
            if not np.array_equal(z["tokens"], tokens) or str(z["checkpoint"]) != r["weights_sha256"]:
                raise ValueError("Transfer activation cache is stale")
            return {k: z[k] for k in z.files}
    if role == "fresh":
        bundle = fresh_bundle(bone)
    else:
        bundle = STUDENT / ("confirm-v1" if role == "confirm" else "priority-pack-v1") / bone / role
    if not np.array_equal(np.load(bundle / "token.npy").astype(str), tokens):
        raise ValueError("Strong head input bundle does not use the registered rows")
    hidden, controls, base = latent_states(bundle, weight, "drivor-v1")
    aux = np.load(bundle / "aux.npy")
    result = dict(tokens=tokens, hidden=hidden, controls=controls, base=base, aux=aux, checkpoint=r["weights_sha256"])
    np.savez(file, **result)
    return result


def matrices(bone, seed):
    folder = root(bone, seed)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "update-system.npz"
    if file.exists():
        with np.load(file) as z:
            return {k: z[k] for k in z.files}
    x = activation(bone, seed, "fit")
    with np.load(SOURCE / "trajectories.npz") as z:
        if not np.array_equal(z["tokens"], x["tokens"]):
            raise ValueError("Training teacher trajectories are not aligned")
        demo, teacher = z["poses"].transpose(1, 0, 2, 3)
    transform = pca(x["hidden"])
    directions = basis(x["hidden"], transform)
    mapping = design(jacobian(x["controls"], x["aux"]), directions)
    y0, y1, b = [embed(torch.tensor(y, dtype=torch.float64)).numpy() for y in (demo, teacher, x["base"])]
    m = mapping.reshape(-1, mapping.shape[-1])
    gram = m.T @ m
    diag = np.maximum(np.diag(gram), np.diag(gram).max() * 1e-8)
    gram[np.diag_indices_from(gram)] += .2 * diag
    chol = np.linalg.cholesky(gram)
    source_rhs = np.einsum("nkp,nk->np", mapping, y1 - y0, optimize=True)
    changes = cho_solve((chol, True), source_rhs.T).T
    base_params = cho_solve((chol, True), m.T @ (y0 - b).ravel())
    middle = base_params + .5 * changes.sum(0)
    exact = cho_solve((chol, True), m.T @ ((y0 + y1) / 2 - b).ravel())
    error = float(np.max(np.abs(exact - middle)))
    if error > 2e-8:
        raise ArithmeticError("The exact center-parameter replay is inconsistent")
    result = dict(**transform, D=changes, chol=chol, middle=middle, base_params=base_params,
                  checkpoint=x["checkpoint"], tokens=x["tokens"], center_refit_error=error)
    np.savez(file, **result)
    return result


def balanced(scores, sessions, tokens):
    # Odd recording sizes leave the median label at exactly one half.
    delta = np.zeros(len(scores), dtype=np.float64)
    for group in np.unique(sessions):
        ids = np.flatnonzero(sessions == group)
        ordered = ids[np.lexsort((tokens[ids], scores[ids]))]
        half = len(ordered) // 2
        if half:
            delta[ordered[:half]] = -.45
            delta[ordered[-half:]] = .45
        if abs(delta[ids].sum()) > 1e-8:
            raise ArithmeticError("A teacher replacement changed recording-level exposure")
    return delta


def direction_sets(system, sessions):
    h = system["D"] @ system["chol"]
    centered = h.copy()
    for group in np.unique(sessions):
        ids = sessions == group
        centered[ids] -= h[ids].mean(0)
    eigenvalues, vec = np.linalg.eigh(centered.T @ centered)
    axes = vec[:, -8:][:, ::-1].copy()
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(8)])
    rotations = [np.linalg.qr(np.random.default_rng(i).normal(size=(8, 8)))[0] for i in (271101, 271102)]
    return h, centered @ axes, rotations, eigenvalues[::-1]


def settings():
    s = matrices(*SOURCE_STUDENT)
    sessions = read_metadata("TRAIN", s["tokens"], ["session"])["session"]
    h, scores, rotations, eigs = direction_sets(s, sessions)
    return s, sessions, h, scores, rotations, eigs


def two_sided(name, vectors, scores, sessions, tokens):
    result = {}
    for k, direction in enumerate(vectors.T):
        arr = balanced(scores @ direction, sessions, tokens)
        result[f"{name}-{k}-plus"] = .5 + arr
        result[f"{name}-{k}-minus"] = .5 - arr
    return result


def candidate_sets(s, sessions, scores, rotations):
    result = two_sided("principal", np.eye(8), scores, sessions, s["tokens"])
    result.update(two_sided("random", rotations[0], scores, sessions, s["tokens"]))
    for k in range(16):
        result[f"global-{k:02}"] = np.full(len(sessions), k / 15)
    result["center"] = np.full(len(sessions), .5)
    vectors = np.random.default_rng(271105).normal(size=(8, 8))
    for k, v in enumerate(vectors):
        result[f"cma-one-{k}"] = .5 + balanced(scores @ v, sessions, s["tokens"])
    return result, vectors


def next_cma(first, values):
    """Second generation of a separable, rank-mu CMA evolution strategy."""
    n, mu = 8, 4
    w = np.log(mu + .5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    eff = float(1 / (w @ w))
    cs = (eff + 2) / (n + eff + 5)
    cc = (4 + eff / n) / (n + 4 + 2 * eff / n)
    c1 = 2 / ((n + 1.3) ** 2 + eff)
    cmu = min(1 - c1, 2 * (eff - 2 + 1 / eff) / ((n + 2) ** 2 + eff))
    best = first[np.argsort(-np.asarray(values), kind="stable")[:mu]]
    mean = w @ best
    ps = np.sqrt(cs * (2 - cs) * eff) * mean
    chi = np.sqrt(n) * (1 - 1 / (4*n) + 1 / (21*n*n))
    hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** 2) < (1.4 + 2 / (n + 1)) * chi
    pc = int(hsig) * np.sqrt(cc * (2 - cc) * eff) * mean
    cov = 1 - c1 - cmu + c1 * (pc**2 + int(not hsig) * cc * (2 - cc)) + cmu * (w @ (best**2))
    damping = 1 + cs + 2 * max(0, np.sqrt((eff - 1) / (n + 1)) - 1)
    sigma = np.exp((cs / damping) * (np.linalg.norm(ps) / chi - 1))
    return mean + sigma * np.sqrt(cov) * np.random.default_rng(271106).normal(size=(8, 8))


def emit(folder, x, system, weights, *, exact_params=None):
    folder.mkdir(parents=True, exist_ok=True)
    directions = basis(x["hidden"], system)
    params = {name: system["base_params"] + w @ system["D"] for name, w in weights.items()}
    params.update(exact_params or {})
    plans = [roll(x["controls"], x["aux"], directions, coeff)[0] for coeff in params.values()]
    file = folder / "commands.npz"
    names = list(params)
    np.savez(file, tokens=x["tokens"], candidate_ids=np.tile(names, (len(x["tokens"]),1)), poses=np.stack(plans, 1))
    write(folder / "commands.json", {"rows": len(x["tokens"]), "models": names, "sha256": sha(file)})


def subset(x, selected):
    return {k: (v[selected] if isinstance(v, np.ndarray) and v.ndim > 0 and len(v) == len(x["tokens"]) else v)
            for k, v in x.items()}
