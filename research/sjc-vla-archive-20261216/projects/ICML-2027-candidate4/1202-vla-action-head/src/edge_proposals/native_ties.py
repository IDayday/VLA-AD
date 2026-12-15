"""Isolate teacher information within exact native-return ties for a fixed physical menu."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from own_support import COPIES, ROOT, TASK, menu_names, path, read, sha, tokens_for, verify_grid
from support_factorial import recording_bootstrap

sys.path.insert(0, str(TASK / "src/edge_full_support"))
from calibrate import atomic, write

OUT = TASK / "runtime/edge-native-ties"
CONTRACT = TASK / "research/edge-native-tie-experiment.md"
ARMS = ("teacher-tie", "hash-tie", "pooled-tie", "unrestricted-soft")


def targets(native, soft, tokens, arm):
    if native.shape != soft.shape or native.shape[1:] != (64, 2) or not np.isfinite(soft).all():
        raise ValueError("Incomplete actual-action supervision")
    if arm == "unrestricted-soft":
        return soft.copy()
    value = np.empty_like(soft)
    for row, token in enumerate(tokens):
        key = hashlib.sha256(("271057-" + str(token)).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:8], "big"))
        for protocol in range(2):
            raw = native[row, :, protocol]
            teacher = soft[row, :, protocol]
            fixed = rng.permutation(64)
            secondary = fixed if arm == "hash-tie" else teacher
            order = np.lexsort((np.arange(64), secondary, raw))
            quantiles = np.sort(teacher)
            target = np.empty(64, dtype=teacher.dtype)
            target[order] = quantiles
            if arm == "pooled-tie":
                starts = np.r_[0, 1 + np.flatnonzero(np.diff(raw[order]) != 0)]
                lengths = np.diff(np.r_[starts, 64])
                means = np.add.reduceat(quantiles.astype(np.float64), starts) / lengths
                target[order] = np.repeat(means, lengths)
            elif not np.array_equal(np.sort(target), quantiles):
                raise ValueError("Sorted soft values changed")
            if np.min(np.diff(target[order])) < 0:
                raise ValueError("Native between-group ordering was reversed")
            value[row, :, protocol] = target
    return value


def load_inputs(bone, seed, smoke):
    parent = path("fit", bone, seed)
    external = ROOT / "teacher-on-student" / bone / f"winner-{seed}"
    files = [parent / "training-labels.npz", external / "values.npz", parent / "latent.npy"]
    gen, native, soft = [read(p) for p in (parent / "complete.json", parent / "labels.json", external / "complete.json")]
    expected = [native["sha256"], soft["values_sha256"], gen["latent_sha256"]]
    if [sha(p) for p in files] != expected or soft["input_actions_sha256"] != gen["actions_sha256"]:
        raise ValueError("Score sources do not refer to the captured student actions")
    n = 8 if smoke else 5120
    with np.load(files[0]) as a, np.load(files[1]) as b:
        ids = a["tokens"].astype(str)
        if not np.array_equal(ids, b["tokens"].astype(str)) or ids.tolist() != tokens_for("fit"):
            raise ValueError("Teacher and simulator score different scenes")
        return (np.load(files[2], mmap_mode="r")[:n], a["native-student"][:n], b["values"][:n],
                ids[:n], gen["weights_sha256"], expected)


def fit(bone, seed, arm, smoke):
    folder = OUT / ("engineering" if smoke else "fits") / f"{bone}-{seed}" / arm
    receipt = folder / "complete.json"
    x, native, soft, ids, generator, sources = load_inputs(bone, seed, smoke)
    y = targets(native, soft, ids, arm)
    label_digest = hashlib.sha256(y.tobytes()).hexdigest()
    metadata = {"arm": arm, "bone": bone, "seed": seed, "rows": len(x), "smoke": smoke, "sources": sources,
                "labels_sha256": label_digest, "generator": generator, "contract": sha(CONTRACT), "code": sha(Path(__file__))}
    w = folder / "weights.pt"
    if receipt.is_file():
        saved = read(receipt)
        if saved["identity"] != metadata or saved["weights_sha256"] != sha(w):
            raise ValueError("Changed tie-experiment fit")
        return
    generator_model, _ = verify_grid(bone, seed)
    head = generator_model.value.to("cuda").requires_grad_(True).train()
    X = torch.tensor(np.array(x, copy=True), device="cuda")
    labels = torch.tensor(y, dtype=torch.float32, device="cuda")
    bs, epochs = min(len(ids), 64), (2 if smoke else 12)
    opt = torch.optim.AdamW(head.parameters(), lr=.00032, weight_decay=.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs*((len(ids)+bs-1)//bs), eta_min=.000032)
    for epoch in range(epochs):
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(ids))
        for i in range(0, len(ids), bs):
            ix = torch.as_tensor(order[i:i+bs], device="cuda")
            logits, target = head(X[ix]), labels[ix]
            loss = .30 * F.binary_cross_entropy_with_logits(logits, target)
            loss -= .15 * (F.softmax(target/.08, dim=1) * F.log_softmax(logits.sigmoid()/.08, dim=1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            sched.step()
    state = head.cpu().state_dict()
    parity = None
    if arm == "unrestricted-soft" and not smoke:
        ref = path("fit", bone, seed) / "critics/soft-student"
        if sha(ref / "weights.pt") != read(ref / "complete.json")["weights_sha256"]:
            raise ValueError("Changed unrestricted reference")
        old = torch.load(ref / "weights.pt", weights_only=True, map_location="cpu")
        if old.keys() != state.keys() or any(not torch.equal(old[k], state[k]) for k in old):
            raise ValueError("The unchanged learned-scorer training route did not reproduce")
        parity = True
    atomic(w, lambda stream: torch.save(state, stream))
    write(receipt, {"identity": metadata, "weights_sha256": sha(w), "reference_parameter_exact": parity})


def grid():
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if torch.cuda.device_count() != 16 or len(set(devices)) != 16 or socket.gethostname() != "dlch36bkb1sl1c3u-master-0":
        raise ValueError("Expected the allocated 16-card release node")
    def run(entry):
        device, (bone, seed, arm) = entry
        environ = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", __file__, "fit", "--bone", bone, "--seed", str(seed), "--arm", arm],
                       env=environ, check=True)
    work = [(b, s, a) for b, s in COPIES for a in ARMS]
    with ThreadPoolExecutor(16) as lanes:
        list(lanes.map(run, zip(devices, work, strict=True)))
    write(OUT / "fits/complete.json", {"contract": sha(CONTRACT), "arms": ARMS, "weights": {
          f"{b}.{s}.{a}": sha(OUT / "fits" / f"{b}-{s}" / a / "weights.pt") for b, s, a in work}})


def export_choices():
    grid_proof = read(OUT / "fits/complete.json")
    ts = tokens_for("confirm")
    choices = {}
    for b, s in COPIES:
        folder = path("confirm", b, s)
        cap = read(folder / "complete.json")
        if sha(folder / "latent.npy") != cap["latent_sha256"] or sha(folder / "actions.npz") != cap["actions_sha256"]:
            raise ValueError("Changed prospective action roster")
        with np.load(folder / "actions.npz") as a:
            if not np.array_equal(a["tokens"].astype(str), ts):
                raise ValueError("Unexpected confirmation scene ordering")
        x = torch.from_numpy(np.load(folder / "latent.npy", mmap_mode="c"))
        head = verify_grid(b, s)[0].value.eval()
        for arm in ARMS:
            key = f"{b}.{s}.{arm}"
            w = OUT / "fits" / f"{b}-{s}" / arm / "weights.pt"
            if sha(w) != grid_proof["weights"][key]:
                raise ValueError("Deployment scorer changed")
            head.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
            with torch.inference_mode():
                choices[key] = torch.cat([head(z) for z in x.split(64)]).sigmoid().mean(-1).argmax(1).numpy()
    file = OUT / "confirm/choices.npz"
    atomic(file, lambda stream: np.savez(stream, tokens=ts, **choices))
    write(file.with_name("sealed.json"), {"choices_sha256": sha(file), "grid_sha256": sha(OUT/"fits/complete.json")})


def evaluate():
    file = OUT / "confirm/choices.npz"
    if read(file.with_name("sealed.json"))["choices_sha256"] != sha(file):
        raise ValueError("Choice roster was not frozen")
    with np.load(file) as z:
        ts = z["tokens"].astype(str)
        choices = {k: z[k] for k in z.files if k != "tokens"}
    saved = read(ROOT / "factorial/confirm.json")
    reports = {}
    stats, recordings = recording_bootstrap(ts)
    for protocol, metric in (("v1","score"), ("v2","score_no_ec")):
        raw = ROOT / "confirm-oracle" / protocol
        native = read(raw / "complete.json")
        names = np.load(raw / "candidate_ids.npy")
        if (not np.array_equal(names, np.tile(menu_names(), (len(ts),1))) or sha(raw/"metrics.npy") != native["files_sha256"]["metrics.npy"]
                or not np.array_equal(np.load(raw/"tokens.npy").astype(str), ts)):
            raise ValueError("The replayed commands differ from the frozen menus")
        values = 100*np.load(raw/"metrics.npy", mmap_mode="r")[:,:,native["metric_names"].index(metric)].astype(np.float64)
        output = {}
        for b in ("release", "sft-g2"):
            returns = {}
            for arm in ARMS:
                seeds = []
                for index, (bone, seed) in enumerate(COPIES):
                    if bone == b:
                        choice = choices[f"{b}.{seed}.{arm}"]
                        seeds.append(values[np.arange(len(ts)), index*64+choice])
                returns[arm] = np.stack(seeds)
            if abs(returns["unrestricted-soft"].mean()-saved["by_backbone"][b][protocol]["pdms_or_epdms"]["soft-student"]) > 1e-5:
                raise ValueError("Stored menu replay changed the genuine soft student's driving score")
            output[b] = {"scores": {arm: x.mean(axis=1).tolist() for arm, x in returns.items()},
                         "teacher_minus_hash": stats((returns["teacher-tie"]-returns["hash-tie"]).mean(0)),
                         "teacher_minus_pooled": stats((returns["teacher-tie"]-returns["pooled-tie"]).mean(0)),
                         "full_minus_teacher_tie": stats((returns["unrestricted-soft"]-returns["teacher-tie"]).mean(0))}
        reports[protocol] = output
    write(OUT / "confirm/complete.json", {"contract": sha(CONTRACT), "sealed_sha256": sha(file), "rows": len(ts),
          "recordings": recordings, "by_protocol": reports, "scope": "post hoc mechanism on existing held-out recording panel",
          "positive_gate": any(all(reports[v][b]["teacher_minus_hash"]["ci95"][0]>0 for v in ("v1","v2")) for b in ("release","sft-g2"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke","fit","grid","export","evaluate"))
    parser.add_argument("--bone", choices=("release","sft-g2"), default="release")
    parser.add_argument("--seed", type=int, choices=(271011,271012), default=271011)
    parser.add_argument("--arm", choices=ARMS, default="teacher-tie")
    a = parser.parse_args()
    torch.set_num_threads(2 if a.phase == "export" else 1)
    if a.phase == "smoke":
        for arm in ARMS:
            fit("release",271011,arm,True)
        write(OUT/"engineering/complete.json", {"contract":sha(CONTRACT), "rows":8, "arms":ARMS})
    elif a.phase == "fit":
        fit(a.bone,a.seed,a.arm,False)
    elif a.phase == "grid":
        grid()
    elif a.phase == "export":
        export_choices()
    else:
        evaluate()
