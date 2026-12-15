"""Real held-TRAIN operation feedback, selection and full-data refit."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from operator_screen import METHODS, PHYSICAL, ROOT, SEED, Sources, apply_operator, fit_operators, read, ref, write


def read_fits(paths):
    return {d["name"]: (d, pickle.loads(Path(d["fit_data"]["path"]).read_bytes())) for d in map(read, paths)}


def prepare(paths, out):
    from s0_feedback_v2 import common
    from b13_il_library import Inputs
    from operator_screen import OP
    sys.path.insert(0, str(OP))
    import torch
    torch.set_num_threads(1)

    started = time.monotonic()
    real = common.read(PHYSICAL)
    cases = read(real["cases"]["path"])["cases"]
    inputs = Inputs(real["driver_conditions"]["path"])
    banks = read_fits(paths)
    request = defaultdict(list)
    for bank_name, (d, p) in banks.items():
        for c in d["clusters"]:
            g = c["group"]
            fitted, _, _ = p["fitted"][g]
            if c["weak_support"] or set(fitted) == {"translation"}:
                continue
            for role, indices in c["pools"].items():
                for index in indices:
                    request[index].append((bank_name, g, role, list(fitted)))

    out.mkdir(parents=True, exist_ok=False)
    indices = sorted(request)
    vectors = []
    pointers = [0]
    arms = []
    for index in indices:
        case = cases[index]
        assert case["population"] == "TRAIN"
        data = inputs.one(index)
        z = torch.from_numpy(data["z"])
        mean = z[torch.from_numpy(data["mask"]).bool()].mean(0).numpy()
        zero = np.zeros(384, np.float32)
        local = [zero]
        lookup = {zero.tobytes(): 0}
        for bank, group, role, names in request[index]:
            _, p = banks[bank]
            fitted = p["fitted"][group][0]
            arm = {}
            limits = {}
            for name in names:
                q, clipped = apply_operator(name, fitted[name], mean, p["basis"], p["D0"])
                assert np.isfinite(q).all()
                key = q.tobytes()
                if key not in lookup:
                    lookup[key] = len(local)
                    local.append(q)
                arm[name] = lookup[key]
                limits[name] = clipped
            arms.append(dict(index=index, bank=bank, group=group, role=role,
                             arms=arm, cap_before_application=limits))
        vectors.extend(local)
        pointers.append(len(vectors))
    pack = out / "REQUESTS.npz"
    np.savez(pack, indices=indices, starts=pointers, vectors=np.array(vectors, np.float32))
    glossary = out / "REQUEST_ARMS.json"
    write(glossary, dict(arms=arms))
    write(out / "COMPLETE.json", dict(status="FROZEN_B23_OPERATOR_REQUESTS", scene_indices=indices,
          scenes=len(indices), requested_arms=len(arms), distinct_nonbase_G5_calls=len(vectors)-len(indices),
          request_vectors=ref(pack), arms=ref(glossary), fit_proofs=[ref(p) for p in paths],
          only_TRAIN=True, uses_TEST=False, wall_seconds=time.monotonic()-started))
    print(len(indices), len(vectors)-len(indices), "non-Base physical trials", flush=True)


def objectives(values, focal):
    focus = values["inside"][:,focal]
    harmed = [np.maximum(0., -v[:,focal]).mean() for key,v in values.items() if key != "inside" and len(v)]
    return float(focus.mean()), float(np.mean(harmed)) if harmed else 0.


def bootstrap(rows, cases, methods, seed):
    rng = np.random.default_rng(seed)
    names = sorted({cases[i]["session"] for role in rows.values() for i, _ in role})
    numbers = {name: j for j,name in enumerate(names)}
    sums = {role: np.zeros((len(names), len(methods))) for role in rows}
    counts = {role: np.zeros(len(names), np.int64) for role in rows}
    for role, samples in rows.items():
        for index, r in samples:
            session = numbers[cases[index]["session"]]
            counts[role][session] += 1
            sums[role][session] += r if role == "inside" else np.maximum(0., -r)
    active = [role for role in rows if len(rows[role])]
    if "inside" not in active or "high" not in active:
        return None
    weights = rng.multinomial(len(names), np.full(len(names), 1./len(names)), size=10000)
    valid = np.logical_and.reduce([(weights @ counts[role]) > 0 for role in active])
    if valid.sum() < 2000:
        return None
    selected = weights[valid][:2000]
    mean = {role: (selected @ sums[role])/(selected @ counts[role])[:,None] for role in active}
    J = mean["inside"] - np.mean([mean[r] for r in active if r != "inside"], axis=0)
    return np.quantile(J - J[:,0,None], .2, axis=0)


def choose(manifest, feedback_folder, out):
    panel = read(manifest)
    evidence = read(feedback_folder / "COMPLETE.json")
    assert evidence["manifest"] == ref(manifest) and not evidence["engineering"]
    banks = read_fits([Path(r["path"]) for r in panel["fit_proofs"]])
    cases = read(read(PHYSICAL)["cases"]["path"])["cases"]
    files = {int(p.stem):p for p in feedback_folder.glob("rank*/*.npz")}
    assert set(files) == set(panel["scene_indices"])
    marginal = {}
    for i,path in files.items():
        with np.load(path, allow_pickle=False) as z:
            assert int(z["index"]) == i
            marginal[i] = z["conditional_marginal"][:,0]
    rows = defaultdict(lambda: defaultdict(list))
    for req in read(panel["arms"]["path"])["arms"]:
        index = req["index"]
        scores = {method: float(marginal[index][slot]) for method,slot in req["arms"].items()}
        rows[(req["bank"], req["group"])][req["role"]].append((index,scores))

    for name, (receipt, fitted) in banks.items():
        choices = []
        for clu in receipt["clusters"]:
            g = clu["group"]
            methods = [m for m in METHODS if m in fitted["fitted"][g][0]]
            scores = rows[(name,g)]
            if not scores:
                choices.append(dict(group=g, chosen="translation", reason="weak_support" if clu["weak_support"] else "only_valid_translation"))
                continue
            samples = {role:[(i, np.array([m[x] for x in methods])) for i,m in row] for role,row in scores.items()}
            vals = {role:np.stack([v for _,v in value]) for role,value in samples.items() if value}
            assert len(vals["inside"]) == len(clu["pools"]["inside"])
            bootseed = int(sha256(f"{SEED}|{name}|{g}|bootstrap".encode()).hexdigest()[:8], 16)
            intervals = bootstrap(samples, cases, methods, bootseed)
            table, best, best_j = [], "translation", -np.inf
            base_in = float(vals["inside"][:,0].mean())
            for j, m in enumerate(methods):
                within, outside = objectives(vals, j)
                J = within - outside
                interval = None if intervals is None else float(intervals[j])
                eligible = j == 0 or (within > base_in and interval is not None and interval > 0)
                table.append(dict(method=m, gain_inside=within, harm_outside=outside, J=J,
                                  gain_J_one_sided_80_low=interval, eligible=eligible,
                                  harm_other=(float(np.maximum(0., -vals["other"][:,j]).mean()) if "other" in vals else None),
                                  harm_high=float(np.maximum(0., -vals["high"][:,j]).mean())))
                if eligible and J > best_j + 1e-6:
                    best, best_j = m, J
            inside_winner = max(table, key=lambda r:r["gain_inside"])
            choices.append(dict(group=g, chosen=best, choices=table, inside_only=inside_winner["method"],
                                reason="held_gain_and_harm" if best != "translation" else "default_after_held_panel"))
        out.mkdir(parents=True, exist_ok=True)
        write(out / f"{name}.json", dict(status="FROZEN_B23_HELD_OPERATOR_CHOICES", name=name,
              choices=choices, fits=receipt, panel=ref(manifest), panel_feedback=ref(feedback_folder/"COMPLETE.json"),
              uses_TUNE_or_TEST=False))
        print(name, [x["chosen"] for x in choices].count("translation"), "translation", len(choices), "groups", flush=True)


def refit(bank_path, decision, workers):
    began = time.monotonic()
    src = Sources()
    base = read(bank_path)
    choice = read(decision)
    assert choice["name"] == base["name"]
    fold = pickle.loads(Path(choice["fits"]["fit_data"]["path"]).read_bytes())
    full = np.load(base["library"]["path"], allow_pickle=False)
    basis, d0, labels, slots = full["basis"], base["D0"], full["labels"], full["slots"]
    d = {row["group"]:row["chosen"] for row in choice["choices"]}
    common = src.folds <= 2
    matrix = np.zeros((len(slots), len(d)), np.float64)
    for i, group in enumerate(slots):
        a = (labels == group) & common
        for j in d:
            b = (fold["fit_labels"] == j) & common
            matrix[i,j] = (a&b).sum() / max(1, int((a|b).sum()))
    expert, fit_group = linear_sum_assignment(-matrix)
    mapping = {int(i):(int(j), float(matrix[i,j])) for i,j in zip(expert,fit_group)}
    work, entries = [], []
    for i,group in enumerate(slots):
        j, similarity = mapping.get(i, (-1,0.))
        method = d[j] if similarity >= .5 else "translation"
        entries.append(dict(slot=i+1, fit_group=j, Jaccard=similarity, method=method))
        if method != "translation":
            ids = np.flatnonzero(labels == group)
            work.append((i+1, src.base[ids]@basis, src.target[ids]@basis, src.tokens[ids].tolist(), d0, [method]))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
        trained = dict((slot, (fitted, errors, cost)) for slot, fitted, errors, cost in executor.map(fit_operators, work))
    mixed = base["name"] + "_selected_ops"
    target = ROOT / "libraries" / mixed
    target.mkdir(parents=True, exist_ok=False)
    operators = {}
    for row in entries:
        slot, method = row["slot"], row["method"]
        if method == "translation":
            continue
        fitted, errors, cost = trained[slot]
        row["refit_cost"] = cost
        if method not in fitted:
            row.update(refit_error=errors.get(method, "missing fit"), method="translation")
        else:
            operators[slot] = (method,fitted[method])
    source = target / "OPERATORS.pkl"
    source.write_bytes(pickle.dumps(dict(operators=operators, basis=basis, D0=d0), protocol=4))
    marker = "FROZEN_B23_MIXED_BANK" if operators else "FROZEN_B23_IDENTICAL_OPERATOR_BANK"
    write(target / "COMPLETE.json", dict(base, status=marker, name=mixed, source_bank=ref(bank_path),
          operator_choices=ref(decision), equivalent_to=None if operators else base["name"],
          operator_entry=ref(source), entries=entries, native_fixed_slots_unchanged=True,
          reuses_without_refitting_compatible_translation=True, wall_seconds=time.monotonic()-began))
    print(mixed, len(operators), "conditional experts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("prepare"); a.add_argument("out",type=Path); a.add_argument("fits",type=Path,nargs="+")
    a = sub.add_parser("choose"); a.add_argument("manifest",type=Path); a.add_argument("feedback",type=Path); a.add_argument("out",type=Path)
    a = sub.add_parser("refit"); a.add_argument("bank",type=Path); a.add_argument("decision",type=Path); a.add_argument("--workers",type=int,default=8)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.fits,a.out)
    elif a.mode == "choose":
        choose(a.manifest,a.feedback,a.out)
    else:
        refit(a.bank,a.decision,a.workers)
