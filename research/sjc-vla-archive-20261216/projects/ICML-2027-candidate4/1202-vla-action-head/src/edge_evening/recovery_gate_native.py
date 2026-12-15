"""Replay a passed source-only recovery gate from the actual frozen target commands."""

import argparse
import hashlib
import subprocess
from unittest.mock import patch

import numpy as np

from recovery_gate import BASE, NOMINEE, RECOVERY, ROOT, RULES, SOURCE, TASK, features, logits, policy
from transfer_new import digest, read, unchanged


SPLITS = {"TEST": 12146, "NAVHARD": 5912}


def admitted():
    freeze = ROOT / "frozen-policy.json"
    source = ROOT / "source-paired.json"
    receipt = read(source)
    if (receipt["status"] != "SOURCE_GATE_PASSED" or receipt["freeze"] != digest(freeze)
            or receipt["causal_weights"] != digest(ROOT / "trained/weights.pt")):
        raise ValueError("Use a fixed intervention only after A/B and independent C pass")
    return read(freeze)


def old_commands(root, split, name, tokens):
    home = root / "official" / split
    p = home / "exports.json"
    ex = read(p)
    fn = home / (ex["aliases"][name] + ".json")
    if digest(fn) != ex["files"][ex["aliases"][name]] or ex["bound"] != digest(root / "frozen-policy.json"):
        raise ValueError("The original official forecasts changed")
    values = read(fn)
    if set(values) != set(tokens):
        raise ValueError("Changed roster in an already-frozen command")
    return np.asarray([values[k] for k in tokens], dtype=np.float32), digest(p)


def export(split):
    freeze = admitted()
    corpus = TASK / "runtime/corpus-raw" / split
    tokens = np.load(corpus / "token.npy", allow_pickle=False).astype(str)
    aux = np.load(corpus / "aux.npy", allow_pickle=False)
    if len(set(tokens)) != SPLITS[split] or aux.shape != (len(tokens), 24):
        raise ValueError("Changed complete official observation roster or past state")
    a, proof1 = old_commands(BASE, split, NOMINEE, tokens)
    b, proof2 = old_commands(SOURCE, split, RECOVERY, tokens)
    physical = np.stack((a, b), axis=1)
    rules = policy(physical, logits(features(aux, physical)), freeze["choice"])
    home = ROOT / "official" / split
    files, aliases, dedup, changed = {}, {}, {}, {}
    for arm in RULES:
        output, switched = rules[arm]
        if output.shape != (len(tokens), 8, 3) or not np.isfinite(output).all():
            raise ValueError("A gate did not produce one official action per request")
        h = hashlib.sha256(output.tobytes()).hexdigest()
        if h not in dedup:
            dedup[h] = arm
            f = home / (arm + ".json")
            unchanged(f, dict(zip(tokens.tolist(), output.tolist(), strict=True)))
            files[arm] = digest(f)
        aliases[arm] = dedup[h]
        changed[arm] = {"selected_recovery": int(switched.sum()) if arm != "unconditional-third" else None,
                        "different_pose": int((np.abs(output - a) > 1e-6).any(axis=(1, 2)).sum())}
    unchanged(home / "exports.json", {"files": files, "aliases": aliases, "rows": len(tokens),
                                        "bound": digest(ROOT / "frozen-policy.json"), "past_aux": digest(corpus / "aux.npy"),
                                        "old_native_forecasts": [proof1, proof2], "gate_changes": changed})


def score(split, protocol):
    admitted()
    import official
    run = subprocess.run

    def limit_workers(argv, **kwargs):
        argv = list(argv)
        if "--workers" in argv:
            i = argv.index("--workers") + 1
            argv[i] = str(min(int(argv[i]), 24))
        return run(argv, **kwargs)

    official.ROOT = ROOT
    with patch.object(subprocess, "run", limit_workers):
        official.score(split, protocol)


def pair(split):
    from recovery_matched_pairs import attain
    import pandas as pd
    import official

    admitted()
    home = ROOT / "official" / split
    protocols = ("v2", "v1") if split == "TEST" else ("navhard",)
    reports = {}
    for protocol in protocols:
        native, report, alias = attain(ROOT, split, protocol)
        if protocol == "navhard":
            tokens = official.load_cohort(official.BINDING.read_bytes(), split)
            keys = official.load_mapping(official.HARD_MAPPING.read_bytes(), tokens, tokens)
            if len(keys) != 225 or report["hard_mapping_sha256"] != digest(official.HARD_MAPPING):
                raise ValueError("Changed native NavHard stages")
            frame = pd.read_csv(native / alias["unswitched"] / "per-scene.csv.gz", dtype={"token": str},
                                usecols=["log_name", "token"]).set_index("token")
            recordings = [frame.loc[a, "log_name"].rsplit("_", 2)[0] for a, _ in keys]
            values = {k: 100 * official.official_rows(native, report, v, set(tokens), keys) for k, v in alias.items()}
            metrics = official.METRICS
        else:
            frame = {k: official.scene_scores(native, report, v) for k, v in alias.items()}
            ref = frame["unswitched"]
            if protocol == "v2":
                test_recordings = ref.log_name.str.rsplit("_", n=2).str[0]
            if any(not row.index.equals(test_recordings.index) for row in frame.values()):
                raise ValueError("The locked common native forecast roster changed")
            recordings = test_recordings.to_numpy()
            values = {k: 100*v[["score"]].to_numpy() for k, v in frame.items()}
            metrics = ("score",)
        labels, ix, counts = np.unique(recordings, return_inverse=True, return_counts=True)
        if len(labels) != (44 if split == "TEST" else 34):
            raise ValueError("Native paired recordings changed")
        draws = np.random.default_rng(271106).multinomial(len(labels), np.full(len(labels), 1/len(labels)), size=10000)
        pairs = {}
        for arm in RULES[1:]:
            delta = values["ade-switch"] - values[arm]
            sums = np.stack([np.bincount(ix, weights=v) for v in delta.T], axis=1)
            ci = np.quantile((draws @ sums) / (draws @ counts)[:, None], [0.025, 0.975], axis=0).T
            pairs[arm] = {k: {"difference": float(x), "ci95": y.tolist()} for k, x, y in zip(metrics, delta.mean(0), ci, strict=True)}
        reports[protocol] = {"native": digest(native / "complete.json"), "forecasts": digest(home / "exports.json"),
                             "means": {k: dict(zip(metrics, v.mean(0).tolist(), strict=True)) for k, v in values.items()},
                             "gate_minus": pairs, "recordings": len(labels), "rows": report["scenes"]}
    unchanged(home / "paired.json", {"frozen": digest(ROOT / "frozen-policy.json"), "results": reports,
                                     "coverage": read(home / "exports.json")["gate_changes"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "score", "pair"))
    parser.add_argument("split", choices=tuple(SPLITS))
    parser.add_argument("--protocol", choices=("v1", "v2", "navhard"))
    a = parser.parse_args()
    if a.action == "score":
        score(a.split, a.protocol)
    else:
        {"export": export, "pair": pair}[a.action](a.split)
