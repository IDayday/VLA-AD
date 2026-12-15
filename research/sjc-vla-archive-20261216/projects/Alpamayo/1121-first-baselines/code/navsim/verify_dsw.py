"""Publish the DSW evidence required by the matching real 16-PPU gate."""

import argparse
import math
import pickle

from contract import MODELS, SEEDS, WORK, read, write
from score import runtime


def verify(scope):
    root = WORK / "dsw"
    hard = scope == "navhard"
    evidence = []
    for version in ([2] if hard else [1, 2]):
        # Scorer packages have the same import name. Only one v2 pickle loads
        # a NAVSIM enum, so the v1 proof does not need its package imported.
        if version == 2:
            runtime(version)
        for model in MODELS:
            key = model + ("-navhard" if hard else "")
            plan = read(root / f"{model + ('.navhard' if hard else '')}.plan.json")
            tokens = [case["token"] for case in plan["cases"]]
            inferred = read(root / key / "INFERRED.json")
            folder = root / f"score-v{version}" / key
            pair = (inferred["scenes"], read(folder / "SCORED.json")["scenes"])
            if pair != (len(tokens), len(tokens)) or plan["seeds"] != [SEEDS[0]]:
                raise ValueError("Incomplete DSW proof or wrong seed")
            if hard and {row["synthetic"] for row in plan["cases"]} != {True, False}:
                raise ValueError("NAVHARD smoke must include original and synthetic observations")
            for i, token in enumerate(tokens):
                pred = read(root / key / f"{i:06}.json")
                if (pred["model"], pred["token"], pred["candidate_count"], pred["seeds"]) != (
                        model, token, 1, [SEEDS[0]]):
                    raise ValueError("Invalid DSW trajectory identity")
            with (folder / "000000.pkl").open("rb") as file:
                rows = pickle.load(file)
            field = "score" if version == 1 else "pdm_score"
            if [(row["token"], row["seed"], row["model"]) for row in rows] != [
                    (token, SEEDS[0], model) for token in tokens]:
                raise ValueError("DSW score identity does not match the reference plan")
            if any(not math.isfinite(row[field]) or not 0 <= row[field] <= 1 for row in rows):
                raise ValueError("Invalid DSW scores")
            evidence.append({"model": model, "version": version, "tokens": tokens,
                             "seed": SEEDS[0], "candidates": 1, "cases": len(tokens)})
    write(root / f"{scope}-acceptance.json", {"status": "accepted", "scope": scope,
                                               "evidence": evidence})
    print(scope, "accepted", evidence, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("single", "navhard"))
    verify(parser.parse_args().scope)
