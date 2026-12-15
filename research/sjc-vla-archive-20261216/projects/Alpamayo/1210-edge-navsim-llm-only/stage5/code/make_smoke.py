"""Bind one real training sample from each trajectory/source class for DSW."""

from pathlib import Path

from screen import BINDING, DUPLICATE_CANDIDATE, NAV_INDEX, SIM_ROOT, STAGE, read, sim_case, write


def available_synthetic(family):
    partition = f"synthetic_reaction_{family}_v1.0-0"
    hist, = (SIM_ROOT / "manifests" / partition).glob("*_hist.json")
    tokens = {token for group in read(hist).values() for token in group}
    binding = read(BINDING)
    training = {binding["rows"][i]["token"]: binding["rows"][i]["log_name"]
                for split in ("TRAIN", "TUNE") for i in binding["indices"][split]}
    for path in (SIM_ROOT / "navsim_logs" / partition).glob("*.pkl"):
        match = DUPLICATE_CANDIDATE.fullmatch(path.stem)
        child = f"{match['parent']}-{match['variant']}"
        if child in tokens and training.get(match["parent"]) == match["log"]:
            _, status, row = sim_case(SIM_ROOT, (partition, child, str(path), match["log"]))
            if status == "valid_4s":
                return ["simscale4", *row[:-1]]
    raise RuntimeError(f"No real DSW smoke example for {family}")


if __name__ == "__main__":
    data = STAGE / "data"
    recovered = read(data / "navsim-4s.json")[0]
    full = read(NAV_INDEX / "TRAIN.json")[0]
    roster = [["navsim4", *recovered], ["navsim6", "TRAIN", *full],
              *(available_synthetic(family) for family in ("pdm", "recovery"))]
    write(data / "smoke-roster.json", roster)
