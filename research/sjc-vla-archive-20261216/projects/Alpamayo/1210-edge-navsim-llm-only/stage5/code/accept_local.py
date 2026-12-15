"""Accept independent DSW checks and report exact screened-corpus counts."""

from screen import STAGE, digest, read, write


def data_receipt():
    data = STAGE / "data"
    navsim = read(data / "navsim-summary.json")
    simscale = read(data / "simscale-summary.json")
    if (navsim["status"], simscale["status"], simscale["navtest_parent_overlap"]) != ("PASS", "PASS", 0):
        raise ValueError("Both data sources must pass screening and NAVTEST source exclusion")
    by_split = navsim["by_split"]
    sums = {key: sum(row[key] for row in by_split.values())
            for key in ("candidates", "valid_6p4s", "valid_4s", "selected", "excluded")}
    if sums["selected"] + sums["excluded"] != sums["candidates"]:
        raise ValueError("NAVSIM eligibility and exclusions must account for every candidate")
    by_family = simscale["by_family"]
    synthetic_total = sum(row["selected"] for row in by_family.values())
    if synthetic_total != len(read(data / "simscale-4s.json")):
        raise ValueError("Inconsistent final SimScale roster size")
    write(STAGE / "records/data-accepted.json", dict(
        status="PASS", navsim=sums, navsim_by_split=by_split,
        simscale=dict(selected=synthetic_total, by_family=by_family, navtest_parent_overlap=0),
        candidate_training_pool=sums["selected"] + synthetic_total,
        source_sha256={name: digest(data / name) for name in ("navsim-summary.json", "simscale-summary.json")},
    ))


def dsw_receipt():
    objectives = read(STAGE / "records/dsw-objectives.json")
    navtest = read(STAGE / "runs/dsw-navtest/accepted.json")
    smoke_checkpoint = read(STAGE / "runs/dsw-smoke/checkpoint-4/trainer_state.json")
    if objectives["status"] != "PASS" or smoke_checkpoint["global_step"] != 4:
        raise ValueError("Four real DSW updates and objective parity are required")
    if any((navtest[key]["coverage"], navtest[key]["seed"]) != (3, 20261121) for key in ("v1", "v2")):
        raise ValueError("Both DSW NAVTEST scorers must report all three scenes")
    write(STAGE / "records/dsw-accepted.json", dict(
        status="PASS", trained_steps=4, objectives=objectives,
        navtest=navtest, training_log=str(STAGE / "records/dsw-train.log"),
    ))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("data", "dsw"))
    args = parser.parse_args()
    (data_receipt if args.scope == "data" else dsw_receipt)()
