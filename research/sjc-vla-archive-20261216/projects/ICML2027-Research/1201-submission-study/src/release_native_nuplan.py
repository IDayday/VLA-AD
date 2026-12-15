"""Project the 24 authorized public dataset locators and original native evaluator into the review bundle."""
from hashlib import sha256
from pathlib import Path
import shutil

from study_common import TASK, digest, load, save


def key(text):
    return sha256(text.encode("utf-8")).hexdigest()


def main():
    out = TASK / "reproduction/native_nuplan"
    code = out / "src"
    code.mkdir(parents=True, exist_ok=True)
    names = ("engine_nuplan.py", "engine_acquire.py", "acquisition_trace.py", "engine_policy_campaign.py")
    hashes = {name:digest(TASK / "src" / name) for name in names}
    for name in names:
        shutil.copyfile(TASK / "src" / name, code / name)
    shutil.copyfile(TASK / "env/engine-requirements.txt", out / "tested-packages.txt")
    group = load(TASK / "inputs/engine-test24-sealed.json")["scenarios"]
    audit = {r["token"]:r["cases"] for r in load(TASK / "results/engine-leader-input-audit.json")["cases"]}
    original = {f.stem:f for f in (TASK/"results").glob("engine-formal-policy-main-*-of-2/????????????????.json")}
    if {r["token"] for r in group} != set(original) or len(original) != 24:
        raise ValueError("Native cohort incomplete")
    cases = []
    for i,r in enumerate(group):
        row = load(original[r["token"]])
        if not row["full_geometry_parity"] or row["run"]["code_sha256"] != hashes:
            raise ValueError("Actual experiment uses different source code")
        truth = {(v["action"],v["world"]):int(v["bit"]) for v in row["methods"]["stock"]["records"]}
        bits = [[truth[a,w] for w in row["run"]["worlds"]] for a in row["run"]["actions"]]
        cases.append(dict(index=i+1, city=r["city"], db_filename_sha256=key(Path(r["db"]).name),
                          anchor_sha256=key(r["token"]), lead_sha256=key(r["leader"]), lead_speed_m_s=r["lead_speed"],
                          native_bits=bits, queried={n:m["counts"]["queried"] for n,m in row["methods"].items()},
                          lead_center_offroad_worlds=[w for w,v in audit[r["token"]].items() if v["center_offroad_steps"]]))
    save(out/"cohort.json",dict(cases=cases, methods=row["run"]["methods"], actions=row["run"]["actions"],
                                worlds=row["run"]["worlds"], horizon_s=row["run"]["seconds"],
                                one_means="qualified", source_sha256=hashes))


if __name__ == "__main__":
    main()
