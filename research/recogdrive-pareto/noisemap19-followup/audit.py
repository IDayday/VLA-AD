"""CPU only. Recalculate the published counts without opening any scene data."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
from collections import defaultdict

KIT = Path(__file__).resolve().parent
OLD = KIT.parent / "code" / "noisemap19"
EXPECTED = "652817abea84c2acbe66808f79f47b742a52c5d0"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    return json.loads((OLD / (name + ".json")).read_bytes())


def calculate():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled (no -O or PYTHONOPTIMIZE)")
    import runpy

    check(hashlib.sha256((OLD / "files.sha256").read_bytes()).hexdigest()
          == "efbb87a361dcb85e08ec789ada76f1b1a002a390e927158c4960dc92934deafb", "Mismatch with 652817a file manifest")
    runpy.run_path(str(OLD / "validate_public.py"), run_name="__main__")
    cov = read("e1")["coverage"]
    results = {"base_commit": EXPECTED, "primary_alternative": {}, "dual": {},
               "native_counts": {}, "explicit": {}}
    for k in (1, 4, 16, 64):
        counts = {}
        for s in "AB":
            def hits(g):
                return round(cov[g]["known"] * cov[g][s]["sem" + str(k)])
            a = hits("alternative")
            counts[s] = [hits("all") - a, a]
        results["primary_alternative"][str(k)] = counts
    for g in ("nav", "sta"):
        n = cov[g]["distinct"]
        results["dual"][g] = [n] + [round(n * cov[g]["both_modes_" + s]) for s in "AB"]
    inv = read("inversion")["native"]
    for s, records in inv.items():
        def group(name):
            v = records[name]
            return [v["n"]] + [round(16 * v["n"] * v[key]) for key in ("original", "native")]
        def subtract(a, b):
            return [x - y for x, y in zip(a, b)]
        results["native_counts"][s] = {
            "all": group("all"), "saved": group("saved"),
            "old_and_recovered": subtract(group("center"), group("saved")),
            "not_recovered": subtract(group("all"), group("center")),
        }
    c = read("ctrl1")
    v, n = c["B"]["all"], c["eligible"] * 12
    near, good, passed = [round(n * v[key]) for key in ("raw", "hit", "passes")]
    ex = results["explicit"]
    ex["near_pass_fail"] = [good, near - good]
    ex["far_pass_fail"] = [passed - good, n - passed - (near - good)]
    grouped = defaultdict(dict)
    with (OLD / "ctrl1_sums.csv").open() as f:
        for x in csv.DictReader(f):
            grouped[x["session"]][x["arm"]] = x
    check(len(grouped) == 39, "log count")
    for k in ["ade", "score", "passes", "hit", "semantic"]:
        den = "known" if k == "semantic" else "n"
        def rate(a, s):
            return float(a[s][k]) / int(a[s][den])
        d = [rate(a, "B") - rate(a, "base") for a in grouped.values()]
        ex[k] = dict(down=sum(y < -1e-8 for y in d), up=sum(y > 1e-8 for y in d),
                     median_delta=round(statistics.median(d), 8))
    ex["hit_up_pass_down"] = sum(
        float(a["B"]["hit"]) > float(a["base"]["hit"]) + 1e-8 and
        float(a["B"]["passes"]) < float(a["base"]["passes"]) - 1e-8
        for a in grouped.values() if a["B"]["n"] == a["base"]["n"])
    return results


if __name__ == "__main__":
    got = calculate()
    expected = json.loads((KIT / "baseline.json").read_bytes())
    check(got == expected, "Derived counts differ from baseline.json")
    print(json.dumps(got, ensure_ascii=False, indent=2))
    print("PASS: aggregate checks only, no GPU inference or simulation.")
