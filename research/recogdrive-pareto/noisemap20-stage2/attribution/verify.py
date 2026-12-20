"""Recompute score identities, paired differences, budgets and the full factorial contrast."""

from pathlib import Path
import math
import ast
import hashlib
import json

ROOT = Path(__file__).resolve().parent
ARMS = ("G0", "G1", "G2")
PANELS = ((256, 13, 4), (992, 31, 2))


def read(key):
    return json.loads((ROOT / (key + ".json")).read_bytes())


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def manifest():
    seen = set()
    for line in (ROOT / "files.sha256").read_text().splitlines():
        h, name = line.split("  ", 1)
        assert (
            name not in seen
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
        )
        seen.add(name)
        assert h == sha(name), name
    assert seen == {
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file() and p.name != "files.sha256" and "__pycache__" not in p.parts
    }
    run = read("run")
    for file, h in run["pins"].items():
        assert sha("code/" + file) == h
    assert len([k for k in seen if k.endswith(".json")]) == run["files"] + 1
    return run


def close(x, y, tol=0.00008):
    assert math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tol, (x, y)


def value(d, key):
    m, lo, h = d[key]
    assert all(map(math.isfinite, (m, lo, h))) and lo <= h
    return m


def check_level(v):
    s, f, r = [value(v, k) for k in ("S", "F", "R")]
    assert 0 <= r <= f + 1e-5 <= 100.0001 and r <= s + 0.0001
    close(f - r, value(v, "pass_progress_loss"))
    if "FH" in v:
        w, ws, wp = [value(v, k) for k in ("FH", "FHS", "FHP")]
        assert ws <= w + 0.0001 <= min(f, value(v, "H")) + 0.0002
        close(w - ws, value(v, "matched_progress_loss"))
        close(ws, (7 * w + 5 * wp) / 12)
        assert value(v, "matched90") <= w + 0.0001


def contrast(x, y, d):
    for k in set(x) & set(y) & set(d):
        close(value(d, k), value(x, k) - value(y, k))


def check_pool():
    bank = read("pool")
    for d in bank.values():
        for metric in ("R", "S", "matched_R", "matched_90"):
            v = d[metric]
            close(
                value(v, "all_best") - value(v, "native"),
                value(v, "request_avg") + value(v, "draw_avg"),
            )
            close(
                value(v, "other_key") - value(v, "native"), value(v, "other_key_gain")
            )
            close(
                value(v, "request_first"),
                value(v, "best_request_mean") - value(v, "native"),
            )
            close(
                value(v, "draw_first"),
                value(v, "native_best_draw") - value(v, "native"),
            )
        d = d["delivered"]
        close(
            value(d, "pass_hit_EP_loss"),
            value(d, "same_delivered_EP_room") + value(d, "remaining_EP_loss"),
        )
    for k, z in zip(
        ("native", "best_request_mean", "native_best_draw", "all_best", "other_key"),
        (74.63, 89.25, 85.28, 95.91, 88.49),
    ):
        close(value(bank["D0"]["R"], k), z, 0.0051)
    assert read("screen")["replay_calls"] == read("screen")["training_calls"] == 0
    width = read("width")
    assert width["logs"] == 81 and width["rows"] == 2048 and width["replays"] == 49152
    heads = read("heads/fit")
    assert heads["split"] == [6546, 1646, 512] and heads["logs"] == [81, 20, 25]
    assert (
        heads["training_calls_reused"] == 8192 * 24
        and heads["extra_teacher_calls"] == 0
    )
    assert [x["seed"] for x in heads["seeds"]] == [19, 37, 71] and heads["targets"] == [
        "FH",
        "FP",
        "FHP",
    ]
    assert heads["threshold"]["target"] == heads["threshold"]["actual"] == 308


def h_panel(j, n, logs, b):
    check = read("direct-checks")[j]
    assert (check["frames"], check["logs"], len(check["keys"])) == (n, logs, b)
    assert check["same_route_max_abs"] < 1e-6
    assert check["replay"] == 14 * n * b and check["calls_generated_H"] == 4 * n * b
    assert check["calls_generated_control"] == (0 if j else 2 * n * b)
    levels = read(f"report/{n}/levels")
    for d in levels.values():
        check_level(d)
    for ref in ("D0", "D0freq", "FullFP", "B"):
        for name, v in read(f"report/{n}/vs-" + ref).items():
            contrast(levels[name], levels[ref], v["difference"])
    result = read("report/primary")[j]
    assert result["primary"] == bool(j) and result["frames"] == n
    for name, diff in result["comparisons"].items():
        contrast(levels["H3"], levels[name], diff)
    gate = result["gate"]
    assert gate["required"] == dict(FH=0, FHS=0, S=-0.5, F=-1)
    for key, t in gate["required"].items():
        low = result["comparisons"]["FullFP"][key][1]
        assert gate["achieved"][key] == (low > t if key in ("FH", "FHS") else low >= t)
    assert gate["accepted"] == all(gate["achieved"].values())


def training(e):
    def functions(filename):
        tree = ast.parse((ROOT / "code" / filename).read_text())
        return {
            z.name: ast.dump(z)
            for z in tree.body
            if isinstance(z, (ast.FunctionDef, ast.ClassDef))
        }

    prior, final = functions("train_g.py"), functions("train_final.py")
    assert [k for k in prior if prior[k] != final[k]] == ["train"]
    table = read("g19/table")
    assert table["shape"] == [10, 85109]
    assert table["code"] == sha("code/generator_table.py") and table["protocol"] == sha(
        "code/design.md"
    )
    total = table["classes"]["overall"]
    assert total["slots"] == 851090
    for k, v in total["counts"].items():
        assert v == sum(table["classes"][str(i)]["counts"][k] for i in range(8))
    assert table["classes"]["0"]["counts"]["replaced"] == 0
    data = read("mechanism/training")
    assert data["plan"] == sha("code/mechanism.md")
    assert data["code"] == sha("code/mechanism_train.py")
    for epoch, steps in ((55, 3325), (60, 6650)):
        if epoch > e:
            break
        audit = read("g19/check-" + str(steps))
        assert (
            audit["completed_steps"] == steps
            and audit["frames"] == (epoch - 50) * 85112
        )
        assert audit["common"]["global_batch"] == 128
        script = "train_g" if epoch == 55 else "train_final"
        assert audit["common"]["code"] == sha(f"code/{script}.py")
        for arm in ARMS:
            start = f"g19/train/{arm}/"
            base = start if epoch == 55 else f"g19/final/{arm}/"
            config = read(base + "config")
            assert config["arm"] == arm and all(
                config[k] == v for k, v in audit["common"].items()
            )
            record = read(base + f"epoch{epoch}")
            assert record["step"] == epoch * 665 and len(record["sha"]) == 64
            if epoch == 60:
                receipt = read(base + "resume")
                first = read(start + "config")
                assert (
                    receipt["steps_before"] == 5985 and receipt["global_step"] == 39235
                )
                assert receipt["config"] == sha(start + "config.json")
                assert (
                    receipt["checked_interior"] == 6
                    and receipt["optimizer_tensors"] == 333
                )
                assert (
                    receipt["original_code"] == first["code"]
                    and receipt["code"] == config["code"]
                )
                assert receipt["lr_at_resume"] == config["lr_schedule"]["60"]
                assert receipt["lr_after_epoch"] == first["lr_schedule"]["60"]
                assert first["lr_schedule"]["60"] != config["lr_schedule"]["60"]
                first["code"] = config["code"]
                first["lr_schedule"]["60"] = receipt["lr_at_resume"]
                assert first == config
                last = read(base + "done")
                assert last["lr"] == receipt["lr_after_epoch"]
                assert read(start + "epoch60") == record
                assert last == audit["arms"][arm]["done"]
                assert (
                    last["steps"] == 6650
                    and last["frames"] == 851120
                    and last["config"] == sha(base + "config.json")
                )
        desc = data["targets"][str(epoch)]
        for k in ("masked", "changed"):
            x = desc[k]
            assert x["raw"]["row_change"] == desc["changed"]["slots"]
            assert (
                0
                <= x["raw_on_v2_semantic"]
                <= min(
                    x["raw"]["both_strict_or_conditional"], x["raw"]["semantic_change"]
                )
            )
            q = x["over_rms"]
            assert x["slots"] >= x["common_5m"] >= q[0] >= q[1] >= q[2] >= 0
        if epoch == 60:
            assert desc["masked"]["slots"] == total["counts"]["replaced"]
            assert desc["changed"]["slots"] == total["counts"]["contrast"]


def mechanism(n, e, arms):
    path = f"mechanism/{n}/{e}/"
    for arm, groups in read(path + "repeated").items():
        assert arm in arms
        assert groups["all"]["requests"] == 8 * n
        for group in groups.values():
            v = group["count"]
            for x in ("range10", "low_high", "matched", "high", "low"):
                a, b = v["a_" + x], v["b_" + x]
                assert (
                    0
                    <= v["both_" + x]
                    <= min(a, b)
                    <= max(a, b)
                    <= v["ten_" + x]
                    <= group["requests"]
                )
    for i, j in (("G2", "G1"), ("G1", "G0"), ("G2", "G0")):
        tag = f"{i}-minus-{j}"
        d = read(f"controls/{n}/{e}/" + tag)
        for name, x in read(path + tag).items():
            row = x["mean"]
            g = d["groups"][name]["single"]
            for m in ("FH", "FHS", "matched90"):
                for a, b in zip(row[m], g[m]):
                    close(a, b)

            def p(k):
                return value(row, k)

            close(sum(p(k) for k in ("gain", "loss", "common", "neither")), 100)
            close(p("gain") - p("loss"), p("FH"))
            for which in ("FHS", "matched90"):
                close(
                    p(which),
                    sum(p(which + "_" + k) for k in ("common", "gain", "loss")),
                )
            for q in ("loss", "gain"):
                close(
                    p(q),
                    sum(
                        p(q + "_" + k)
                        for k in ("only_pass_fail", "only_hit_fail", "both_fail")
                    ),
                )
                for x, y in (("already", "tracking"), ("near", "far")):
                    close(p(q + "_miss"), p(q + "_miss_" + x) + p(q + "_miss_" + y))
                close(
                    p(q + "_only_pass_fail") + p(q + "_both_fail"),
                    sum(p(k) for k in row if k.startswith(q + "_allocated_")),
                )


def generator(j, n, logs, w, e, refit):
    base = f"controls/{n}/{e}/"
    marks = read("frozen/index")[j]
    assert marks["rows"] == n and marks["logs"] == logs and len(marks["keys"]) == w
    arms = {k: read(base + k) for k in (ARMS if e > 50 else ("G50",))}
    generated = 0
    for arm, v in arms.items():
        a = v["meta"]
        assert (
            a["frames"] == n
            and a["keys"] == marks["keys"]
            and a["frozen"] == marks["frozen"]
        )
        assert (
            a["calls_control"] == n * 16
            and a["calls_direct"] == n * 3 * w
            and a["calls_solo"] == n
            and a["calls_coverage"] == 128 * n
        )
        assert a["replayed"] == n * (145 + 3 * w) and a["generated"] == (
            a["replayed"] if e > 50 else 0
        )
        generated += a["generated"]
        for d in v["direct"].values():
            check_level(d)
        for d in v["groups"].values():
            check_level(d["single"])
        if e > 50:
            assert a["weights"] == read(f"g19/train/{arm}/epoch{e}")["sha"]
    if e == 50:
        return generated
    arms["G50"] = read(f"controls/{n}/50/G50")
    for i, arm in enumerate(ARMS):
        for before in (*ARMS[:i], "G50"):
            d = read(base + arm + "-minus-" + before)
            for group, x in d["groups"].items():
                contrast(
                    arms[arm]["groups"][group]["single"],
                    arms[before]["groups"][group]["single"],
                    x["single"],
                )
            for route, x in d["direct"].items():
                contrast(arms[arm]["direct"][route], arms[before]["direct"][route], x)
    mechanism(n, e, arms)
    f = read(base + "factorial")
    assert f["frames"] == n and f["logs"] == logs
    for group in ("all", "switched"):
        d = f[group]
        for metric in d["total"]:

            def get(k):
                return value(d[k], metric)

            if group == "all":

                def v(arm, route):
                    return value(arms[arm]["direct"][route], metric)

                for arm in ("G0", "G2"):
                    close(get("route_" + arm), v(arm, "H3") - v(arm, "FullFP"))
                for route in ("H3", "FullFP"):
                    close(get("generator_" + route), v("G2", route) - v("G0", route))
            close(get("total"), get("route") + get("generator"))
            close(get("route"), (get("route_G0") + get("route_G2")) / 2)
            close(get("generator"), (get("generator_H3") + get("generator_FullFP")) / 2)
            close(get("interaction"), get("route_G2") - get("route_G0"))
            close(get("interaction"), get("generator_H3") - get("generator_FullFP"))
    if e == 60 and refit:
        deploy = read(base + "deployment-delta")
        reads = {}
        for arm in ("G0", "G2"):
            d = read(base + "refit-" + arm)
            reads[arm] = d
            proof = read(f"g19/refit/{arm}/refit-proof")
            assert (
                d["generated"] == d["replayed"] == 2 * n * w
                and d["generator"] == proof["full"]["frozen"]
            )
            assert proof["inputs_equal"] and proof["training_replays"] == 8192 * 25
            for route in ("FullFP", "H3"):
                check_level(d[route]["level"])
                contrast(
                    d[route]["level"],
                    arms[arm]["direct"][route],
                    d[route]["refit_minus_frozen"],
                )
        for route in ("FullFP", "H3"):
            contrast(
                reads["G2"][route]["level"], reads["G0"][route]["level"], deploy[route]
            )
    return generated


def main():
    run = manifest()
    check_pool()
    training(run["epoch"])
    total = 0
    for j, (n, logs, b) in enumerate(PANELS):
        h_panel(j, n, logs, b)
        for e in range(50, run["epoch"] + 1, 5):
            total += generator(j, n, logs, b, e, run["refit"])
    assert total == 3 * 189984 * ((run["epoch"] - 50) // 5)
    print("PASS attribution", run["epoch"], run["refit"], run["files"], total)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    main()
