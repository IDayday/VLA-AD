"""Check published counts and loader semantics using anonymous aggregates and a synthetic fixture."""

from dataset import *
import tempfile


def verify_aggregate():
    s = json.loads(Path(__file__).with_name("summary.json").read_text())
    a = s["splits"]["navtrain_all"]
    o = s["original"]
    b = s["added"]
    assert a["nonempty"] == a["at_least_two"] == a["scenes"] == s["frozen"] + s["changed"] == 103288
    assert o["plans"] + b["count"] == a["plans"] == sum(u["count"] for u in s["kind"].values())
    assert s["test_intersection"] == 0 and s["navtest_tokens"] == 12146
    assert s["pair"]["eligible"] + s["pair"]["near_count"] == a["scenes"]
    assert s["pair"]["min_m"] >= 0.25 and s["pair"]["near_max_m"] < 0.25
    assert b["pass_three"] == b["count"] == sum(b["evidence"]) == sum(b["ids"])
    assert max(s["replay"]["max_recheck_delta"][i] for i in [0, 1, 3, 4, 5]) < 1.0e-6
    assert len(s["classes"]) == 8 and list(NAMES) == s["classes"]
    for view in [s["original"], s["filtered"], s["strict_v2"], *s["splits"].values()]:
        assert view["plans"] == sum(view["by_class"])
        assert view["scenes"] == sum(view["histogram"])
        assert view["multi_class"] == sum(view["histogram"][2:])
        assert view["nonempty"] == sum(view["histogram"][1:])
        assert sum(view["scenes_by_class"]) == sum(k * n for k, n in enumerate(view["histogram"]))
    for key in ["scenes", "plans", "multi_class", "filled", "eligible_pairs", "logs"]:
        assert sum(s["splits"][k][key] for k in SPLIT) == a[key]
    for key in ["by_class", "scenes_by_class", "histogram"]:
        assert np.array_equal(np.sum([s["splits"][k][key] for k in SPLIT], axis=0), a[key])
    assert np.array_equal(np.add(o["by_class"], b["ids"]), a["by_class"])
    assert a["multi_class"] >= s["pair"]["mixed_intent"]


def fixture():
    with tempfile.TemporaryDirectory() as dr:
        p = Path(dr)
        (p / "READY.json").write_text("{}")
        for k, v in dict(
            tokens=["one", "two"],
            split=[0, 2],
            offset=[0, 2, 4],
            plan=np.zeros((4, 8, 3), "f"),
            intent=[1, 4, 0, 0],
            kind=[1, 2, 3, 5],
            filtered=[True, False, False, False],
            pair=[[0, 1], [-1, -1]],
            pace=[1, 1, 0, 0],
            evidence=[0, 0, 2, 2],
            tier=[1, 2, 0, 0],
            aux=[-1, -1, 0, 1],
            parent=[1, 2, -1, 4],
        ).items():
            np.save(p / (k + ".npy"), v)
        np.savez(
            p / "details.npz",
            physical=np.array([True, False]),
            follow=np.array([True, True]),
            score=np.zeros((2, 7)),
        )
        assert len(NavTrain8(p, "eval", "motion")[0]["index"]) == 1
        assert len(NavTrain8(p, "eval", "five")[0]["index"]) == 0
        train = NavTrain8(p)
        assert len(train) == 1 and train.sample("one", np.random.default_rng(0), 4)["intent"] == 4
        assert train.pair(0)["index"].tolist() == [0, 1]
        try:
            train["two"]
        except KeyError:
            pass
        else:
            raise AssertionError("split leak")
        assert NavTrain8(p, "navtrain_all").pair(1) is None
        assert len(NavTrain8(p, "eval", "filtered")[0]["plan"]) == 0
        assert NavTrain8(p, "train", "strict_v2")[0]["intent"].tolist() == [1]


if __name__ == "__main__":
    verify_aggregate()
    fixture()
    print("PASS aggregate cross-checks, split isolation and loader behavior")
