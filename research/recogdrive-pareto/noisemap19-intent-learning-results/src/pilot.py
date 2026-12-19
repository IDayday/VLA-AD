from assemble import *
from statistics import mean


def show(folder):
    def entry(arm):
        r = read(folder / arm / "summary.json")
        m = r["metrics"]["natural"]
        return [
            m[q]["mean"]
            for q in [
                "hit",
                "plan_hit",
                "pair",
                "single_PDMS",
                "single_F",
                "single_NC",
                "route_witness",
                "single_intent",
                "uniform_classes",
                "uniform_coverage",
                "uniform_best_zero_if_empty",
                "top3_best_zero_if_empty",
                "singleclass_best_zero_if_empty",
            ]
        ] + [r["train_s"], r["total_s"]]

    print(
        "arm hit plan pair PDMS F NC route intent classes cover best best3 best1 train_s total_s"
    )
    for a in mf.ARMS:
        if (folder / a / "summary.json").exists():
            print(a, *[round(x, 5) for x in entry(a)])


if __name__ == "__main__":
    show(work / sys.argv[1])
