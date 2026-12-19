"""Independent 10 Hz V1 rescoring. Report all changed labels, fail on any."""

from device import *


def score_old(r, p):
    replay.fast = False
    return score(r, p)


def main(tags):
    start = time.monotonic()
    with cf.ProcessPoolExecutor(
        4, mp_context=mp.get_context("fork"), initializer=replay.init
    ) as pool:
        for tag in tags:
            extra = "extra" in tag
            d = root / tag
            path = d / f"confirm{rank:02d}.json"
            if path.exists():
                continue
            file = d / f"{rank:02d}.npz"
            if not file.is_file():
                continue
            rr = {r["idx"]: r for r in rows(extra)}
            with np.load(file) as a:
                p = a["p"]
                y = a["score"]
                x = a["xy"]
                l = a["lane"]
                r = [rr[i] for i in a["idx"]]
                assert [b["token"] for b in r] == a["token"].tolist()
            if tag == "extra/base1/B":
                p = np.concatenate((p, np.array([b["target"] for b in r], "f")), axis=1)
            jobs = []
            largest = np.zeros(4)
            for i, b in enumerate(r):
                jobs.append(pool.submit(score_old, b, p[i]))
                if len(jobs) >= 4 or i == len(r) - 1:
                    for j, f in enumerate(jobs, i + 1 - len(jobs)):
                        a = f.result()
                        e = np.array(
                            [
                                abs(a["score"] - y[j]).max(),
                                abs(a["xy"] - x[j]).max(),
                                (a["lane"] != l[j]).sum(),
                                (ok(a["score"]) != ok(y[j])).sum(),
                            ]
                        )
                        largest = np.maximum(largest, e)
                    jobs = []
            assert (largest < np.array([1e-6, 1e-5, 1, 1])).all(), largest
            put(
                path,
                dict(
                    frames=len(r),
                    plans=len(r) * p.shape[1],
                    max=largest,
                    cumulative_s=time.monotonic() - start,
                ),
            )
            print(tag, rank, len(r), largest, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
