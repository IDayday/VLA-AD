"""Exploratory partial alignment test after the strong Push-T arm saturated."""

from common19 import *
import robot, identify
from multiprocessing import get_context


def run():
    out = W / "weak"
    out.mkdir(exist_ok=True)
    robot.weights = np.load(W / "robot_policy.npz")["weights"]
    assert (
        hashlib.sha256(robot.weights.tobytes()).hexdigest()
        == get(W / "robot_setup.json")["policy_hash"]
    )
    st = time.monotonic()
    with get_context("fork").Pool(6, initializer=robot.init) as ex:
        for tag, start, n in [
            ("pilotpairs", 2200, 64),
            ("dictionary", 2300, 512),
            ("reference", 2900, 256),
            ("assessment", 3200, 256),
        ]:
            ids = np.arange(start, start + n)
            if not (out / (tag + "_robot.npz")).exists():
                a = np.array(
                    ex.map(robot.run, [(int(i), tag) for i in ids], chunksize=3)
                )
                np.savez(
                    out / (tag + "_robot.npz"),
                    ids=ids,
                    a=a,
                    elapsed=time.monotonic() - st,
                )
                print(tag, a.shape, time.monotonic() - st, flush=True)
    identify.W = out
    g = np.random.default_rng(872311)
    v = g.normal(size=(64, 24))
    v[:, :2] = 0
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v[3] *= np.sqrt(0.96)
    v[3, 0] = -0.2
    identify.D = v
    a, b, c, d = [
        identify.records(identify.inputs(True, tag))[0]
        for tag in ("dictionary", "reference", "assessment", "pilotpairs")
    ]
    r, m, z = identify.summarize("partial", 0, a, b, c, d)
    csvwrite(out / "curves.csv", r)
    csvwrite(out / "moments.csv", m)
    put(out / "identification.json", z)


if __name__ == "__main__":
    run()
