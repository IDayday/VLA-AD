"""Local supervised pretraining and independent directional trials in Gym Push-T."""

from common19 import *
from antithetic import draws
from multiprocessing import get_context
from gym_pusht.envs.pusht import PushTEnv

R = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
goal = np.array([256.0, 256.0])


def init():
    global env
    env = PushTEnv()


def reset(d, shift):
    start = goal - R[:, 1] * d
    cog = np.array([0.0, 45.0])
    # In this version setting angle after position rotates about center of mass.
    raw = start - cog + R @ cog
    env.reset(
        options={"reset_to_state": np.r_[start + R @ [shift, -40], raw, np.pi / 4]}
    )
    assert np.linalg.norm(env.block.position - start) < 1e-6
    return start


def episode(d, shift, commands):
    origin = reset(d, shift)
    start = env._get_coverage()
    assert start < 0.95
    high = 0.0
    for i, act in enumerate(origin + commands @ R.T):
        _, r, s, _, info = env.step(act)
        high = max(high, info["coverage"])
        if s:
            break
    return [float(s), high, i + 1, start]


def task(idx):
    g = np.random.default_rng(709123 + idx)
    d = g.uniform(46, 92)
    shift = g.uniform(-5, 5)
    return d, shift, np.array([1, (d - 70) / 20, shift / 5])


def teacher(idx):
    d, b, x = task(idx)
    act = np.stack(
        [np.full(36, 1.25), np.minimum(d - 15, -35 + 4 * np.arange(1, 37))], 1
    )
    return x, act, episode(d, b, act)


def run(key):
    idx, tag = key
    d, b, x = task(idx)
    z = draws(idx, tag)[:, 0]
    mu = (x @ weights).reshape(36, 2)
    result = []
    for u in z.reshape(-1, 6, 24):
        ctrl = mu.copy()
        # Draw the contact offset first. Resample residuals by control segment.
        ctrl[:, 0] += 2.6 * u[0, 0] + np.repeat(1.8 * u[1:5, 0], 9)
        ctrl[:, 1] += 1.5 * u[0, 1] + np.repeat(u[1:5, 1], 9)
        result.append(episode(d, b, ctrl))
    return np.array(result).reshape(*z.shape[:3], 4)


if __name__ == "__main__":
    st = time.monotonic()
    with get_context("fork").Pool(6, initializer=init) as ex:
        train = ex.map(teacher, range(192))
    x, act, res = map(np.array, zip(*train))
    mask = res[:, 0] > 0
    assert mask.sum() > 64
    weights = np.linalg.lstsq(x[mask], act[mask].reshape(mask.sum(), -1), rcond=None)[0]
    np.savez(W / "robot_policy.npz", weights=weights)
    put(
        W / "robot_setup.json",
        dict(
            teacher=len(x),
            success=mask.sum(),
            steps=res[:, 2].sum(),
            pretrain_s=time.monotonic() - st,
            policy_hash=hashlib.sha256(weights.tobytes()).hexdigest(),
        ),
    )
    print("teacher", mask.sum(), time.monotonic() - st)
    with get_context("fork").Pool(6, initializer=init) as ex:
        for tag, start, n in [
            ("pilotpairs", 200, 64),
            ("dictionary", 300, 512),
            ("reference", 900, 256),
            ("assessment", 1200, 256),
        ]:
            a = np.array(
                ex.map(run, [(i, tag) for i in range(start, start + n)], chunksize=3)
            )
            np.savez(
                W / (tag + "_robot.npz"),
                ids=np.arange(start, start + n),
                a=a,
                elapsed=time.monotonic() - st,
            )
            print(tag, a.shape, a[..., 0].mean(), time.monotonic() - st, flush=True)
