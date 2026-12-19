from fit_ic import *

if __name__ == "__main__":
    rr, d = extract("fit")
    files = sorted((X / "other/fit").glob("*.npz"))
    assert len(files) == 16
    a = join(
        [
            {k: v[k] for k in ("idx", "token", "score", "z", "w")}
            for f in files
            for v in [np.load(f)]
        ],
        rr,
    )
    phi = features(d["obs"], np.zeros((len(rr), 96, 24)))
    weights = {}
    for i in range(3):
        for j, k in enumerate(("z", "w")):
            y = a["score"][:, (2 * i + j) * 96 : (2 * i + j + 1) * 96, 0]
            g = (
                a[k][:, i].reshape(len(rr), 96, 24)
                * (y - y.mean(1, keepdims=True))[..., None]
                * (96 / 95)
            )
            weights[k + str(i)] = ridge(phi, g)
    np.savez(X / "others.npz", **weights)
