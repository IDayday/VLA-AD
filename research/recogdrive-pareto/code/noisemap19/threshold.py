from analysis19 import *

sweep = {}
for s in "AB":
    a = arrays("base1", s, pair)
    d = arrays("inv2", s, pair)
    b = arrays("native1", s, pair)
    v = ok(a["score"][:, 112:])
    dd = ade(tgt[:, :, None], a["p"][:, None, :64])
    dd = np.where(ok(a["score"][:, None, :64]), dd, np.inf).min(2)
    inv = ade(tgt, d["p"][:, :4])
    na = ade(tgt[:, :, None], b["p"][:, 16:80].reshape(N, 4, 16, 8, 3))
    ctrl = ade(tgt[:, :, None], b["p"][:, None, :16])
    norm = np.linalg.norm(d["z"][:, :4].reshape(N, 4, -1), axis=-1)
    prior = np.linalg.norm(a["z"].reshape(-1, 24), axis=-1)
    pool = {}
    for cut in (0.25, 0.5, 1.0):
        pre = v & (dd <= cut)
        found = v & (inv <= cut) & ok(d["score"][:, :4])
        saved = found & ~pre
        native = ok(b["score"][:, 16:80]).reshape(N, 4, 16) & (na <= cut)
        match = (ctrl <= cut) & ok(b["score"][:, None, :16])
        labels = {}
        for k, sel in [
            ("all", True),
            ("nav", np.arange(4) < 2),
            ("sta", np.arange(4) >= 2),
        ]:
            m = saved & sel
            labels[k] = dict(
                targets=int((v & sel).sum()),
                pre=int((pre & sel).sum()),
                inv=int((found & sel).sum()),
                saved=int(m.sum()),
                native_any=int(native[m].any(1).sum()),
                native_hits=int(native[m].sum()),
                ordinary_hits=int(match[m].sum()),
                ordinary_any=int(match[m].any(1).sum()),
                outside95=float((norm[found & sel] > np.percentile(prior, 95)).mean()),
            )
        pool[str(cut)] = labels
    sweep[s] = pool
(O / "threshold.json").write_text(json.dumps(sweep, indent=2))
for s in "AB":
    for t, x in sweep[s].items():
        print(s, t, x["all"])
print("ctrl", read(O / "ctrl2.json")["A-base"]["hit"])
