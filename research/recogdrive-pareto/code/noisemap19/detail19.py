import numpy as np, csv, json, gzip


def more(D, O, base, c, summary, arrays, ade, ok, mode, by, ci, pair, tgt, ds, rnd):
    N = len(pair)
    vv = c["A"]["valid"]
    known = vv & (c["A"]["mode"] >= 0)

    def out(v, m):
        return dict(n=int(m.sum()), **{k: by(z, m) for k, z in v.items()})

    q = {}
    inv = {}
    vals = {}
    native = {}
    samples = {}
    for s in "AB":
        d = arrays("inv2", s, pair)
        inv[s] = d
        assert np.array_equal(d["target"][:, :4], tgt)
        p = d["p"]
        y = d["score"]
        v = ok(y)
        b = c[s]
        m = mode(d["xy"], d["v"][:, None], d["lane"])
        xy = base[s]["xy"][:N, 112:]
        geom = ade(d["target"], p[:, :5])
        pos = geom[:, :4]
        r = geom[:, 4]
        src = d["z"][:, :4]
        norm = np.linalg.norm(src.reshape(N, 4, -1), axis=-1)
        track = ade(xy, d["xy"][:, :4])
        center = v[:, :4] & (pos <= 0.5)
        behavior = v[:, :4] & (m[:, :4] == b["mode"]) & known
        both = behavior & center
        vals[s] = dict(
            pre=b["hit64"], hit=center, beh=behavior, both=both, err=pos, norm=norm
        )

        def sub(mask):
            mask = vv & mask
            miss = mask & ~b["hit64"]
            return dict(
                n=int(mask.sum()),
                raw=by(pos <= 0.5, mask),
                pre=by(b["hit64"], mask),
                median=float(np.median(pos[mask])),
                pass_rate=by(v[:, :4], mask),
                hit=by(center, mask),
                hit_n=int((center & mask).sum()),
                gain_ci=ci(center * 1.0 - b["hit64"], mask),
                missed=int(miss.sum()),
                saved=int((miss & center).sum()),
                recovered=by(center, miss),
                semantic_pre=by(b["semantic"], mask & known),
                semantic=by(behavior, mask & known),
                joint=by(both, mask & known),
                semantic_miss=by(behavior, mask & known & ~b["semantic"]),
                track=by((track <= 0.5) & v[:, :4], mask),
                native1=by((ade(tgt, p[:, -4:]) <= 0.5) & v[:, -4:], mask & center),
                norm=float(np.median(norm[mask & center])),
                off=by(norm > 6.62, mask & center),
                far0=by(center, mask & (b["nearest"] > 2)),
                strict25=by((pos <= 0.25) & v[:, :4], mask),
                loose1=by((pos <= 1.0) & v[:, :4], mask),
            )

        res = {
            k: sub(w)
            for k, w in [
                ("all", True),
                ("nav", np.arange(4) < 2),
                ("sta", np.arange(4) >= 2),
                ("high", b["high"]),
                ("alt", np.arange(4) % 2 == 1),
            ]
        }
        res["controls"] = dict(
            n=N,
            median=float(np.median(r)),
            p95=float(np.percentile(r, 95)),
            hit=float((r <= 0.5).mean()),
            max_batch=float(d["delta"].max()),
            batch95=float(np.percentile(d["delta"], 95)),
            changed=int(
                ((ade(d["target"], d["center"]) <= 0.5) != (geom <= 0.5)).sum()
            ),
            mean_norm=float(
                np.linalg.norm(base[s]["z"][:N].reshape(-1, 24), axis=-1).mean()
            ),
            q95_prior=float(
                np.percentile(
                    np.linalg.norm(base[s]["z"][:N].reshape(-1, 24), axis=-1), 95
                )
            ),
            trace=np.median(
                np.minimum(d["trace"][:, :, :4], d["trace"][:, :, 5:9]), axis=(0, 2)
            ).tolist(),
        )
        assert np.allclose(
            np.linalg.norm(d["dirs"].reshape(-1, 24), axis=1), 1, atol=2e-5
        )
        pack = lambda a: a[:, 5:165].reshape(N, 4, 4, 10, *a.shape[2:])
        hits = pack(v) & (ade(pack(p), tgt[:, :, None, None]) <= 0.5)
        semantic = pack(v) & (pack(m) == b["mode"][:, :, None, None])
        moves = ade(pack(d["xy"]), d["xy"][:, :4, None, None])
        stable = vv & center
        pr = []
        for i, radius in enumerate((0.05, 0.25, 1.0, 2.0)):
            record = dict(radius=radius)
            for name, sl in [("random", slice(8)), ("gradient", slice(8, 10))]:
                mean = lambda x: x[:, :, i, sl].mean(-1)
                rr = out(
                    dict(hit=mean(hits), pass_rate=mean(pack(v)), move=mean(moves)),
                    stable,
                )
                rr["semantic"] = by(mean(semantic), behavior)
                rr["semantic_n"] = int(behavior.sum())
                rr["joint"] = by(mean(hits & semantic), both)
                rr["joint_n"] = int(both.sum())
                rr["robust"] = by(mean(hits) >= 0.75, stable)
                record[name] = rr
            record["diff"] = ci(
                hits[:, :, i, 8:].mean(-1) - hits[:, :, i, :8].mean(-1), stable
            )
            pr.append(record)
        res["perturb"] = pr
        vals[s]["robust"] = hits[:, :, :, 0:8].mean(-1)
        vals[s]["grad"] = hits[:, :, :, 8:].mean(-1)
        q[s] = res
        print("E2", s, res["all"], res["controls"], flush=True)
        if (D / "native1" / s / "OK").exists():
            a = arrays("native1", s, pair)
            assert np.array_equal(a["z"], src)
            f = lambda x: x[:, 16:80].reshape(N, 4, 16, *x.shape[2:])
            valid = ok(a["score"])
            mm = mode(a["xy"], a["v"][:, None], a["lane"])
            t = (ade(f(a["p"]), tgt[:, :, None]) <= 0.5) & f(valid)
            orig = (ade(a["p"][:, None, :16], tgt[:, :, None]) <= 0.5) & valid[
                :, None, :16
            ]
            bv = f(valid) & (f(mm) == b["mode"][:, :, None])
            bo = valid[:, None, :16] & (mm[:, None, :16] == b["mode"][:, :, None])
            vals[s]["native"] = t.mean(2)
            vals[s]["nbase"] = orig.mean(2)
            parts = {}
            for name, mask in [
                ("all", vv),
                ("center", stable),
                ("saved", stable & ~b["hit64"]),
                ("joint", both),
            ]:
                parts[name] = out(
                    dict(
                        native=t.mean(2),
                        original=orig.mean(2),
                        any=t.any(2),
                        frequent=(t.mean(2) >= 0.75),
                        valid=f(valid).mean(2),
                    ),
                    mask,
                )
                parts[name]["ci"] = ci(t.mean(2) - orig.mean(2), mask)
            parts["behavior"] = out(
                dict(native=bv.mean(2), original=bo.mean(2)), behavior
            )
            xy = a["xy"]
            parts["channel"] = []
            for j in range(6):
                ix = slice(80 + 8 * j, 88 + 8 * j)
                delta = ade(xy[:, :8], xy[:, ix]).mean(1)
                parts["channel"].append(
                    dict(
                        ade=ci(delta), flip=float((valid[:, :8] != valid[:, ix]).mean())
                    )
                )
            parts["original_delta"] = float(
                abs(base[s]["p"][:N, 64:80] - a["p"][:, :16]).max()
            )
            native[s] = parts
            print("native", s, parts["center"], flush=True)
    q["paired_diff"] = {
        k: ci(vals["B"][k] * 1.0 - vals["A"][k], vv if k == "hit" else known)
        for k in ("hit", "beh", "both")
    }
    q["native"] = native
    (O / "inversion.json").write_text(json.dumps(q, indent=2))
    with gzip.open(O / "targets.csv.gz", "wt") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "row",
                "log",
                "token",
                "bank",
                "position",
                "index",
                "grade5",
                "pdms",
                "lane_progress_timing",
                "actor",
                "e1_min_ade",
                "e1_geom",
                "e1_mode",
                "inv_ade",
                "inv_geom",
                "inv_mode",
                "inv_norm",
                "random_025",
                "grad_025",
                "random_1",
                "grad_1",
                "native_baseline",
                "native_control",
            ]
        )
        for i, row in enumerate(pair):
            for j in range(4):
                bank = "nav" if j < 2 else "sta"
                for s in "AB":
                    z = vals[s]
                    d = c[s]
                    w.writerow(
                        [
                            row["idx"],
                            row["log"],
                            row["token"],
                            bank,
                            j % 2,
                            row[bank][j % 2],
                            int(vv[i, j]),
                            d["score"][i, j],
                            d["mode"][i, j],
                            s,
                            d["nearest"][i, j],
                            int(d["hit64"][i, j]),
                            int(d["semantic"][i, j]),
                            z["err"][i, j],
                            int(z["hit"][i, j]),
                            int(z["beh"][i, j]),
                            z["norm"][i, j],
                            z["robust"][i, j, 1],
                            z["grad"][i, j, 1],
                            z["robust"][i, j, 2],
                            z["grad"][i, j, 2],
                            z["nbase"][i, j] if "nbase" in z else "",
                            z["native"][i, j] if "native" in z else "",
                        ]
                    )
    with gzip.open(O / "random.csv.gz", "wt") as f:
        w = csv.writer(f)
        w.writerow(["token", "log", "actor", *ds["A"]])
        for i, row in enumerate(rnd):
            for s in "AB":
                w.writerow(
                    [row["token"], row["log"], s, *[x[i] for x in ds[s].values()]]
                )
    if (D / "ctrl1/A/OK").exists():
        from eval_ctrl import control

        control(D, O, pair, c, tgt, ade, by, ok, mode)
    np.savez_compressed(
        O / "examples.npz",
        **{
            k + s: y
            for s in "AB"
            for k, y in [
                ("targets", tgt),
                ("inv", inv[s]["p"][:, :4]),
                ("before", base[s]["p"][:N, :64]),
                ("y", base[s]["score"][:N, :64]),
                ("iv", inv[s]["score"][:, :4]),
            ]
        },
    )
