from traffic19 import *

load19()
init()
for a in map(json.loads, open(DIR / "actors.jsonl")):
    if not a["cross"]:
        continue
    x = scene(a["row"])
    tr = tracks(x)
    line = x.c.centerline.linestring
    print(
        "cross",
        x.speed,
        line.length,
        line.project(sh.Point(x.o[:2])),
        x.o[2],
        len(x.c.route_lane_ids),
        [k[1:] for k in cross_events(x, tr)],
    )
    ctx = rel.annot(x, reasons(x))
    print("early", rel.early_filter(x, ctx), "initial", len(ctx.initial))
    obstacles(x)
    x.official(original(x))
    p, ix = read_plans(x)
    p = np.concatenate([p, original(x)[None]])
    p = p[valid(x, p)]
    stats = Counter()
    a, z = rel.run_checks(x, ctx, p, np.zeros(len(p)), np.arange(len(p)), stats)
    print("passed", len(a), stats)
