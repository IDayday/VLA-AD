SEED = 12139900
EPOCH = 1614
C2_END = 32280
TURN = 15000
START_STOPS = [64, 300, 600, 1200, 1614, 2400, 3000, 3228, 4200, 4842]


def schedule(tag, step):
    assert tag in ("public", "e170")
    local = step - TURN if tag == "e170" and step > TURN else step
    scale = 1.0 if tag == "e170" and step <= TURN else 0.2
    epoch, offset = divmod(local - 1, EPOCH)
    return epoch, offset, scale


def config(tag):
    assert tag in ("public", "e170")
    later = START_STOPS + list(range(5649, C2_END + 1, 807))
    if tag == "public":
        stops = later
    else:
        stops = sorted(
            set(
                START_STOPS
                + list(range(5649, TURN, 807))
                + [6000, 9000, 12000, TURN]
                + [TURN + x for x in later]
            )
        )
    return dict(
        node="single-node",
        route=tag,
        seed=SEED,
        pair_weight=0.01,
        local_lr=0.001,
        warmup=4,
        lr_scale=0.2 if tag == "public" else 1.0,
        stops=stops,
    )
