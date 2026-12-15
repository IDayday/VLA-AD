"""Six initial CoC epochs, then three more whenever the last epoch is a best."""

import math


INITIAL = 6
BLOCK = 3
METRICS = ("pdms", "epdms")


def horizon(epoch):
    return INITIAL if epoch <= INITIAL else INITIAL + BLOCK * ((epoch - INITIAL + BLOCK - 1) // BLOCK)


def decide(rows):
    through = len(rows)
    if through < INITIAL or (through - INITIAL) % BLOCK:
        raise ValueError("Continuation requires a complete six-epoch or three-epoch block")
    if any(row["epoch"] != epoch or row["status"] != "PASS" or row["coverage"] != 12146
           or row["seed"] != 20261121 or not all(math.isfinite(row[metric]) for metric in METRICS)
           for epoch, row in enumerate(rows, start=1)):
        raise ValueError("Continuation requires all complete NAVTEST scores on the same seed")
    signals = {}
    for metric in METRICS:
        best = max(row[metric] for row in rows)
        signals[metric] = dict(last=rows[-1][metric], best=best,
                               best_epochs=[row["epoch"] for row in rows if row[metric] == best],
                               last_is_best=rows[-1][metric] == best)
    extend = any(signal["last_is_best"] for signal in signals.values())
    return dict(status="CONTINUE" if extend else "STOP", through_epoch=through,
                next_through_epoch=through + BLOCK if extend else None, scores=signals)
