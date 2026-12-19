"""Recompute private plans with scalar conversion and full drivable geometry."""

from split_ic import X, old
import recheck as rc
import data19 as d
import sys

base = rc.rows
for tag in sys.argv[1:]:
    if tag.startswith(("grid/", "schedule/")):
        d.root = old
        rc.rows = base
    else:
        part = tag.split("/")[1]
        if part == "reference":
            part = "cal"
        rc.rows = lambda extra: d.get(X / "samples.json")[part]
    rc.main([tag])
