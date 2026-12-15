"""Export the matched score cube and observed path support for the paired checkpoints."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from v2.contrast import input_frames

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CUBE = ("aa", "aab", "aba", "ext_ab", "ext_ba", "bab", "bba", "bb")


def export_factors(destination):
    primary = pd.read_csv(RESULTS/"analysis-main/scene-metrics.csv.gz", dtype={"token":str})
    primary = primary.set_index("token").sort_index()
    folders = [RESULTS/"v2"/name for name in ("dlc-qwen-test-20261122", "dlc-qwen-pace-20261122")]
    frames, _ = input_frames(folders)
    index = primary.index
    if len(index) != 12146 or not frames["aa"].index.equals(index):
        raise ValueError("v1/v2 anchor rosters differ")
    columns = pd.DataFrame(index=index)
    columns["recording"] = primary["log_id"].str.replace(r"_\d+_\d+$", "", regex=True)
    for arm in CUBE:
        columns["v1_"+arm] = primary[arm+".score"]
        columns["v2_"+arm] = frames[arm]["score"]
    for arm,path_range,request in (("ab","len_ext_a","len_b"), ("ba","len_ext_b","len_a")):
        supported = primary[request] <= primary[path_range]+1e-8
        columns["v1_"+arm+"_supported"] = supported.astype(int)
        weighted = frames["ext_"+arm].sort_values(["log_name","start_time"])
        current = supported.reindex(weighted.index)
        previous = current.groupby(weighted.log_name).shift()
        adjacent = weighted.groupby("log_name").start_time.diff().between(0,.55,inclusive="right")
        if not adjacent.equals(weighted.two_frame_extended_comfort.notna()):
            raise ValueError("Predecessor rule mismatch")
        columns["v2_"+arm+"_supported"] = (current & ~(adjacent & previous.eq(False))).astype(int)
    for version,n in ((1,11373),(2,11118)):
        common = columns[[f"v{version}_ab_supported",f"v{version}_ba_supported"]].min(axis=1)
        if common.sum()!=n:
            raise ValueError("Support count mismatch")
    if not np.isfinite(columns.drop(columns="recording").to_numpy()).all():
        raise ValueError("Incomplete score cube")
    columns.to_csv(destination/"qwen_factorial.csv.gz", compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    destination=ROOT/"delivery/replication/outcomes"
    export_factors(destination)
