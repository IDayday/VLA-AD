"""Export compact, path-free aggregates that reproduce the paper's main numerical comparisons."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from v2.contrast import group_values, MAPPING
from export_factors import export_factors

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "delivery/replication/outcomes"
ARMS = ["aa", "bb", "anchored", "free_clock", "retime"]
DISPLAY = {"aa":"supervised", "bb":"reinforced", "anchored":"measured_speed_cubic"}

def navsim(name, folder, hard=False, arms=ARMS, extra=None):
    receipt = json.loads((folder/"acceptance.json").read_text())
    assert receipt["status"] == "accepted"
    merged = None
    arm_sources={arm:folder for arm in arms}
    arm_sources.update(extra or {})
    for arm,source_folder in arm_sources.items():
        receipt=json.loads((source_folder/"acceptance.json").read_bytes())
        assert receipt["status"]=="accepted"
        src = pd.read_csv(source_folder/f"{arm}.csv.gz", dtype={"token":str}).set_index("token").sort_index()
        if hard:
            src = group_values(src, list(json.loads(MAPPING.read_text()).values()))
        log = src["log_name"] if "log_name" in src else src["log_id"]
        source = log.str.replace(r"_\d+_\d+$", "", regex=True)
        if merged is None:
            merged = pd.DataFrame({"recording":source})
        if not source.equals(merged.recording):
            raise ValueError(f"unmatched recordings for {name}/{arm}")
        arm_name = DISPLAY.get(arm, arm)
        merged[arm_name] = src.score
        reported = (receipt.get("arm_metrics") or receipt.get("cells") or receipt["official_by_arm"])[arm]["value"]
        assert abs(src.score.mean()*100 - reported) < 1e-8
    merged.to_csv(DEST/f"{name}.csv.gz", compression={"method":"gzip","mtime":0})

def hug(filename, runs):
    parts = []
    sources=json.loads((ROOT/"logs/hug/source-groups.json").read_bytes())["rows"]
    for run in runs:
        folder = ROOT/"logs/hug"/run
        if not (folder/"acceptance.json").is_file() or not (folder/"executed-motion-cases.jsonl").is_file():
            continue
        receipt = json.loads((folder/"acceptance.json").read_text())
        assert receipt["complete"]
        stats = {(e["case"]["scenario_id"],e["case"]["arm"]):e["score"]["hdscore"] for e in receipt["receipts"]}
        num=0
        for line in (folder/"executed-motion-cases.jsonl").read_text().splitlines():
            row=json.loads(line)
            case=row["case"]
            key=(case["scenario_id"],case["arm"])
            if key not in stats:continue
            paired={}
            for name in ("p95_abs_jerk_mps3","mean_speed_mps","route_complete","collision_free"):
                paired["comparison_full_"+name]=row["bb"][name]
                paired["prefix_"+name]=row["common_prefix"][name]
                paired["comparison_prefix_"+name]=row["bb_common_prefix"][name]
            parts.append({**case,"source_group":sources[case["reconstruction"]]["source_group"],**row["whole"],"hdscore":stats[key],**paired})
            num+=1
        assert num==len(stats),(num,len(stats),run)
    if not parts:
        return
    df=pd.DataFrame(parts).sort_values(["scenario_id","arm"])
    assert not df.duplicated(["scenario_id","arm"]).any()
    df.to_csv(DEST/filename, index=False, compression={"method":"gzip","mtime":0})

def main():
    DEST.mkdir(exist_ok=True)
    dirs = {f"qwen_navtest_v{v}": ROOT/f"results/projection/clock-v{v}-test" for v in (1,2)}
    dirs.update({f"recog_cached_navtest_v{v}": ROOT/f"results/public_recog/dlc-score-v{v}" for v in (1,2)})
    dirs["qwen_navhard_v2"]=ROOT/"results/projection/clock-v2-navhard"
    for key,folder in dirs.items():navsim(key,folder,"navhard" in key)
    navsim("qwen_tune_v2",ROOT/"results/yield-clock/yield-v2-tune",
           arms=("aa","bb","anchored","text_gate","all_cap"))
    for version in (1,2):
        raw = ROOT/f"results/public_recog/dlc-raw-score-v{version}"
        if (raw/"acceptance.json").is_file():
            pace=ROOT/f"results/public_recog/dlc-raw-native-pace-v{version}"
            extras={k:pace for k in ("aab","bba","ab","ba")} if (pace/"acceptance.json").is_file() else {}
            navsim(f"recog_camera_navtest_v{version}",raw,arms=(*ARMS,"low","rlsmooth","own_phase","own_unpaired","matched_phase","qwen_phase"),extra=extras)
    export_factors(DEST)
    hug("hugsim.csv.gz",("h81-a1","projection81-a1","clock81-a1","calibrated81-a1","pace81-a1"))
    hug("hugsim_confirmation.csv.gz",("confirm48-b1",))
    hug("hugsim_no_wall_limit.csv.gz",("uncapped16-a1","uncapped-ba16-a1","uncapped-bba16-a1"))
    hug("hugsim_native_repeat.csv.gz",("replay16-a1",))
    hug("hugsim_rankmatched_additions.csv.gz",("rankmatched-bb16-v1","rankmatched-bab16-v1"))
    checksums={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(DEST.glob("*.csv.gz"))}
    (DEST/"SHA256.json").write_text(json.dumps(checksums,indent=2))
if __name__=="__main__":main()
