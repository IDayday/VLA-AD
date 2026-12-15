"""Check both native campaign receipts before releasing anonymous direct-decision records."""
import sys
from study_common import TASK,digest,load,save

sys.path.insert(0,str(TASK/"reproduction"))
from paired_decisions import summarize


def main():
    manifest=TASK/"inputs/reactive-vla/locked.json"
    cases=load(manifest)["scenarios"]; root=TASK/"results/reactive-vla/locked"
    locked={}
    for i in range(2):
        rank=load(root/f"rank-{i}-of-2.json")
        if rank["status"]!="accepted" or rank["errors"] or rank["binding"]["manifest_sha256"]!=digest(manifest):
            raise ValueError("Native response execution or binding failed")
        if set(rank["expected"])!=set(rank["receipts"]) or set(locked)&set(rank["receipts"]):raise ValueError("Rank coverage mismatch")
        locked.update(rank["receipts"])
    if set(locked)!={r["token"] for r in cases} or len(locked)!=28:raise ValueError("Incomplete predeclared population")
    compact=[]
    for i,c in enumerate(cases):
        path=root/(c["token"]+".json")
        if digest(path)!=locked[c["token"]]:raise ValueError("Changed native source")
        row=load(path); grid=row["native_qualifications"]
        if row["native_prediction_sha256"]!=c["source_sha256"]:raise ValueError("Changed native Qwen input")
        worlds=row["worlds"]
        arms={}
        for f,x in row["decisions"].items():
            if not row["native_validation"][f]["exact_verified"]:raise ValueError("Unverified native guard")
            events=[]
            for e in x["records"]:
                source=e["source"]
                anchor=[int(e["guard_anchor_action"]),worlds.index(e["guard_anchor"])] if source=="certified" else None
                events.append([int(e["action"]),worlds.index(e["world"]),e["bit"],source,anchor])
            arms[f]=dict(winner=int(x["winner"]),native_calls=x["n_queries"],elapsed_s=x["wall_s"],events=events,
                         canonical_raw_slots=list(map(int,x["canonical_actions"])))
        compact.append(dict(recording=f"recording-{i+1:02d}",city=c["city"],winner=row["winner_raw_index"],arms=arms,
            progress_m=row["public_progress_m"],unique_controls=len(row["canonical_slots"]),stock_s=row["stock_elapsed_s"],
            stock_calls=row["stock_source_executions"],native_qualifications=[[g[a] for a in row["slot_to_canonical"]] for g in grid]))
    summary=summarize(compact)
    out=TASK/"reproduction/data/paired-reactive"
    save(out/"cases.json",compact)
    save(out/"manifest.json",dict(recordings=len(cases),sha256=digest(out/"cases.json"),one_means="qualified"))
    save(TASK/"results/reactive-vla/summary.json",summary)
    print(summary["recordings"],summary["paired"],flush=True)


if __name__=="__main__":main()
