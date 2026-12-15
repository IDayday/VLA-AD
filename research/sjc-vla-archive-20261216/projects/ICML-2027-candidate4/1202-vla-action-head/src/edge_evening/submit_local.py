from dispatch import A,B,submit
E="src/edge_evening/";R="runtime/edge-local-consensus/";runner=E+"local_native.py";code=[E+x for x in ("local_consensus.py","local_native.py","local_deploy.py","source_sequence_score.py","dense_eval.py","credible_ties.py","physical_eval.py","menu.py","official.py")]
if __name__=="__main__":
    for split,node in (("design",B),("confirm",A),("TEST",B),("NAVHARD",A)):
        internal=split in ("design","confirm");h=R+("evaluations" if internal else "official")+"/"+split+"/";tag=split.lower()
        req=[R+"engineering/design/v2-verified.json",R+"engineering/design/v1-verified.json"]
        if split!="design":req.append(R+"frozen-policy.json")
        submit("local-"+tag+"-export",node,0,12,60,-36,req,code,[runner,"export",split])
        vs=("navhard",) if split=="NAVHARD" else ("v1","v2")
        for v in vs:
            submit("local-"+tag+"-"+v,A if v in ("v1","navhard") else B,0,36,200,-34 if internal else -29,[h+"exports.json"],code,[runner,"panel" if internal else "score",split,"--protocol",v])
        if split=="design" or not internal:submit("local-"+tag+"-accept",node,0,6,25,-33,[h+v+"-verified.json" for v in vs],code,[runner,"choose" if internal else "stats",split])
    h=E+"hug.py";c="corrected_heading_v1"
    submit("hug-source-b-compact-nominee",A,16,80,345,-14,["runtime/edge-evening/policies/compact-nominee/source-nomination.json","runtime/edge-evening/hugsim/corrected_heading_v1/native-soft-mix/gate/complete.json"],
           [h,"src/edge_hugsim/run.py","src/edge_hugsim/actor.py","src/edge_hugsim/proposal_followup.py"],[h,"launch",c,"compact-nominee","full"])
