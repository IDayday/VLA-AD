from dispatch import submit,A,B
R="runtime/edge-feasible-imitation/"
E="src/edge_evening/"
DATA=[E+t for t in ("menu.py","compact_eval.py","compact_deploy.py","capture.py","feasible.py")]
EV=E+"compact_eval.py"
N=E+"compact_official.py"
if __name__=="__main__":
    for split,node in (("design",B),("confirm",A),("TEST",A),("NAVHARD",B)):
        s=split.lower();source=R+("evaluations" if split in ("design","confirm") else "official")+"/"+split+"/"
        deps=[R+"trained/complete.json"] if split=="design" else [R+"frozen-policy.json",R+"trained/complete.json"]
        submit("compact-"+s+"-predict",node,0,14,64,-13,deps,DATA,[EV,"predict",split])
        for j,v in enumerate(("v1","v2") if split!="NAVHARD" else ("navhard",)):
            endpoint=(A,B)[j] if split!="NAVHARD" else B
            internal=split in ("design","confirm")
            job=[EV,"panel",split,"--protocol",v,"--workers","30"] if internal else [N,"score",split,"--protocol",v]
            submit("compact-"+s+"-"+v,endpoint,0,36,150,-9,[source+"exports.json"],[N,E+"official.py",*DATA],job)
        if split=="design":
            submit("compact-freeze",B,0,3,12,-14,[source+"v1-verified.json",source+"v2-verified.json"],DATA,[EV,"choose","design"])
        if split in ("TEST","NAVHARD"):
            submit("compact-finish-"+s,node,0,7,27,-7,[source+v+"-verified.json" for v in (("v1","v2") if split=="TEST" else ("navhard",))],[N,E+"official.py",*DATA],[N,"stats",split])
