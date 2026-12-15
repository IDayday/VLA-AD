from dispatch import submit,A,B
E="src/edge_evening/";R="runtime/edge-dense-opportunity/"
ev=E+"dense_eval.py";formal=E+"dense_official.py"
code=[E+s for s in ("dense_eval.py","dense.py","dense_deploy.py","capture.py","selection.py","menu.py","advantage.py","compact_eval.py")]
if __name__=="__main__":
    for split,node in (("design",A),("confirm",B),("TEST",A),("NAVHARD",B)):
        tag=split.lower();where=R+"cohorts/"+split+"/"
        gates=[R+"engineering/fit/complete.json"] if split=="design" else [R+"frozen-policy.json"]
        submit("dense-observations-"+tag,node,0,12,48,-32,gates,code,[ev,"capture",split])
        if split in ("design","confirm"):
            for v,endpoint in (("v1",A),("v2",B)):
                submit("dense-values-"+tag+"-"+v,endpoint,0,34,125,-30,[where+"complete.json",R+"engineering/fit/"+v+"-verified.json"],code,[ev,"panel",split,"--protocol",v])
            submit("dense-"+tag+"-decision",node,0,10,36,-32,[R+"trained/complete.json",where+"v1-verified.json",where+"v2-verified.json"],code,[ev,"summarize",split])
        else:
            base=R+"official/"+split+"/"
            submit("dense-decisions-"+tag,node,0,10,38,-31,[where+"complete.json",R+"frozen-policy.json"],code,[ev,"export",split])
            versions=("v1","v2") if split=="TEST" else ("navhard",)
            for v in versions:
                target=A if v in ("v1","navhard") else B
                submit("dense-"+tag+"-"+v,target,0,36,148,-29,[base+"exports.json"],[formal,E+"official.py",*code],[formal,"score",split,"--protocol",v])
            submit("dense-"+tag+"-summary",node,0,8,30,-30,[base+v+"-verified.json" for v in versions],[formal,E+"official.py",*code],[formal,"stats",split])
