from dispatch import submit,A,B
E="src/edge_evening/";R="runtime/edge-credible-ties/";sc=E+"credible_native.py";ft=E+"credible_ties.py"
code=[E+x for x in ("credible_native.py","credible_ties.py","credible_deploy.py","dense_eval.py","dense.py","menu.py","selection.py","advantage.py","official.py")]
if __name__=="__main__":
    for split,node in (("confirm",B),("TEST",A),("NAVHARD",B)):
        tag=split.lower();base=R+"cohorts/"+split+"/";out=R+"official/"+split+"/"
        submit("credible-"+tag+"-obs",node,0,12,60,-32,[R+"frozen-policy.json"],code,[sc,"capture",split])
        if split=="confirm":
            for v,target in (("v1",A),("v2",B)):
                submit("credible-confirm-"+v,target,0,34,115,-28,[base+"complete.json"],code,[sc,"panel",split,"--protocol",v])
            submit("credible-confirm-stats",B,0,8,25,-30,[base+v+"-verified.json" for v in ("v1","v2")],code,[ft,"measure",split])
        else:
            submit("credible-"+tag+"-export",node,0,8,44,-32,[base+"complete.json"],code,[ft,"export",split])
            versions=("v1","v2") if split=="TEST" else ("navhard",)
            for v in versions:
                target=A if v=="v1" or v=="navhard" else B
                submit("credible-"+tag+"-"+v,target,0,36,160,-27,[out+"exports.json"],code,[sc,"score",split,"--protocol",v])
            submit("credible-"+tag+"-sum",node,0,7,25,-30,[out+v+"-verified.json" for v in versions],code,[sc,"stats",split])
