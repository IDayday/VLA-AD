from dispatch import submit, A, B
E="src/edge_evening/"
R="runtime/edge-physical-rescore/"
G="runtime/edge-physical-proposals/"
stage=E+"physical_rescore.py"
evaluation=E+"physical_rescore_eval.py"
code=[E+x for x in ("physical_rescore.py","physical_rescore_eval.py","physical_rescore_deploy.py","physical.py","physical_eval.py","dense_eval.py","credible_ties.py","official.py","menu.py","dense.py","advantage.py")]

if __name__=="__main__":
    for split,node in (("fit",A),("design",B),("confirm",A),("TEST",B),("NAVHARD",A)):
        tag=split.lower()
        home=R+"cohorts/"+split+"/"
        deps=[G+"frozen-policy.json"]
        if split not in ("fit","design"):deps.append(R+"frozen-policy.json")
        submit("rescore-"+tag+"-capture",node,0,12,70,-30,deps,code,[stage,"capture","--split",split])
        if split in ("fit","design","confirm"):
            for v,dest in (("v1",A),("v2",B)):
                submit("rescore-"+tag+"-"+v,dest,0,34,138,-29,[home+"complete.json"],code,[stage,"native","--split",split,"--protocol",v])
            native=[home+v+"-verified.json" for v in ("v1","v2")]
            if split=="fit":
                submit("rescore-16-training",B,16,70,240,-16,[*native,R+"smoke-trained/new-native-mix-271151.json"],code,[stage,"grid"])
            else:
                submit("rescore-"+tag+"-measure",node,0,9,40,-30,[*native,R+"trained/complete.json"],code,[evaluation,"internal",split])
        else:
            results=R+"official/"+split+"/"
            submit("rescore-"+tag+"-export",node,0,9,65,-30,[home+"complete.json"],code,[evaluation,"export",split])
            versions=("v1","v2") if split=="TEST" else ("navhard",)
            for v in versions:
                submit("rescore-"+tag+"-"+v,A if v in ("v1","navhard") else B,0,36,160,-25,[results+"exports.json"],code,[evaluation,"score",split,"--protocol",v])
            submit("rescore-"+tag+"-accept",node,0,7,28,-30,[results+v+"-verified.json" for v in versions],code,[evaluation,"stats",split])
