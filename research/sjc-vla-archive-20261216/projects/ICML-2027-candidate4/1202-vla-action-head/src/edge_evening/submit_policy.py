from dispatch import submit,A,B
R="runtime/edge-evening/"
X="src/edge_evening/"
SOURCE=[X+t for t in ("menu.py","advantage.py","selection.py","deploy.py")]
SEL=X+"selection.py"
OFF=X+"official.py"
if __name__=="__main__":
    submit("menu-confirm-stats",A,0,8,25,-9,[R+"menu/confirm/"+p+"-verified.json" for p in ("v1","v2")]+[R+"frozen-policy.json"],SOURCE,[SEL,"confirm"])
    for split,node,protocols in (("TEST",A,("v1","v2")),("NAVHARD",B,("navhard",))):
        base=R+"official/"+split+"/";label=split.lower()
        submit(label+"-select",node,0,14,45,-15,[R+"menu/"+split+"/complete.json",R+"frozen-policy.json"],SOURCE,[SEL,"export","--split",split])
        for v in protocols:
            place=A if v in ("navhard","v1") else B
            submit("scored-"+label+"-"+v,place,0,36,165,-12,[base+"exports.json"],[OFF,"src/score_policies.py",*SOURCE],[OFF,"score",split,"--protocol",v])
        submit("paired-"+label,node,0,7,30,-13,[base+v+"-verified.json" for v in protocols],[OFF,*SOURCE],[OFF,"stats",split])
