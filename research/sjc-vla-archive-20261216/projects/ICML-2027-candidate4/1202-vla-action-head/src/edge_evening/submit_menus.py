"""Declare the shared source, design, confirmation and held-out experiments."""
from dispatch import A,B,submit

ROOT="runtime/edge-evening/"
CAPTURE="src/edge_evening/capture.py"
NATIVE="src/edge_evening/score_menu.py"
MODEL="src/edge_evening/menu.py"
CODE=[MODEL,CAPTURE,"src/edge_full_controls/features.py","src/edge_proposals/model.py","src/edge_proposals/full_eval.py"]

def initial():
    checked=ROOT+"smoke-menu/fit/complete.json"
    for i,(split,node) in enumerate((("fit",B),("design",A),("confirm",B),("TEST",A),("NAVHARD",B))):
        roots=[checked] if split in ("fit","design") else [checked,ROOT+"frozen-policy.json"]
        submit("menu-"+split.lower(),node,16,42,140,-16 if i<2 else -9,roots,CODE,[CAPTURE,"grid",split])
        if split in ("TEST","NAVHARD"):continue
        for j,v in enumerate(("v1","v2")):
            where=(A,B)[(i+j)%2]
            submit("labels-"+split+"-"+v,where,0,36,115,-12 if i<2 else -8,[ROOT+"menu/"+split+"/complete.json",ROOT+"smoke-menu/fit/"+v+"-verified.json"],
                   [MODEL,NATIVE,"src/score_candidates.py"],[NATIVE,split,v,"--workers","32"])
if __name__=="__main__":initial()
