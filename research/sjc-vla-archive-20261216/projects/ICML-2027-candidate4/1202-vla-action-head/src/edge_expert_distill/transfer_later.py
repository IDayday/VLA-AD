"""Use the same external interfaces for the source expert and perturbed-state factorials."""
import argparse
from pathlib import Path
import sys
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T/"src/edge_evening"))
import transfer_new
from dispatch import submit,A,B
EXTRA={"expert-projected":("expert-distill","transfer_nomination"),"expert-original":("expert-distill","nominees.absolute"),
       "drivor-projected":("expert-distill","nominees.other-projected"),"recovery-own-expert":("source-recovery","transfer_nomination"),
       "recovery-held-target":("source-recovery","nominees.absolute"),"recovery-demonstration":("source-recovery","nominees.demonstration")}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("submit","bind","waymo"));p.add_argument("arm",nargs="?",choices=EXTRA)
    a=p.parse_args();transfer_new.FAMILIES.update(EXTRA)
    if a.action!="submit":
        (transfer_new.bind if a.action=="bind" else transfer_new.waymo)(a.arm)
        return
    self="src/edge_expert_distill/transfer_later.py";old="src/edge_evening/transfer_new.py";h="src/edge_evening/hug.py"
    for i,(k,(family,_)) in enumerate(EXTRA.items()):
        freeze="runtime/edge-"+family+"/frozen-policy.json";target="runtime/edge-evening/policies/"+k+"/source-nomination.json"
        submit("later-bind-"+k,A if i%2 else B,0,2,9,-34,[freeze],[self,old],[self,"bind",k])
        submit("later-waymo-"+k,B if i%2 else A,0,4,20,-25,[target,"runtime/edge-waymo/extensions/dlc/independent-parity.json"],
               [self,old,"src/edge_waymo/run_extension.sh","src/edge_waymo/extension_heads.py","src/edge_waymo/score_validation.py"],[self,"waymo",k])
        if k in ("drivor-projected","recovery-demonstration"):continue
        for j,v in enumerate(("corrected_heading_v1","strict_upstream")):
            submit("later-hug-"+k+"-"+v,(A,B)[(i+j)%2],16,80,350,-11 if not j else -6,
                   [target,"runtime/edge-evening/hugsim/corrected_heading_v1/native-soft-mix/gate/complete.json"],[h,self,old,"src/edge_hugsim/run.py","src/edge_hugsim/actor.py"],[h,"launch",v,k,"full"])
if __name__=="__main__":main()
