from dispatch import submit,A,B
from transfer_new import FAMILIES

if __name__=="__main__":
    main="src/edge_evening/transfer_new.py";h="src/edge_evening/hug.py"
    for i,(name,(family,_)) in enumerate(FAMILIES.items()):
        freeze="runtime/edge-"+family+"/frozen-policy.json"
        tag="runtime/edge-evening/policies/"+name+"/"
        submit("transfer-bind-"+name,B if i%2 else A,0,2,9,-35,[freeze],[main],[main,"bind",name])
        submit("wod-"+name,A if i%2 else B,0,4,20,-25,[tag+"source-nomination.json","runtime/edge-waymo/extensions/dlc/independent-parity.json"],
               [main,"src/edge_waymo/run_extension.sh","src/edge_waymo/extension_heads.py","src/edge_waymo/score_validation.py"],[main,"waymo",name])
    for i,name in enumerate(("compact-behavior","compact-continuation","kinematic-forward","kinematic-signed","kinematic-source-target","kinematic-old-target")):
        for j,controller in enumerate(("corrected_heading_v1","strict_upstream")):
            submit("hug-"+name+"-"+controller,(A,B)[(i+j)%2],16,80,350,-11 if j==0 else -6,
                   ["runtime/edge-evening/policies/"+name+"/source-nomination.json","runtime/edge-evening/hugsim/corrected_heading_v1/native-soft-mix/gate/complete.json"],
                   [main,h,"src/edge_hugsim/run.py","src/edge_hugsim/actor.py","src/edge_hugsim/proposal_followup.py"],[h,"launch",controller,name,"full"])
