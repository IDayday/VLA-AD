"""Run the preselected attainable-history witnesses through the deployed streaming agent."""
import numpy as np
import torch

from dec04_reachable_starts import DEST, OUT, REG
from pack_labels import atomic_json
from residual_panel import read, sha


def main():
    from streaming_driving_agent import StreamingDrivingAgent
    from credit_inertia_agentinput_export import requests,load_request

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    directory=OUT/"real-requests";directory.mkdir(exist_ok=True)
    report=read(OUT/"results.json")["groups"]
    agent=StreamingDrivingAgent(beta=.01,runtime=directory/"runtime");agent.initialize()
    details=[]
    for panel in ("TUNE-dev","TUNE-confirmation","TEST"):
        source={r["token"]:r for r in requests(panel)}
        with np.load(DEST/panel/"support.npz") as s:menus=dict(zip(s["token"],s["ids"],strict=True))
        for beta in ("01","04"):
            witness=report["VLA-"+panel+"-"+beta]["median_witness"]
            if not witness:continue
            agent.beta=int(beta)/100
            # Decode each shared request once. Both runs receive the same input object.
            needed=set(t for h in witness["histories"] for t in h["request_path"])
            inputs={t:load_request(source[t])[0] for t in sorted(needed)}
            traces=[];ends=[]
            for h in witness["histories"]:
                agent.reset();actual=[];expected=[];returned=None
                for token,slot in zip(h["request_path"],h["issued_slots"],strict=True):
                    returned=agent.compute_trajectory(inputs[token])
                    actual.append(int(agent.previous_action));expected.append(int(menus[token][slot]))
                    np.testing.assert_array_equal(returned.poses,agent.tracker.vocabulary[actual[-1]].astype(np.float32))
                traces.append({"tokens":h["request_path"],"actual_issued_ids":actual,"frozen_batch_ids":expected,
                               "same_ids":sum(a==b for a,b in zip(actual,expected,strict=True))})
                if traces[-1]["tokens"][-4:]!=witness["four_identical_request_tokens"]:
                    raise ValueError("Witnesses do not share the full required observation suffix")
                ends.append(returned.poses.copy())
            gap=float(np.linalg.norm(ends[0][:,:2].astype(float)-ends[1][:,:2],axis=1).max())
            details.append({"panel":panel,"strength":agent.beta,"target":witness["target"],"histories":traces,
                            "common_four_requests":witness["four_identical_request_tokens"],
                            "raw_actions_differ":bool(np.any(ends[0]!=ends[1])),
                            "all_calls_match_original_export":all(v["same_ids"]==len(v["tokens"]) for v in traces),
                            "raw_max_distance_m":gap,"original_max_distance_m":witness["four_second_max_xy_m"]})
    if len(details)!=6:raise ValueError("Expected a real witness for both strengths on every population")
    atomic_json(directory/"PASS.json",{"status":"PASS","registration":sha(REG),"selected_from":sha(OUT/"results.json"),
               "actual_paths":2*len(details),"requests":sum(len(v["tokens"]) for d in details for v in d["histories"]),
               "different_final_trajectories":sum(d["raw_actions_differ"] for d in details),"examples":details})
    print([(d["panel"],d["strength"],d["raw_actions_differ"],d["all_calls_match_original_export"]) for d in details],flush=True)


if __name__=="__main__":main()
