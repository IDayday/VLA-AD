"""Exercise certificate, ambiguity witness and reset at the actual request entry point."""
import sys
import torch
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from credit_inertia_agentinput_export import requests
from streaming_agent_eval import load_current

DIR=ROOT/"evidence/resume-1204/request-certificate"


def main():
    sys.path.insert(0,str(ROOT/"cache/vlm-deps"))
    from streaming_driving_agent import StreamingDrivingAgent
    from request_certificate_api import certify_request
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sample=read(DIR/"dev64.json")["records"]
    def pick(predicate):
        return next(r["token"] for r in sample if predicate(r["results"]["0.005"]))
    checks=[pick(lambda s:s["certified"] and not s["margin"]),
            pick(lambda s:s["margin"]),pick(lambda s:s["witness"] is not None)]
    rows={r["token"]:r for r in requests("TUNE-dev")}
    model=StreamingDrivingAgent(beta=.01,runtime=DIR/"raw-fixture-runtime")
    model.initialize()
    docs=[]
    for token in checks:
        data=load_current(rows[token],model.get_sensor_config())
        base,answers=certify_request(model,data,(.005,.01))
        model.reset()
        if model.command(data)!=base:raise ValueError("Unreported reset changes the base identity")
        b=answers["0.01"];indices=[0,1771,8191] if b["certified"] else [b["witness"]["previous_id"]]
        expected=base if b["certified"] else b["witness"]["action"]
        for old in indices:
            model.previous_action=old
            if model.command(data)!=expected:raise ValueError("Certificate and actual online interface disagree")
        docs.append({"token":token,"results":answers,"injected_prior_ids":indices,"base":base,"actual_command":expected})
    if not any(d["results"]["0.005"]["certified"] and not d["results"]["0.005"]["margin"] for d in docs):
        raise ValueError("The real-request fixture did not exercise a whole-dictionary affirmative")
    atomic_json(DIR/"official-input-fixture.json",{"status":"PASS","actual_requests":3,
                "source":sha(ROOT/"src/request_certificate_api.py"),"certificates":docs})
    print("Three decoded requests passed the certificate and live-policy intervention checks",flush=True)


if __name__=="__main__":
    main()
