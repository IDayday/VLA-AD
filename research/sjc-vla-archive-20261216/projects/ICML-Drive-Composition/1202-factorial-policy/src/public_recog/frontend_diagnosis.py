"""Locate raw-versus-cache feature mismatch in padding, image, and text token groups."""
import json
import os
import sys
from pathlib import Path
import numpy as np

from frontend import DATA,OUT,VLM,features,load_builder
import infer

def main():
    infer.setup()
    sys.path.insert(0,str(infer.RUNTIME/"vlm-deps"))
    os.environ["_CHECK_PEFT"]="0"
    import torch
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    builder=load_builder()
    config=json.loads(infer.CONFIG.read_bytes())
    all_cases=json.loads(DATA.read_bytes())
    known={all_cases["rows"][i]["token"]:all_cases["rows"][i] for i in all_cases["indices"]["TEST"]}
    rows=infer.manifest("TEST")
    cached={r["token"]:r for r in rows}
    captures={}
    def save_inputs(mod,args,kwargs):
        captures["mask"]=kwargs["attention_mask"][0].bool().cpu().numpy()
        captures["ids"]=kwargs["input_ids"][0].cpu().numpy()
    handle=builder.backbone.model.register_forward_pre_hook(save_inputs,with_kwargs=True)
    panel=[r["token"] for r in infer.manifest("TEST",2)]+[rows[0]["token"],rows[1]["token"]]
    report=[]
    for token in panel:
        f,identity=features(builder,known[token])
        z=f["last_hidden_state"].numpy()
        anchor=infer.read_features(cached[token],config["vlm_sha256"])["last_hidden_state"].numpy()
        mask=captures["mask"]
        ids=captures["ids"]
        img=(ids==builder.backbone.img_context_token_id)
        group={}
        for name,select in (("padding",~mask),("text",mask&~img),("image",mask&img)):
            a=anchor[select]; b=z[select]
            group[name]=dict(n=len(a),relative_rms=float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                cosine=float(np.sum(a*b,dtype=np.float64)/np.sqrt(np.sum(a*a,dtype=np.float64)*np.sum(b*b,dtype=np.float64))),
                fraction_exact=float((a==b).mean()))
        repeated,_=features(builder,known[token])
        repeat=float(np.max(np.abs(repeated["last_hidden_state"].numpy()-z)))
        report.append(dict(token=token,groups=group,repeated_max_difference=repeat,input=identity))
    handle.remove()
    infer.write(OUT/"frontend-discrepancy.json",report)
    print(json.dumps(report),flush=True)

if __name__=="__main__":
    main()
