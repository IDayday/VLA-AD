"""Resolve orientation disagreements using the independent local driving VLM."""
import argparse
import re

from prepare import WORK, digest, read, write


def orientation(text):
    value=text.strip().lower().rstrip(".")
    if value in ("front","rear"):
        return value
    if re.search(r"\b(?:not|no|unclear|unknown|cannot)\b",value):
        return "unclear"
    toward=bool(re.search(r"\b(?:facing|riding|moving) towards?\b|\b(?:headlights|front wheel) visible\b",value))
    away=bool(re.search(r"\b(?:facing|riding|moving) away\b|\b(?:taillights|rear wheel) visible\b",value))
    if toward==away:
        return "unclear"
    return "front" if toward else "rear"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("batch")
    batch=p.parse_args().batch
    root=WORK/batch
    audit=read(root/"audit.json")
    candidates=[r for r in audit["rows"] if r["category"] in ("R-2","C-7")
                and r["reasons"]==["feature_direction_conflict"]]
    entries={r["sample_id"]:r for r in read(root/"ready.json")["episodes"]}
    review=[]
    if candidates:
        import numpy as np
        from PIL import Image
        import torch
        from alpamayo2_super import helper, text_tasks
        from alpamayo2_super.config import Alpamayo2SuperConfig
        from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
        root_model="/mnt/LLM_weight/alpamayo2"
        config=Alpamayo2SuperConfig.from_pretrained(root_model,vlm_name_or_path=root_model,local_files_only=True)
        model,info=Alpamayo2Super.from_pretrained(root_model,config=config,dtype=torch.bfloat16,
            attn_implementation="sdpa",device_map={"":"cuda:0"},local_files_only=True,output_loading_info=True)
        assert not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
        model.eval()
        channels={"CAM_L0":0,"CAM_F0":1,"CAM_R0":2,"CAM_L2":3,"CAM_R2":5}
        for row in candidates:
            sid=row["sample_id"]
            camera=read(root/"pixels"/sid/"metrics.json")["cameras"][0]
            view=next(v["pose"] for v in entries[sid]["views"] if v["camera"]==camera)
            path=root/"pixels"/f"{sid}--{camera}"/"board.jpg"
            with Image.open(path) as im:
                frames=np.stack([np.asarray(im.crop((224*j,160,224*j+224,320))) for j in range(4)])
            data=dict(camera_indices=torch.tensor([channels[camera]]),
                      image_frames=torch.from_numpy(frames).permute(0,3,1,2)[None])
            prompt=("Does the cyclist face toward the camera, with face and front wheel visible, "
                    "or away, showing their back and rear wheel? Answer exactly front, rear, or unclear."
                    if row["category"]=="R-2" else
                    "Does the closest car show its grille and headlights or its trunk and taillights? "
                    "Answer exactly front, rear, or unclear.")
            inputs=text_tasks.prepare_vqa_inputs(data,model.config,model.tokenizer,prompt)
            tokens=helper.to_device(inputs["tokenized_data"],"cuda:0")
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                reply=model.vlm.generate(**tokens,max_new_tokens=10,do_sample=False,pad_token_id=model.tokenizer.eos_token_id)
            raw=model.tokenizer.decode(reply[0,tokens["input_ids"].shape[1]:],skip_special_tokens=True).strip()
            value=orientation(raw)
            review.append(dict(sample_id=sid,camera=camera,expected=view,raw=raw,answer=value,board_sha256=digest(path),
                               decision="RETAIN" if value==view and row["answers"][camera]["view"]==view else "CHECK"))
    write(root/"arbiter.json",dict(status="PASS",audit_sha256=digest(root/"audit.json"),rows=review))
    print("ORIENTATION_ARBITER",batch,len(review),sum(r["decision"]=="RETAIN" for r in review),flush=True)


if __name__=="__main__":
    main()

