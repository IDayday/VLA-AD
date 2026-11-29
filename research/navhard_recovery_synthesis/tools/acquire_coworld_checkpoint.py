"""Acquire the official CoWorld checkpoint into the task-private directory."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

root=Path(__file__).resolve().parents[1]
out=root/'checkpoints/coworld'
out.mkdir(parents=True,exist_ok=True)
repo='hmq1211/CoWorld-VLA'
revision='dabda243787ee46e7f0089033cb8590c48ae5163'
name='checkpoints/model_state_dict.pt'
expected='12d08a5e54b1e750a08dc370323968f462587b18d691b2a900660f98a1a2704f'
path=Path(hf_hub_download(repo_id=repo,filename=name,revision=revision,local_dir=str(out)))
sha=hashlib.sha256()
with path.open('rb') as f:
    while True:
        chunk=f.read(8*1024*1024)
        if not chunk:break
        sha.update(chunk)
assert path.stat().st_size==11369227157 and sha.hexdigest()==expected
receipt={'status':'passed','repo':repo,'revision':revision,'file':name,'path':str(path),
         'bytes':path.stat().st_size,'sha256':sha.hexdigest(),'training_or_inference':False}
(out/'ASSET_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
