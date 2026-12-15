"""Accept a saved training checkpoint only once metadata, weights, optimizer and RNG files exist."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import struct
import time
from status import read,status

task=Path(__file__).resolve().parents[1]
def complete(directory):
    if not directory.is_dir(): return
    state=read(directory/'trainer_state.json')
    if state.get('global_step')!=50: return
    weights=sorted(directory.glob('*.safetensors'))
    if not weights: return
    names={}
    for f in weights:
        with f.open('rb') as stream:
            length=struct.unpack('<Q',stream.read(8))[0]
            header=json.loads(stream.read(length))
            final=max(v['data_offsets'][1] for k,v in header.items() if k!='__metadata__')
            if f.stat().st_size!=8+length+final: return
            names.update({k:f.name for k in header if k!='__metadata__'})
    shard_index=read(directory/'model.safetensors.index.json')
    if shard_index and shard_index.get('weight_map')!=names: return
    import zipfile
    for f in ('optimizer.pt','scheduler.pt',*(f'rng_state_{i}.pth' for i in range(16))):
        p=directory/f
        if not p.is_file() or not zipfile.is_zipfile(p): return
    if not (directory/'config.json').exists() or not (directory/'tokenizer.json').exists(): return
    return dict(directory=str(directory.relative_to(task)),step=50,world_size=16,model_tensors=len(names),weight_bytes=sum(f.stat().st_size for f in weights),optimizer_bytes=(directory/'optimizer.pt').stat().st_size,rng_files=16)

if __name__=='__main__':
    seen={};previous=None
    while len(seen)<4:
        snap=status()
        for g in snap['groups']:
            if g['pool_result'] in ('FAILED','INVALID'): raise SystemExit(f"{g['task']} failed")
            key=g['group']
            if key not in seen:
                attempt=g['task'].rsplit('-',1)[-1]
                saved=complete(task/'runs'/f'{key}-{attempt}'/'checkpoint-50')
                if saved: seen[key]=saved
        view={g['group']:g.get('last_training_log',{}).get('step') for g in snap['groups']}
        if view!=previous:
            print(snap['time_utc'],view,'saved',list(seen),flush=True)
            previous=view
        if len(seen)<4: time.sleep(20)
    (task/'records/checkpoint-50.json').write_text(json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(),groups=seen),indent=2)+'\n')
