"""Verify the public node's real devices and the immutable task inputs."""
import json,os,socket,subprocess,sys,time
from pathlib import Path

TASK=Path(__file__).resolve().parents[2]
def main():
    import torch
    torch.set_num_threads(1)
    root=TASK/'work/phase3/conditioned'
    manifest=root/'smoke/node-000.jsonl'
    episodes=[json.loads(line) for line in manifest.open()]
    if torch.cuda.device_count()!=16:raise ValueError('Expected sixteen real devices')
    checked=[]
    for i in range(16):
        with torch.cuda.device(i):
            v=torch.arange(16,device=f'cuda:{i}',dtype=torch.float32).sum().item()
            if v!=120.:raise ValueError(f'Device {i} tensor check')
            checked.append(dict(device=i,name=torch.cuda.get_device_name(i),total_bytes=torch.cuda.get_device_properties(i).total_memory))
    references=set();sources=set()
    for e in episodes:
        for cam in e['cameras']:
            record=json.loads(Path(cam['source_frames']).read_text()) if 'source_frames' in cam else None
            if record:sources.update([record['files'][0],record['files'][-1]])
            else:sources.add(cam['video'])
            references.update(p for o in cam['objects'] for p in [o['reference_path'],o['mask']['path']])
    for p in sources|references:
        if not Path(p).is_file():raise FileNotFoundError(p)
    receipt=dict(host=socket.gethostname(),time=time.time(),torch=torch.__version__,python=sys.executable,devices=checked,
        shared_root=str(TASK),sources=len(sources),references=len(references),status='PASS')
    out=TASK/'records/phase3/dlc'/(receipt['host']+'-probe.json')
    out.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))
if __name__=='__main__':main()
