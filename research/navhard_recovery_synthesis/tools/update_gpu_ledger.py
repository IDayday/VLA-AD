"""Charge completed stable-launcher GPU commands by external elapsed timestamps."""
import argparse
import datetime
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('run_roots',nargs='+',type=Path);args=p.parse_args()
 path=ROOT/'operations/GPU_LEDGER.json';ledger=json.loads(path.read_text())
 known={r['run'] for r in ledger['runs']}
 for run in args.run_roots:
  if run.name in known:continue
  receipt=json.loads((run/'launch_receipt.json').read_text());starts={};ends={}
  for line in (run/'commands.log').read_text().splitlines():
   m=re.match(r'\[(.*?)\] name=(\S+) (gpu|exit)=(\S+)',line)
   if m:
    stamp,name,kind,value=m.groups()
    (starts if kind=='gpu' else ends)[name]=(stamp,value)
  for name,(start,gpu) in starts.items():
   key=run.name+'/'+name
   if key in known or name not in ends or gpu=='-':continue
   end,code=ends[name];seconds=(datetime.datetime.fromisoformat(end)-datetime.datetime.fromisoformat(start)).total_seconds()
   assert seconds>=0
   ledger['runs'].append({'run':key,'host':receipt['hostname'],'gpu':int(gpu),'gpu_count':1,
                         'started':start,'ended':end,'charged_gpu_seconds':seconds,'returncode':int(code),
                         'summary':receipt.get('spec',{}).get('summary_paths',{}).get(name,str((run/name/'summary.json').resolve()))})
   known.add(key)
 ledger['charged_gpu_hours']=sum(r['charged_gpu_seconds'] for r in ledger['runs'])/3600
 ledger['remaining_pilot_gpu_hours']=ledger['pilot_limit_gpu_hours']-ledger['charged_gpu_hours']
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(ledger,indent=2));temp.rename(path)
 print(json.dumps({k:v for k,v in ledger.items() if k!='runs'}))

if __name__=='__main__':main()
