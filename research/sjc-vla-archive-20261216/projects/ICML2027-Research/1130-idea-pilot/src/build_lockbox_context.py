#!/usr/bin/env python3
"""Incrementally extract locked NAVTEST pre-action context; no scoring inputs."""
import argparse, gzip, hashlib, json, math, os, pickle, time
from pathlib import Path
from build_scene_features import yaw

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'inputs/qwen-navtest-lockbox.json'
OLD=Path('/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/nav-inference/v1-test')
PRED=ROOT/'results/qwen-navtest-lockbox/predictions'
OUT=ROOT/'inputs/lockbox-context.json'
AUDIT=ROOT/'results/qwen-navtest-lockbox/context-audit.json'
BASE=ROOT/'results/qwen-navtest-lockbox/legacy-greedy-audit.json'

def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+'.partial')
    with tmp.open('w') as f: json.dump(x,f,ensure_ascii=False,sort_keys=True,separators=(',',':'))
    os.replace(tmp,p)

def legacy(cases):
    if BASE.exists(): return json.load(BASE.open())
    wanted={c['query']['token'] for c in cases}; found={}
    for path in sorted(OLD.glob('*/predictions.jsonl.gz')):
        with gzip.open(path,'rt') as f:
            for line in f:
                row=json.loads(line); token=row['token']
                if token in wanted and row['model']=='il' and row['seed']==20261122:
                    if token in found: raise ValueError('duplicate legacy token '+token)
                    found[token]={'reasoning':row['reasoning'],'generated_token_ids':row['generated_token_ids'],'processed_input_sha256':row['processed_input_sha256'],'source':str(path)}
    save(BASE,found); print('legacy',len(found),'of',len(wanted),flush=True)
    return found

def context(case,ob,turn):
    q=case['query']; idx=q['frame_index']; token=q['token']
    if ob['raw_path']!=q['raw_path'] or ob['current_frame_index']!=idx or ob['history_frame_tokens']!=case['history_frame_tokens'] or ob['published_timestamps_us']!=case['history_timestamps_us'] or ob['navigation_raw']!=case['navigation_raw']: raise ValueError('observation identity mismatch')
    with open(q['raw_path'],'rb') as f: frames=pickle.load(f)
    hs=frames[idx-3:idx+1]
    if idx<3 or len(hs)!=4 or [h['token'] for h in hs]!=ob['history_frame_tokens'] or hs[-1]['token']!=token: raise ValueError('history identity mismatch')
    ts=[int(h['timestamp']) for h in hs]
    if ts!=ob['published_timestamps_us'] or any(b<=a for a,b in zip(ts,ts[1:])) or any(t>ts[-1] for t in ob['camera_timestamps_us']): raise ValueError('time mismatch or future camera')
    command=[int(v) for v in hs[-1]['driving_command']]
    if command not in [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]] or command!=ob['navigation_raw']: raise ValueError('bad navigation')
    now=yaw(hs[-1]['ego2global_rotation']); cx=math.cos(now);sx=math.sin(now); origin=hs[-1]['ego2global_translation']; hist=[]
    for h,t in zip(hs,ts):
        dx=float(h['ego2global_translation'][0]-origin[0]);dy=float(h['ego2global_translation'][1]-origin[1]); y=yaw(h['ego2global_rotation']); dyn=[float(v) for v in h['ego_dynamic_state']]
        hist.append({'seconds_before':(ts[-1]-t)/1e6,'x_forward':cx*dx+sx*dy,'y_left':-sx*dx+cx*dy,'yaw_relative':math.atan2(math.sin(y-now),math.cos(y-now)),'velocity_x':dyn[0],'velocity_y':dyn[1],'acceleration_x':dyn[2],'acceleration_y':dyn[3]})
    if not all(math.isfinite(v) for h in hist for v in h.values()): raise ValueError('nonfinite history')
    return {'navigation_onehot':command,'reasoning':turn['reasoning'],'history_2hz':hist}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--follow',action='store_true');ap.add_argument('--interval',type=float,default=15);args=ap.parse_args()
    manifest_bytes=MANIFEST.read_bytes(); manifest=json.loads(manifest_bytes); sha=hashlib.sha256(manifest_bytes).hexdigest();cases=manifest['cases']
    if manifest['expected_cases']!=128 or len(cases)!=128 or len({c['query']['token'] for c in cases})!=128: raise ValueError('expected 128 unique lockbox cases')
    old=legacy(cases)
    out={}; audit={}
    if OUT.exists() and AUDIT.exists():
        previous=json.load(AUDIT.open())
        if previous.get('manifest_sha256')!=sha: raise ValueError('existing context from different manifest')
        out=json.load(OUT.open()); audit=previous.get('comparisons',{})
    while True:
        missing=[]
        for case in cases:
            i=case['index']; token=case['query']['token'];path=PRED/f'{i//16:02d}'/f'{i:03d}-{token}.json'
            if token in out: continue
            if not path.is_file(): missing.append(token);continue
            try:
                row=json.load(path.open()); b=row['branches']; turn=b[0]['turn']
                if row['manifest_sha256']!=sha or row['case']['query']['token']!=token or row['case']['index']!=i: raise ValueError('manifest or identity mismatch')
                if b[0]['name']!='il_greedy' or b[1]['name']!='rl_greedy' or turn['decode']['mode']!='greedy': raise ValueError('unexpected greedy branch')
                if turn['reasoning']!=b[1]['turn']['reasoning'] or turn['generated_token_ids']!=b[1]['turn']['generated_token_ids']: raise ValueError('IL/RL greedy mismatch')
                out[token]=context(case,row['observation'],turn)
                prev=old.get(token)
                audit[token]={'index':i,'prediction':str(path),'legacy_present':prev is not None,'legacy_source':prev['source'] if prev else None,'reasoning_match':turn['reasoning']==prev['reasoning'] if prev else None,'generated_token_ids_match':turn['generated_token_ids']==prev['generated_token_ids'] if prev else None,'processed_input_sha256_match':turn['processed_input_sha256']==prev['processed_input_sha256'] if prev else None}
            except Exception as e: audit[token]={'index':i,'prediction':str(path),'error':repr(e)}
        result={'expected':128,'contexts':len(out),'missing':missing,'errors':{k:v['error'] for k,v in audit.items() if 'error' in v},'comparisons':audit,'manifest_sha256':sha}
        save(OUT,out);save(AUDIT,result)
        print('contexts',len(out),'/128 missing',len(missing),'errors',len(result['errors']),flush=True)
        if not args.follow or len(out)==128: break
        time.sleep(args.interval)
if __name__=='__main__':main()
