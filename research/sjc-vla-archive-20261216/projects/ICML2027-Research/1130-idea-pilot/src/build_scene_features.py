#!/usr/bin/env python3
"""CPU-only, resumable extraction of pre-action Qwen NAVSIM features."""
import argparse, collections, gzip, hashlib, json, math, os, pickle, sqlite3, time
from pathlib import Path

ROOT=Path('/mnt/workspace/ICML2027-Research/1130-idea-pilot')
PRED=Path('/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/nav-inference/v1-train')
DATA=Path('/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json')
DB=ROOT/'results/features/scene_features.sqlite3'
def j(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def digest(x): return hashlib.sha256(j(x).encode()).hexdigest()
def split_index():
    d=json.load(DATA.open()); out={}; sessions={}
    for split in ('TRAIN','TUNE'):
        for i in d['indices'][split]:
            row=d['rows'][i]; tok=row['token']; session=row['session']
            if tok in out: raise ValueError('duplicate token')
            if session in sessions and sessions[session]!=split: raise ValueError('session crosses split')
            sessions[session]=split;out[tok]=(split,session,row['log_name'],row['frame_index'])
    return out

def setup():
    DB.parent.mkdir(parents=True,exist_ok=True); c=sqlite3.connect(DB)
    c.executescript('''PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS shards (name TEXT PRIMARY KEY, rows INTEGER, scenes INTEGER, seconds REAL); CREATE TABLE IF NOT EXISTS staged (token TEXT PRIMARY KEY, split TEXT, session TEXT, log_name TEXT, frame_index INTEGER, raw_path TEXT, inp TEXT, reasoning TEXT, input_hash TEXT, seen TEXT, consistency TEXT); CREATE TABLE IF NOT EXISTS features (token TEXT PRIMARY KEY, split TEXT, session TEXT, log_name TEXT, frame_index INTEGER, feature_json TEXT, audit_json TEXT); CREATE TABLE IF NOT EXISTS failures (token TEXT PRIMARY KEY, error TEXT); CREATE INDEX IF NOT EXISTS staged_log ON staged(raw_path);''')
    return c

def ingest(c,path,index):
    rows=0; scenes={}; start=time.time()
    with gzip.open(path,'rt') as f:
        for line in f:
            x=json.loads(line); token=x['token']
            if token not in index: raise ValueError('token outside TRAIN/TUNE '+token)
            split,session,log,idx=index[token]; inp=x['input']
            if split not in x['splits'] or log!=x['log_name'] or idx!=inp['current_frame_index']: raise ValueError('split/log/frame mismatch '+token)
            ident=(x['model'],x['seed']); safe={k:inp[k] for k in ('camera_paths','camera_timestamps_us','published_timestamps_us','history_frame_tokens','raw_path','current_frame_index','history_offsets_us','navigation_raw','navigation','nav_command','driving_command','history_recipe','dropped_camera_slot')}
            signature={'reasoning':x['reasoning'],'processed_input_sha256':x['processed_input_sha256'],'input':safe}
            if token not in scenes: scenes[token]={'signature':signature,'seen':[],'mismatch':[]}
            s=scenes[token]; s['seen'].append(ident)
            for k in signature:
                if signature[k]!=s['signature'][k] and k not in s['mismatch']: s['mismatch'].append(k)
            rows+=1
    with c:
        for token,s in scenes.items():
            split,session,log,idx=index[token]; sig=s['signature']; inp=sig['input']; seen=s['seen']
            if len(seen)!=len(set(tuple(z) for z in seen)): raise ValueError('duplicate model/seed '+token)
            c.execute('INSERT INTO staged VALUES(?,?,?,?,?,?,?,?,?,?,?)',(token,split,session,log,idx,inp['raw_path'],j(inp),sig['reasoning'],sig['processed_input_sha256'],j(seen),j(s['mismatch'])))
        c.execute('INSERT INTO shards VALUES(?,?,?,?)',(path.parent.name,rows,len(scenes),time.time()-start))
    return rows,len(scenes)

def yaw(q):
    w,x,y,z=map(float,q); return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def derive(c,limit_logs=None):
    logs=c.execute('SELECT DISTINCT s.raw_path FROM staged s LEFT JOIN features f ON s.token=f.token LEFT JOIN failures e ON s.token=e.token WHERE f.token IS NULL AND e.token IS NULL ORDER BY s.raw_path').fetchall()
    if limit_logs: logs=logs[:limit_logs]
    for (path,) in logs:
        rows=c.execute('SELECT token,split,session,log_name,frame_index,inp,reasoning,seen,consistency FROM staged WHERE raw_path=? AND token NOT IN (SELECT token FROM features) AND token NOT IN (SELECT token FROM failures)',(path,)).fetchall()
        try:
            with open(path,'rb') as f: frames=pickle.load(f)
        except Exception as e:
            with c: c.executemany('INSERT OR REPLACE INTO failures VALUES (?,?)',[(r[0],f'log load: {e!r}') for r in rows])
            continue
        for tok,split,session,log,idx,inp_s,reason,seen_s,mis_s in rows:
            try:
                inp=json.loads(inp_s); hs=frames[idx-3:idx+1]; seen=json.loads(seen_s); mismatches=json.loads(mis_s)
                if idx<3 or len(hs)!=4 or [h['token'] for h in hs]!=inp['history_frame_tokens'] or hs[-1]['token']!=tok: raise ValueError('history mismatch')
                times=[int(h['timestamp']) for h in hs]
                if times!=inp['published_timestamps_us'] or any(b<=a for a,b in zip(times,times[1:])): raise ValueError('timestamp mismatch')
                if any(t>times[-1] for t in inp['camera_timestamps_us']): raise ValueError('camera after decision')
                cmd=[int(v) for v in hs[-1]['driving_command']]
                if cmd not in [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]] or cmd!=inp['navigation_raw']: raise ValueError('invalid navigation')
                if mismatches: raise ValueError('inconsistent shared pre-action fields: '+str(mismatches))
                yaws=[yaw(h['ego2global_rotation']) for h in hs]; now=yaws[-1]; cx=math.cos(now); sx=math.sin(now); origin=hs[-1]['ego2global_translation']
                motion=[]
                for h,y,t in zip(hs,yaws,times):
                    dx=float(h['ego2global_translation'][0]-origin[0]); dy=float(h['ego2global_translation'][1]-origin[1]); dyn=[float(v) for v in h['ego_dynamic_state']]
                    motion.append({'seconds_before':(times[-1]-t)/1e6,'x_forward':cx*dx+sx*dy,'y_left':-sx*dx+cx*dy,'yaw_relative':math.atan2(math.sin(y-now),math.cos(y-now)),'velocity_x':dyn[0],'velocity_y':dyn[1],'acceleration_x':dyn[2],'acceleration_y':dyn[3]})
                feature={'navigation_onehot':cmd,'reasoning':reason,'history_2hz':motion}
                expected={(m,s) for m in ('il','rl') for s in (20261121,20261122,20261123)}
                audit={'n_records':len(seen),'complete_six':set(map(tuple,seen))==expected,'shared_fields_match':True,'camera_and_history_at_or_before_t0':True,'command_matches_published_frame':True,'history_recipe':inp['history_recipe'],'dropped_camera_slot':inp['dropped_camera_slot']}
                with c: c.execute('INSERT INTO features VALUES(?,?,?,?,?,?,?)',(tok,split,session,log,idx,j(feature),j(audit)))
            except Exception as e:
                with c: c.execute('INSERT OR REPLACE INTO failures VALUES (?,?)',(tok,repr(e)))
        print('derived',path,'n',len(rows),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--max-shards',type=int,default=0);ap.add_argument('--max-logs',type=int,default=0);ap.add_argument('--derive-only',action='store_true');args=ap.parse_args()
    t=time.time();c=setup();idx=split_index();done={r[0] for r in c.execute('SELECT name FROM shards')};paths=sorted(PRED.glob('*/predictions.jsonl.gz')); todo=[p for p in paths if p.parent.name not in done];print('shards',len(paths),'done',len(done),'remaining',len(todo),flush=True)
    if args.max_shards: todo=todo[:args.max_shards]
    if not args.derive_only:
        for n,p in enumerate(todo,1):
            rows,scenes=ingest(c,p,idx)
            if n%10==0 or n==len(todo): print('ingested',n,'/',len(todo),'rows',rows,'scenes',scenes,'elapsed',round(time.time()-t,1),flush=True)
    derive(c,args.max_logs)
    print('counts',{'shards':c.execute('select count(*) from shards').fetchone()[0], 'staged':c.execute('select count(*) from staged').fetchone()[0], 'features':c.execute('select count(*) from features').fetchone()[0], 'failures':c.execute('select count(*) from failures').fetchone()[0]},'elapsed',round(time.time()-t,1),flush=True)
if __name__=='__main__': main()
