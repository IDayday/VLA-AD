#!/usr/bin/env python3
"""Independently encode HUGSIM front images; pair diffs are separate offline labels."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse,hashlib,io,json,time,zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import Dinov2Model
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/world-vision';MODEL=Path('/mnt/LLM_weight/facebook/dinov2-base');HW=(224,392); MEAN=np.array([.485,.456,.406],dtype=np.float32);STD=np.array([.229,.224,.225],dtype=np.float32)
def digest(b):return hashlib.sha256(b).hexdigest()
def savejson(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(d,ensure_ascii=False,sort_keys=True,indent=2)+'\n');os.replace(tmp,p)
def encoded(p,entry):
 with zipfile.ZipFile(p) as z: b=z.read(entry)
 im=Image.open(io.BytesIO(b)).convert('RGB');return b,im

def observe(model,oid,p,entry):
 b,im=encoded(p,entry);arr=np.asarray(im);rh=digest(arr.tobytes()+str(im.size).encode()); feat=OUT/'images'/f'{rh}.npz'; record=OUT/'observations'/f'{digest(oid.encode())}.json'
 if record.exists():
  rec=json.loads(record.read_text())
  if rec['source_sha256']!=digest(b) or rec['rgb_sha256']!=rh:raise ValueError('source image changed: '+oid)
 else:
  rec={'observation_id':oid,'camera':'CAM_FRONT','source_zip':str(p),'zip_entry':entry,'source_format':Image.open(io.BytesIO(b)).format,'source_sha256':digest(b),'rgb_sha256':rh,'original_width':im.width,'original_height':im.height,'model_height':HW[0],'model_width':HW[1],'embedding_file':str(feat.relative_to(ROOT))}
 if not feat.exists():
  resized=np.asarray(im.resize((HW[1],HW[0]),Image.Resampling.BICUBIC),dtype=np.float32)/255.;x=(resized-MEAN)/STD
  with torch.inference_mode():out=model(pixel_values=torch.from_numpy(x.transpose(2,0,1).copy())[None]).last_hidden_state[0].cpu().numpy()
  if out.shape!=(449,768) or not np.isfinite(out).all():raise ValueError('bad embedding')
  feat.parent.mkdir(parents=True,exist_ok=True);tmp=feat.with_suffix('.partial');
  with tmp.open('wb') as f:np.savez(f,cls=out[0],patch=out[1:].reshape(16,28,768))
  os.replace(tmp,feat)
 savejson(record,rec);return rec,arr

def label(pair,one,two,a,b):
 if a.shape!=b.shape:raise ValueError('different original geometry '+pair)
 diff=np.abs(a.astype(np.int16)-b.astype(np.int16));m=(diff.max(axis=2)>2);anyd=(diff.max(axis=2)>0);yy,xx=np.nonzero(m)
 ma=np.asarray(Image.fromarray(a).resize((HW[1],HW[0]),Image.Resampling.BICUBIC),dtype=np.int16);mb=np.asarray(Image.fromarray(b).resize((HW[1],HW[0]),Image.Resampling.BICUBIC),dtype=np.int16)
 mask=(np.max(np.abs(ma-mb),axis=2)>2).reshape(16,14,28,14); frac=mask.mean(axis=(1,3)).astype(np.float32)
 target=OUT/'offline-pair-labels'/f'{digest(pair.encode())}.npz';target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('wb') as f:np.savez_compressed(f,patch_fraction_gt2=frac,patch_any_gt2=frac>0)
 return {'pair_id':pair,'clear_id':one['observation_id'],'traffic_id':two['observation_id'],'same_encoded_bytes':one['source_sha256']==two['source_sha256'],'same_rgb':one['rgb_sha256']==two['rgb_sha256'],'rgb_mae_255':float(diff.mean()),'changed_any_fraction':float(anyd.mean()),'changed_gt2_fraction':float(m.mean()),'gt2_bbox_xyxy_inclusive':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())] if len(xx) else None,'changed_bbox_input_approx_wh':[float((xx.max()-xx.min()+1)*HW[1]/a.shape[1]),float((yy.max()-yy.min()+1)*HW[0]/a.shape[0])] if len(xx) else None,'offline_label_path':str(target.relative_to(ROOT))}

def motion_run(model, motion_root, limit, *, manifest_groups=None, status_name='status.json', threads=2):
 import cv2
 cv2.setNumThreads(threads)
 root=Path(motion_root); rendered=root/'rendered' if (root/'rendered').is_dir() else root
 roster={}; groups={}
 if manifest_groups is None:
  manifest_groups=(('manifest.json','main'),('equal-endpoints.json','equal_endpoints'))
 for manifest_name,group in manifest_groups:
  manifest_path=root/manifest_name
  if manifest_path.is_file():
   manifest=json.loads(manifest_path.read_text());group_cases=manifest.get('cases',[])
   for c in group_cases:
    if c['id'] in roster:raise ValueError('duplicate manifest case id')
    roster[c['id']]=(c,manifest_path);groups[c['id']]=group
 ready=sorted(x for x in rendered.iterdir() if x.is_dir() and (x/'frames.zip').is_file() and (x/'RENDER.json').is_file()) if rendered.is_dir() else []
 extra=[x.name for x in ready if x.name not in roster];folders=[x for x in ready if x.name in roster]
 if limit: folders=folders[:limit]
 output=OUT/'motion';output.mkdir(parents=True,exist_ok=True); completed=[]; errors={}
 def ready_audit(folder):
  try:
   receipt=json.loads((folder/'RENDER.json').read_text());old=json.loads((output/'offline-audit'/f'{folder.name}.json').read_text())
   paths=[ROOT/z for side in ('slow','fast') for z in [old[side]['flow_file'],old[side]['ego_file'],*old[side]['embedding_files']] if z]
   return old.get('frames_sha256')==receipt.get('frames_sha256') and len(paths)==12 and all(p.is_file() for p in paths) and old.get('current_same_rgb')
  except (FileNotFoundError,KeyError,ValueError):return False
 completed=[folder.name for folder in folders if ready_audit(folder)]
 def write_status():
  savejson(output/status_name,{'completed':completed,'errors':errors,'ready_render_directories':len(folders),'unregistered_ready_directories':extra,'groups':{g:{'expected':sum(v==g for v in groups.values()),'complete':sum(groups.get(n)==g for n in completed),'missing':sorted(k for k,v in groups.items() if v==g and k not in completed)} for _,g in manifest_groups},'input_root':str(root),'flow_method':'Farneback; independent RGB history per world, 392x224; dx,dy pixels per frame; ego/camera motion not subtracted','note':'current RGB difference masks are offline audit, not model input'})
 write_status()
 for folder in folders:
  if folder.name in completed:continue
  try:
   zpath=folder/'frames.zip'; receipt=json.loads((folder/'RENDER.json').read_text())
   if folder.name not in roster:raise ValueError('ready render not in either frozen manifest')
   auditfile=output/'offline-audit'/f'{folder.name}.json'
   if auditfile.exists():
    old=json.loads(auditfile.read_text()); same=old.get('frames_sha256')==receipt.get('frames_sha256');
    allpaths=[ROOT/z for side in ('slow','fast') for z in [old[side]['flow_file'],old[side]['ego_file'],*old[side]['embedding_files']] if z]
    if same and len(allpaths)==12 and all(x.is_file() for x in allpaths) and old.get('current_same_rgb'):
     completed.append(folder.name);write_status();continue
   h=hashlib.sha256()
   with zpath.open('rb') as stream:
    for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
   if h.hexdigest()!=receipt.get('frames_sha256'):raise ValueError('render archive hash mismatch')
   with zipfile.ZipFile(zpath) as z:
    names=set(z.namelist()); entries={}
    for side in ('slow','fast'):
     prefix=f'{side}/CAM_FRONT/'; entries[side]=sorted([n for n in names if n.startswith(prefix) and n.endswith('.png')],key=lambda n:int(Path(n).stem))
     if len(entries[side])!=4:raise ValueError(f'{side}: expected four images, got {len(entries[side])}')
    timestamps={side:[int(Path(n).stem) for n in entries[side]] for side in entries}
    if timestamps['slow']!=timestamps['fast'] or len(set(timestamps['slow']))!=4:raise ValueError('time grids do not match')
   frames={}; records={}; histories={}
   for side in ('slow','fast'):
    frames[side]=[];records[side]=[]
    for ts,entry in zip(timestamps[side],entries[side]):
     oid=f'motion:{folder.name}:{side}:{ts}';record,arr=observe(model,oid,zpath,entry);records[side].append(record);frames[side].append(arr)
    # Each trajectory uses only its own four history frames. No pair-derived inputs.
    grays=[cv2.cvtColor(cv2.resize(a,(HW[1],HW[0]),interpolation=cv2.INTER_CUBIC),cv2.COLOR_RGB2GRAY) for a in frames[side]]
    flows=[]
    for ga,gb in zip(grays,grays[1:]):
     flow=cv2.calcOpticalFlowFarneback(ga,gb,None,0.5,3,15,3,5,1.2,0);flows.append(flow.astype(np.float32))
    flowdir=output/'single-world-flow';flowdir.mkdir(exist_ok=True);flowpath=flowdir/f'{folder.name}-{side}.npz'
    with flowpath.open('wb') as f:np.savez_compressed(f,flow_px=np.stack(flows),time_us=np.array(timestamps[side],dtype=np.int64))
    histories[side]={'observation_ids':[r['observation_id'] for r in records[side]],'embedding_files':[r['embedding_file'] for r in records[side]],'timestamps_us':timestamps[side],'flow_file':str(flowpath.relative_to(ROOT))}
    # Ego history is a separate source channel, never used to modify pixel flow.
    case,manifest_path=roster[folder.name]
    steps=case.get('exposure_steps'); ego=case.get('ego_states_prefix')
    if steps is not None and ego is not None:
     if len(steps)!=4 or [int(k)*250000 for k in steps]!=timestamps[side] or max(steps)>=len(ego):raise ValueError('ego history timestamp mismatch')
     egodir=output/'single-world-ego';egodir.mkdir(exist_ok=True);egopath=egodir/f'{folder.name}-{side}.json'
     savejson(egopath,{'timestamps_us':timestamps[side],'ego_states':[ego[k] for k in steps],'source':str(manifest_path),'camera_motion_compensated':False})
     histories[side]['ego_file']=str(egopath.relative_to(ROOT))
    else:raise ValueError('missing ego history in manifest')
   diffs=[]
   for k,ts in enumerate(timestamps['slow']):
    diffs.append(label(f'motion:{folder.name}:{ts}',records['slow'][k],records['fast'][k],frames['slow'][k],frames['fast'][k]))
   current_same_rgb=records['slow'][-1]['rgb_sha256']==records['fast'][-1]['rgb_sha256'];current_same_bytes=records['slow'][-1]['source_sha256']==records['fast'][-1]['source_sha256']
   result={'case_id':folder.name,'frames_sha256':receipt['frames_sha256'],'input_source':str(zpath),'times_us':timestamps['slow'],'slow':histories['slow'],'fast':histories['fast'],'current_same_rgb':current_same_rgb,'current_same_png_bytes':current_same_bytes,'offline_pair_differences':diffs}
   # Each single-world model input is a separate file; paired audit remains offline-only.
   single=output/'single-world-history';single.mkdir(exist_ok=True)
   for side in ('slow','fast'):savejson(single/f'{folder.name}-{side}.json',{'case_id':folder.name,'side':side,**histories[side]})
   audit=output/'offline-audit';audit.mkdir(exist_ok=True);savejson(audit/f'{folder.name}.json',result)
   if not current_same_rgb:raise ValueError('current frame RGB mismatch')
   completed.append(folder.name);write_status()
   print('motion',folder.name,'frames',8,'current_rgb_equal',current_same_rgb,'current_bytes_equal',current_same_bytes,flush=True)
  except Exception as e:errors[folder.name]=repr(e);write_status();print('motion error',folder.name,repr(e),flush=True)
 write_status()
 print('motion cases',len(completed),'errors',len(errors),flush=True)
 return len(completed),len(roster),len(errors)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',choices=['world-pairs','world-views'],default='world-pairs');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--motion-root',type=Path,help='append completed slow/fast motion cases');ap.add_argument('--follow',action='store_true');ap.add_argument('--poll-seconds',type=float,default=20);args=ap.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1);t=time.time();OUT.mkdir(parents=True,exist_ok=True)
 model=Dinov2Model.from_pretrained(str(MODEL),local_files_only=True).float().eval();
 if args.motion_root is not None:
  while True:
   complete,expected,errors=motion_run(model,args.motion_root,args.limit)
   if not args.follow or (expected and complete==expected and not errors):return
   time.sleep(args.poll_seconds)
 all_pairs=[];sources={}
 if args.source=='world-pairs':
  base=ROOT/'inputs/world-pairs';worlds=json.loads((base/'worlds.json').read_text());pairs=json.loads((base/'pairs.json').read_text());pairs=[p for p in pairs if p['config_exact'] and p['classification']=='empty_vs_single' and p['added_actor']['planner']=='ConstantPlanner']
  if len(pairs)!=196:raise ValueError('strict pair count changed')
  for p in pairs:
   a,b=p['world_indices'];ids=[]
   for i in (a,b):
    w=worlds[i];r=w['sample_slots'][0][0];oid=f'first-world:{i:03d}:{w["scenario"]}';ids.append(oid);sources[oid]=(r['camera_zip'],r['first_camera_entries']['<FRONT VIEW>'])
   all_pairs.append((p['pair_id'],*ids))
 else:
  manifest=json.loads((ROOT/'inputs/world-views/manifest.json').read_text())
  for case in manifest['cases']:
   folder=ROOT/'inputs/world-views/rendered'/case['id'];receipt=folder/'RENDER.json';p=folder/'frames.zip'
   if not(receipt.is_file() and p.is_file()):continue
   rec=json.loads(receipt.read_text());at=rec['first_input_timing_us'];ids=[]
   for condition in ('clear','traffic'):
    oid=f'late:{case["id"]}:{condition}';ids.append(oid);sources[oid]=(str(p),f'{condition}/CAM_FRONT/{at}.png')
   all_pairs.append(('late:'+case['id'],*ids))
 if args.limit:sources=dict(list(sources.items())[:args.limit])
 records={};images={}
 for n,(oid,(p,entry)) in enumerate(sources.items(),1):
  rec,arr=observe(model,oid,p,entry);records[oid]=rec;images[oid]=arr
  if n%25==0 or n==len(sources):print('observations',n,'/',len(sources),'elapsed',round(time.time()-t,1),flush=True)
 stats=[]
 for pair,aa,bb in all_pairs:
  if aa in records and bb in records:stats.append(label(pair,records[aa],records[bb],images[aa],images[bb]))
 savejson(OUT/f'{args.source}-observations.json',list(records.values()));savejson(OUT/f'{args.source}-offline-pairs.json',{'description':'offline label only; never use at deployment','pairs':stats})
 summary={'source':args.source,'observations':len(records),'unique_rgb':len({r['rgb_sha256'] for r in records.values()}),'pairs':len(stats),'identical_rgb':sum(p['same_rgb'] for p in stats),'gt2_zero_pairs':sum(p['changed_gt2_fraction']==0 for p in stats),'gt2_below_0.01pct':sum(p['changed_gt2_fraction']<0.0001 for p in stats),'median_gt2_fraction':float(np.median([p['changed_gt2_fraction'] for p in stats])) if stats else None,'median_bbox_input_wh':np.median([p['changed_bbox_input_approx_wh'] for p in stats if p['changed_bbox_input_approx_wh']],axis=0).tolist() if any(p['changed_bbox_input_approx_wh'] for p in stats) else None,'seconds':time.time()-t,'model':'facebook/dinov2-base local fp32','network_input_shape':[224,392],'patch_grid':[16,28],'last_hidden_state':'model final layernorm; no token L2; optionally normalize each token on read','resize':'PIL bicubic RGB, no crop, direct 800x450 to 392x224 (1.6% aspect ratio adjustment)','input_scale':'RGB / 255; ImageNet mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)','pair_labels':'separate offline-only pixel diff >2 per channel, patch fraction after bicubic'};savejson(OUT/f'{args.source}-summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
