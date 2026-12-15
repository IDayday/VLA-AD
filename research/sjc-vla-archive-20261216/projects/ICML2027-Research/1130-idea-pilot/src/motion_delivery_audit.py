#!/usr/bin/env python3
"""Read-only audit of frozen motion panels; outputs only results/delivery-audit."""
import json, hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent; BASE=R/'results/motion-label-transport'; OUT=R/'results/delivery-audit'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def counts(p,y):
 return {'total':int(p.size),'safe':int((p==-1).sum()),'unknown':int((p==0).sum()),'contact':int((p==1).sum()),'false_safe':int(((p==-1)&(y==1)).sum()),'false_contact':int(((p==1)&(y==-1)).sum())}
result={'method':'Independent arithmetic from frozen arrays, B=4 visible prefix and trace. Fallback calls derived from unknown unique world/trajectory pairs; full-label equivalence reconstructed with verified contacts. Does not independently rerun geometry.','panels':{},'controls':{},'files':{}}
for name,sub in [('main195',''),('wide195','wide195'),('blind54','blind54'),('crossing','crossing')]:
 d=BASE/sub; pred=np.load(d/'blind-predictions.npz'); gold=np.load(d/'verified-contacts.npz'); feat=np.load(d/'blind-features.npz'); vis=np.load(d/'visible-training/budget-4.npz'); f=load(d/'blind-path-fingerprints.json'); traces=load(d/'query-traces.json')['rows']; lock=load(d/'blind-lock.json'); n=len(feat['id']); p=pred['prediction']; y=gold['actual']; actions=list(feat['paths'].shape); families=f['families']; problems=[]
 for obj in (pred,gold,vis):
  if not np.array_equal(obj['id'],feat['id']): problems.append('id alignment')
 if not np.array_equal(pred['actions'],gold['actions']) or not np.array_equal(pred['actions'],vis['actions']) or list(pred['actions'])!=f['actions']: problems.append('action alignment')
 if not np.array_equal(feat['probes'],y[:,:,:2]): problems.append('source probes differ from verified contacts')
 fingerprint_errors=0; reps_errors=0; seenrows={r['id']:r for r in f['rows']}
 for i in range(n):
  row=seenrows[str(feat['id'][i])]; hashes=[hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest() for x in feat['paths'][i]]
  fingerprint_errors+=sum(a!=b for a,b in zip(hashes,row['trajectory_sha256']))
  reps=[hashes.index(h) for h in hashes]; reps_errors+=sum(a!=b for a,b in zip(reps,pred['representative'][i]))+sum(a!=b for a,b in zip(reps,row['first_exact_representative_index']))
 coverage={}
 for w in range(2):
  for fam in ['native_il','native_rl','dense_control','all_targets']:
   ix=[j for j in range(2,28) if fam=='all_targets' or families[j]==fam]; coverage[f'{["slow","fast"][w]}:{fam}']=counts(p[:,w,ix],y[:,w,ix])
 costs={}; case_rows=[]; errors=[]
 scopes=list(vis['scopes']); policies=list(vis['policies']); worlds=list(vis['worlds']); names=list(pred['actions']); tmap={r['id']:r for r in traces}
 for si,scope in enumerate(scopes):
  ix=list(range(2,7)) if scope=='native_vla' else list(range(2,28))
  for pi,policy in enumerate(policies):
   vals=[]; direct=[]; numwrong=0
   for i in range(n):
    row=tmap[str(feat['id'][i])][scope][policy]; b=row['budgets']['4']; v=vis['visible'][i,si,pi]; paid=vis['paid'][i,si,pi]; expected=np.where(y[i]==1,1,-1); wrong=int(((v!=0)&(v!=expected)).sum()); numwrong+=wrong
    # B4 prefix and its paid unique world/action fingerprint pairs, including 4 probes.
    trace=row['priority_query_trace'][:4]; keys={(w,int(pred['representative'][i,a])) for w in range(2) for a in (0,1)}
    for t in trace:
     w=worlds.index(t['world']); a=names.index(t['action']);
     if (y[i,w,a]==1)!=t['contact']: errors.append(f'{i}:{scope}:{policy}:trace value')
     keys.add((w,int(pred['representative'][i,a])))
    pending={(w,int(pred['representative'][i,a])) for w in range(2) for a in ix if v[w,a]==0}-keys
    total=len(keys)+len(pending)
    # Exhaustive counts unique targets, not source + targets; probe duplicates already queried can be reused.
    exhaustive=len({(w,int(pred['representative'][i,a])) for w in range(2) for a in ix}-{(w,int(pred['representative'][i,a])) for w in range(2) for a in (0,1)})
    if total!=b['including_probe_calls'] or len(trace)!=b['priority_calls'] or len(pending)!=b['fallback_calls']: errors.append(f'{i}:{scope}:{policy}:cost {total}/{b["including_probe_calls"]}, pending {len(pending)}/{b["fallback_calls"]}')
    vals.append(total);direct.append(exhaustive)
    # all visible correct, fallback supplies every unknown from ground truth.
    case_rows.append({'id':str(feat['id'][i]),'scope':scope,'policy':policy,'prefix_calls_including_4':len(keys),'fallback_unique':len(pending),'complete_calls':total,'target_exhaustive_unique':exhaustive,'visible_wrong':wrong})
   costs[f'{scope}:{policy}']={'cases':n,'complete_total':sum(vals),'complete_mean':sum(vals)/n,'target_exhaustive_total':sum(direct),'target_exhaustive_mean':sum(direct)/n,'visible_wrong':numwrong}
 # direct lock bindings only, plus explicit path inputs
 hashes={}
 for key,filename in [('features_sha256','blind-features.npz'),('predictions_sha256' if 'predictions_sha256' in lock else 'certificates_sha256','blind-predictions.npz')]:
  actual=sha(d/filename); hashes[filename]={'actual':actual,'expected':lock[key],'match':actual==lock[key]}
 for key in ('source_inputs_sha256','sources'):
  for path,expect in lock.get(key,{}).items():
   q=Path(path); hashes[path]={'expected':expect,'actual':sha(q) if q.is_file() else None,'match':q.is_file() and sha(q)==expect}
 hashes['blind-lock.json']={'actual':sha(d/'blind-lock.json'),'expected':f['blind_lock_sha256'],'match':sha(d/'blind-lock.json')==f['blind_lock_sha256']}
 result['panels'][name]={'cases':n,'reconstructions':len(set(feat['group'])),'folds':{str(int(x)):int((feat['fold']==x).sum()) for x in np.unique(feat['fold'])},'coverage':coverage,'costs':costs,'fingerprint_errors':fingerprint_errors,'representative_errors':reps_errors,'sat_archive_mismatches':int((~gold['sat_matches_archive']).sum()),'alignment_problems':problems,'cost_errors':errors,'binding_hashes':hashes,'sources':{x:str((d/x).relative_to(R)) for x in ['blind-features.npz','blind-predictions.npz','verified-contacts.npz','blind-path-fingerprints.json','blind-lock.json','query-traces.json','visible-training/budget-4.npz']}}
 (OUT/f'{name}-case-costs.json').write_text(json.dumps(case_rows,ensure_ascii=False,indent=2)+'\n')
main=np.load(BASE/'blind-features.npz'); test=np.load(BASE/'blind54/blind-features.npz'); train=np.load(R/'results/motion-certificate-student/all-training-labels.npz') if (R/'results/motion-certificate-student/all-training-labels.npz').exists() else None
result['split']={'main_train_fold_0_2_groups':len(set(main['group'][main['fold']<3])),'blind54_groups':len(set(test['group'])),'group_overlap':sorted(set(main['group'][main['fold']<3]) & set(test['group'])),'case_id_overlap':sorted(set(main['id'][main['fold']<3]) & set(test['id'])),'actual_training_file':None if train is None else {'folds':np.unique(train['fold']).tolist(),'group_overlap':sorted(set(train['group'])&set(test['group']))}}
student={}
for fam in ('all','without_il'):
 q=R/'results/motion-certificate-student'/f'{fam}-training-labels.npz'; z=np.load(q); ref=np.load(BASE/'verified-contacts.npz')['actual'][z['source_indices']].copy()
 if fam=='without_il': ref[:,:,2:5]=0
 student[fam]={'cases':len(z['id']),'complete_mismatches':int((z['complete']!=ref).sum()),'cost_sums_initial_priority_complete_exhaustive':np.sum(z['cost'],axis=0).tolist(),'source':str(q.relative_to(R))}
result['student']=student
for name,sub in [('main195',''),('blind54','blind54'),('crossing','crossing')]:
 d=R/'results/motion-query-controls'/sub; rows=load(d/'all-rows.json'); summ=load(d/'all-summary.json'); comparison={}
 for scope,arr in rows.items():
  mm=summ[scope]['metrics']; bad={}
  for k,v in mm.items():
   if k not in arr[0]: continue
   avg=float(np.mean([r[k] for r in arr]));
   if abs(avg-v['mean'])>1e-10:bad[k]=[avg,v['mean']]
  comparison[scope]={'rows':len(arr),'mean_mismatches':bad,'joint_fraction':mm['joint_fraction']['mean'],'any_single_probe_fraction':mm['any_single_probe_fraction']['mean'],'same_world_only_fraction':mm['same_world_only_fraction']['mean']}
 result['controls'][name]={'summary_vs_rows':comparison,'source':str((d/'all-rows.json').relative_to(R)),'limitation':'checks reported aggregation only, not independent recomputation of control policy or geometry'}
OUT.mkdir(exist_ok=True,parents=True);(OUT/'acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x: x.item() if isinstance(x,np.generic) else str(x))+'\n')
print(json.dumps({'panels':{k:{'cost_errors':len(v['cost_errors']),'fingerprint_errors':v['fingerprint_errors'],'reps_errors':v['representative_errors'],'costs':v['costs']} for k,v in result['panels'].items()},'split':result['split'],'controls':result['controls']},ensure_ascii=False,indent=2,default=lambda x: x.item() if isinstance(x,np.generic) else str(x)))
