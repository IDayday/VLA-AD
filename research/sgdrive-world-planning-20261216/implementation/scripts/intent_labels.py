import numpy as np,json
from pathlib import Path
D=Path(__file__).resolve().parents[1]
R=D/'research_v2'
root=D.parent/'qwen_drive_64_wta_20261128/data'
L=root/'G061000_joint_coarse_fine_inputs'
M=root/'G061000_nominal_pose_road_targets'
def labels():
 m=json.loads((L/'metadata.json').read_text());geo=json.loads((M/'metadata.json').read_text())
 assert m['state']==geo['state']=='complete' and m['tokens']==geo['tokens'] and m['generator_checkpoint']==geo['generator_checkpoint']
 n=len(m['tokens']);assert n==len(set(m['tokens']))==103288
 d={k:np.memmap(L/v['file'],dtype=v['storage_dtype'],mode='r',shape=(n,*v['shape'])) for k,v in m['fields'].items()}
 d['corners']=np.load(M/'inside_corners.npy',mmap_mode='r')
 assert np.load(M/'known.npy').all() and np.load(M/'ready.npy').all()
 return m,geo,d
if __name__=='__main__':
 m,g,d=labels();idx={t:i for i,t in enumerate(m['tokens'])};order=[]
 for line in open(R/'train.jsonl'):
  x=json.loads(line);i=idx[x['token']];assert g['logs'][i]==x['log_name'];order.append(i)
 assert sorted(order)==list(range(103288))
 ok=d['score_mask'];c=d['official_components'];cm=d['component_mask']
 print({k:(v.shape,str(v.dtype)) for k,v in d.items()})
 assert np.isfinite(d['candidate_trajectories']).all() and np.isfinite(d['official_total'][ok]).all() and np.isfinite(c[cm]).all()
 print(ok.sum(),cm.sum((0,1)),np.nanmin(c,axis=(0,1)),np.nanmax(c,axis=(0,1)),d['official_total'][ok].min(),d['official_total'][ok].max())
 valid=ok&cm.all(-1)
 assert valid.any(-1).all()
 corners=d['corners']
 assert corners.max()<=4
 report=dict(eligible=len(order),valid_scores=int(ok.sum()),valid_complete_labels=int(valid.sum()),corner_supervision_steps=int(corners.size),
   source=str(L),source_road=str(M),generator=m['generator_checkpoint'],components=['NC','DAC','DDC','TTC','progress','comfort'],scope='Navtrain. Offline alternative trajectory supervision, not deployed. Corner count from nominal vehicle geometry, separate from official DAC.')
 print(report)
 np.save(R/'label_index.npy',order)
 (R/'labels.json').write_text(json.dumps(report,indent=2))
