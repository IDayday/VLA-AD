"""Audit all adaptive epochs against matching primary-seed baseline evidence."""
import argparse,csv
from pathlib import Path
from source_data import ROOT,read,write,digest
from stage5_state import checkpoint_files,checkpoint_receipt
CANON=ROOT/'runs/selected65k-v2-b192-e04-r2'
SEED=20261121

def collect(require_complete=False):
 test_base=ROOT.parent/'records/navtest-epoch-04.json'
 hard_base=ROOT.parent/'stage4/records/navhard-plain-20261121.json'
 b,h=read(test_base),read(hard_base)
 assert b['status']==h['status']=='PASS' and b['seed']==h['seed']==SEED
 assert b['coverage']==12146 and (h['coverage'],h['pairs'])==(5912,225)
 decision=read(ROOT/'records/adaptive-decision.json')
 terminal=decision['status']=='STOP'
 active=read(ROOT/'records/active-training-cluster.json')
 planned=4
 if active.get('run'):
  planned=max(planned,read(Path(active['run'])/'roster-accepted.json')['epochs'])
 planned=max([planned,*decision.get('next_epochs',[])])
 end=int(decision['through_epoch']) if terminal else planned
 rows=[];sources={str(p.relative_to(ROOT.parent)):digest(p) for p in [test_base,hard_base]}
 for epoch in range(1,end+1):
  step=872*epoch
  row=dict(epoch=epoch,step=step,checkpoint=None,checkpoint_ready=False,navtest_ready=False,navhard_ready=False)
  c=CANON/'train'/f'epoch-{epoch:02}.json'
  t=CANON/f'navtest-epoch-{epoch:02}.json'
  v=CANON/f'navhard-epoch-{epoch:02}-{SEED}.json'
  if c.exists():
   ck=read(c);cp=Path(ck['checkpoint'])
   assert (ck['status'],ck['epoch'],ck['step'],ck['world_size'])==('PASS',epoch,step,48)
   assert ck['files']==checkpoint_receipt(cp,48) and set(ck['files'])==set(checkpoint_files(48))
   for rank in range(48):
    sampler=read(cp/f'sampler-state-{rank:02}.json')
    assert (sampler['optimizer_step'],sampler['rank'],sampler['world_size'],sampler['epoch_complete'])==(step,rank,48,True)
   row.update(checkpoint=str(cp),checkpoint_ready=True)
   sources[str(c.relative_to(ROOT.parent))]=digest(c)
  if t.exists():
   z=read(t)
   assert row['checkpoint_ready'] and (z['status'],z['epoch'],z['step'],z['seed'],z['coverage'],z['checkpoint'])==('PASS',epoch,step,SEED,12146,row['checkpoint'])
   assert all(0<=z[m]<=100 for m in ['pdms','epdms'])
   row.update(navtest_ready=True,pdms=z['pdms'],epdms=z['epdms'],delta_pdms=z['pdms']-b['pdms'],delta_epdms=z['epdms']-b['epdms'])
   sources[str(t.relative_to(ROOT.parent))]=digest(t)
  if v.exists():
   z=read(v)
   assert row['checkpoint_ready'] and (z['status'],z['epoch'],z['step'],z['seed'],z['coverage'],z['pairs'],z['checkpoint'])==('PASS',epoch,step,SEED,5912,225,row['checkpoint'])
   assert all(0<=z[m]<=100 for m in ['value','stage1','stage2'])
   row.update(navhard_ready=True,navhard=z['value'],navhard_stage1=z['stage1'],navhard_stage2=z['stage2'],delta_navhard=z['value']-h['value'])
   sources[str(v.relative_to(ROOT.parent))]=digest(v)
  rows.append(row)
 complete=terminal and all(r['navtest_ready'] and r['navhard_ready'] for r in rows)
 if require_complete and not complete:raise ValueError('Adaptive training or final evaluations remain incomplete')
 qualified=[r for r in rows if r['navtest_ready'] and r['navhard_ready'] and r['delta_pdms']>=0 and r['delta_epdms']>=0 and r['delta_navhard']>0]
 chosen=max(qualified,key=lambda r:(r['navhard'],r['epdms'],r['pdms'],-r['epoch'])) if complete and qualified else None
 output=dict(status='PASS' if complete else 'PARTIAL',terminal=terminal,epochs=end,seed=SEED,
  coverage=dict(navtest=12146,navhard=5912,pairs=225),baseline=dict(epoch=4,pdms=b['pdms'],epdms=b['epdms'],navhard=h['value']),
  rows=rows,decision=decision,chosen=chosen,selection_uses_test=True,sources=sources)
 write(ROOT/'records/adaptive-primary-results.json',output)
 columns=['epoch','step','checkpoint','checkpoint_ready','navtest_ready','navhard_ready','pdms','epdms','navhard','navhard_stage1','navhard_stage2','delta_pdms','delta_epdms','delta_navhard']
 with (ROOT/'records/adaptive-primary-results.csv').open('w') as stream:
  writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
 print(output['status'],[{k:r.get(k) for k in ['epoch','pdms','epdms','navhard']} for r in rows],flush=True)
 return output

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--require-complete',action='store_true')
 collect(parser.parse_args().require_complete)
