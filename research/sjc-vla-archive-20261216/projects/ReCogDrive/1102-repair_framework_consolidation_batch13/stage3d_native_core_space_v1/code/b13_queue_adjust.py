"""Reprioritize only unclaimed own tasks by immutable replacements; never touch residents/global control."""
from b13_common import *
def hold(task,reason):
 assert task.startswith('b13_');assert (ROOT/'resources/tasks'/(task+'.json')).exists()
 if (POOL/'results'/(task+'.json')).exists():return False
 folder=POOL/'claims'/task
 try:folder.mkdir()
 except FileExistsError:return False
 receipt=ROOT/'resources/hold_receipts'/(task+'.json');atomic(receipt,dict(status='B13_SUPERSEDED_ENGINEERING_HOLD',time=stamp(),reason=reason,batch=13),True);os.link(receipt,folder/'OWNER.json');p=ROOT/'resources/ENGINEERING_REPLACEMENTS.json';record=read(p) if p.exists() else dict(held_tasks=[]);record['held_tasks'].append(dict(task=task,owner=str(folder/'OWNER.json'),reason=reason));record['time']=stamp();atomic(p,record);return True
def boost_pairing():
 tasks=[];source=ROOT/'frozen_code/r035/b13_pairing_control.py'
 for suffix in ['TRAIN_fit','real16','real16_gate']+[f'full_part{j}' for j in range(8)]+['acceptance']:
  old='b13_r035_pairing_control_'+suffix
  if not hold(old,'Preserve core S3 priority over long IL cache preparation; same frozen science and output paths'):continue
  d=read(ROOT/'resources/tasks'/(old+'.json'));priority=11 if suffix.startswith('full_part') else 8 if suffix=='real16' else 7;tasks.append(submit('b13_r038_pairing_priority_'+suffix,source,d['arguments'],gpu=d['resources']['gpu_count'],cpu=d['resources']['cpu_count'],needs=d['requires'],priority=priority))
 atomic(ROOT/'resources/submissions/r038.json',dict(time=stamp(),tasks=tasks,scope='Operational priority correction for core planned R1; same frozenr035code/math/data/output paths. Only own unclaimed tasks held; running tasks unchanged'),True)
 print('S3_PRIORITY_REPLACEMENTS',len(tasks),flush=True)
def short_slices():
 gate=read(RUN/'full_feedback/v1/FAST16_GATE.json');assert gate['status']=='PASS_B13_IL_EXACT_SCORE_MEMO_REAL16' and gate['maximum_array_error']<1e-10;source=ROOT/'frozen_code/r037/b13_il_feedback.py';tasks=[];parts=[]
 for k in [7,8,9,10]:
  for q in range(8):
   old=f'b13_r029_IL_K{k}_three_dose_feedback_part{q}'
   if not hold(old,'Exact-scoring memoization passed9600-trajectory real16 gate; split own unclaimed long pool into4 nonoverlapping shorter tasks'):continue
   d=read(ROOT/'resources/tasks'/(old+'.json'));needs=d['requires']+[need(RUN/'full_feedback/v1/FAST16_GATE.json','PASS_B13_IL_EXACT_SCORE_MEMO_REAL16')]
   for s in range(4):tasks.append(submit(f'b13_r039_IL_K{k}_pool{q}_slice{s}',source,['pool','--K',k,'--pool',q,'--sub',s,'--fast'],gpu=16,cpu=112,needs=needs,priority=25))
   paths=[RUN/f'full_feedback/v1/K{k}/formal/pools/{q:02d}/slices/{s:02d}/COMPLETE.json' for s in range(4)];tasks.append(submit(f'b13_r039_IL_K{k}_pool{q}_join',source,['slice_join','--K',k,'--pool',q],cpu=4,needs=[need(p,'COMPLETE_B13_IL_FULL_FEEDBACK_POOL') for p in paths],priority=22));parts.append(dict(K=k,pool=q,original_task=old,new_world=2048,rank_formula=f'{q}*64+j+512*slice',preserves_original_world512_residues=True))
 atomic(ROOT/'resources/submissions/r039.json',dict(time=stamp(),tasks=tasks,scope='Exact-array parity accepted; reslice only unclaimed pools, keep all original in-flight ranks and savedcases; no scoring/candidate/noise changes',parts=parts,gate=ref(RUN/'full_feedback/v1/FAST16_GATE.json')),True);print('EXACT_SHORT_SLICE_REPLACEMENTS',len(tasks),len(parts),flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('action',choices=['boost_pairing','short_slices']);a=p.parse_args();boost_pairing() if a.action=='boost_pairing' else short_slices()
