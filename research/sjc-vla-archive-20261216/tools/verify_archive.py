#!/usr/bin/env python3
"""CPU-only integrity and result-evidence checks for this archive."""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True

def main():
 records=[json.loads(s) for s in (ROOT/'provenance/FILES.jsonl').read_text().splitlines()]
 spec=importlib.util.spec_from_file_location('snapshot_exporter',ROOT/'tools/export_archive.py')
 exporter=importlib.util.module_from_spec(spec);spec.loader.exec_module(exporter)
 errors=[]
 def check(row):
  p=ROOT/row['path']
  if not p.is_file(): return row['path']+': missing'
  data=p.read_bytes()
  if hashlib.sha256(data).hexdigest()!=row['sha256']: return row['path']+': SHA256 mismatch'
  sanitized,changes=exporter.sanitize(data)
  if sanitized is None or changes: return row['path']+': unsanitized credential pattern'
  return None
 with ThreadPoolExecutor(max_workers=12) as pool:
  errors.extend(x for x in pool.map(check,records) if x)
 for child in ROOT.iterdir():
  if child.name=='projects':continue
  generated_files=[child] if child.is_file() else list(child.rglob('*'))
  for p in generated_files:
   if not p.is_file():continue
   sanitized,changes=exporter.sanitize(p.read_bytes())
   if sanitized is None or changes:errors.append(str(p.relative_to(ROOT))+': generated-file credential pattern')
 paths=[row['path'] for row in records]
 if len(paths)!=len(set(paths)): errors.append('Duplicate exported paths')
 for row in records:
  if row['path'] in {'projects/Alpamayo/1214-ga-full-navtrain/code/'+name for name in ['model.py','train.py','labels.py']} and row['source_sha256']!=row['sha256']:
   errors.append(row['path']+': primary algorithm changed during export')
 required=[
  'Alpamayo/1214-ga-full-navtrain/code/model.py',
  'Alpamayo/1214-ga-full-navtrain/code/train.py',
  'Alpamayo/1214-ga-full-navtrain/code/labels.py',
  'Alpamayo/1214-ga-full-navtrain/code-fast/data.py',
  'Alpamayo/1214-ga-full-navtrain/inertial/geometry.py',
  'Alpamayo/1127-batch4-edge-navsim-posttraining/code/navsim_data.py',
  'Alpamayo/1126-edge-single-85/checkpoints/v023-stock-rig-motion/policy/camera_geometry.py',
  'ReCogDrive/1028-drivor_batch1/upstream/DrivoR/navsim/agents/drivoR/transformer_decoder.py',
  'ReCogDrive/1028-drivor_batch1/upstream/DrivoR/navsim/agents/drivoR/layers/utils/mlp.py',
  'ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/evaluate/pdm_score.py',
  'compute-pool/poollib/monitor.py',
 ]
 for rel in required:
  if not (ROOT/'projects'/rel).is_file(): errors.append('Required code dependency missing: '+rel)
 sdk=ROOT/'projects/Alpamayo/1127-batch4-edge-navsim-posttraining/vendor'
 if not list(sdk.rglob('trainable_alpamayo2_edge.py')): errors.append('SFT SDK source missing')
 formal=ROOT/'projects/Alpamayo/1214-ga-full-navtrain'
 d=json.loads((formal/'records/results.json').read_text())
 with (ROOT/'results/high_score_summary.csv').open(newline='') as stream: rows=list(csv.reader(stream))
 if rows!=[d['headings'],*d['scores']]: errors.append('Headline CSV disagrees with source receipt')
 if d['status']!='PASS' or d['seed']!=20261122: errors.append('Unexpected headline status or seed')
 names=['ga1','ga2','ga2-ec']; choices={}
 for name in names:
  choice=json.loads((formal/f'records/{name}-selected.json').read_text());choices[name]=choice
  if len(choice['compared'])!=10: errors.append(name+': expected ten epoch records')
  selected=next(row for row in choice['compared'] if row['epoch']==choice['epoch'])
  if any(selected[key]!=choice[key] for key in ['checkpoint_sha256','pdms','epdms']): errors.append(name+': selection mismatch')
  ledger=json.loads((formal/f'records/{name}-benchmarks.json').read_text())
  for benchmark,coverage in [('navhard',5912),('hugsim',436),('alpasim',875),('navsafe',280)]:
   rel=ledger['jobs'][benchmark]['directory'].removeprefix('/mnt/workspace/')+'/accepted.json'
   receipt_path=ROOT/'projects'/rel
   if not receipt_path.is_file():
    errors.append(name+'/'+benchmark+': raw receipt missing');continue
   receipt=json.loads(receipt_path.read_text())
   expected=('PASS',20261122,choice['checkpoint_sha256'],coverage)
   actual=tuple(receipt.get(key) for key in ['status','seed','checkpoint_sha256','coverage'])
   if actual!=expected: errors.append(name+'/'+benchmark+': raw identity or coverage mismatch')
 for before,after in zip(choices['ga2']['compared'],choices['ga2-ec']['compared'],strict=True):
  if (before['epoch'],before['checkpoint_sha256'])!=(after['epoch'],after['checkpoint_sha256']): errors.append('Unpaired EC weights')
 for p in list((formal/'code').glob('*.py'))+list((formal/'inertial').glob('*.py'))+list((ROOT/'tools').glob('*.py')):
  try: ast.parse(p.read_text(),filename=str(p))
  except SyntaxError as error: errors.append(str(p.relative_to(ROOT))+': syntax '+str(error))
 for p in list((formal/'code').glob('*.sh'))+list((formal/'inertial').glob('*.sh')):
  result=subprocess.run(['bash','-n',str(p)],capture_output=True,text=True)
  if result.returncode: errors.append(str(p.relative_to(ROOT))+': shell syntax')
 generated=ROOT/'provenance/GENERATED_FILES.json'
 if generated.exists():
  for row in json.loads(generated.read_text()):
   p=ROOT/row['path']
   if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']: errors.append(row['path']+': generated file hash mismatch')
 code=Counter(Path(row['source_relative']).parts[0] for row in records if Path(row['path']).suffix in {'.py','.sh','.kt','.kts','.java','.js','.ts','.cpp','.c'})
 for project in exporter.TASKS:
  if not code[project]: errors.append(project+': no implementation files')
 result={'status':'PASS' if not errors else 'FAIL','source_files_checked':len(records),'source_bytes':sum(row['bytes'] for row in records),'code_files_by_project':dict(code),'headline_rows':len(d['scores']),'epoch_rows':30,'paired_ec_rows':10,'source_integrity':'PASS' if not errors else 'SEE_ERRORS','credential_pattern_scan':'PASS' if not errors else 'SEE_ERRORS','primary_python_and_shell_syntax':'PASS' if not errors else 'SEE_ERRORS','gpu_training_and_simulation':'NOT_RUN','errors':errors}
 print(json.dumps(result,ensure_ascii=False,indent=2))
 return 1 if errors else 0

if __name__=='__main__': raise SystemExit(main())
