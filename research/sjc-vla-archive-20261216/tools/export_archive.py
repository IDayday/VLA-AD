#!/usr/bin/env python3
"""Export a bounded, credential-screened research snapshot without changing sources."""
import argparse
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from concurrent.futures import ThreadPoolExecutor

SOURCE = Path('/mnt/data_and_weight/WM_Group/sjc_workspace')
FAST_COLLECT = False
TASKS = {
 'Alpamayo': ['1214-ga-full-navtrain','1214-batch2-edge-navsim-drivor','1213-batch1-edge-navsim-drivor','1210-edge-navsim-llm-only','1127-batch4-edge-navsim-posttraining','1126-navsim-adaptation','1126-edge-single-85','1121-first-baselines','1208-alpagym-team-rl','1209-alpagym-async-grpo','1213-simscale-super-labeling','1214-navsafe-eight-fast'],
 'LoopVLA': ['1207-batch1-loop-adaptation','1207-batch2-super-navsim-labeling'],
 'TRACE': ['1210-batch1-pufferdrive_teacher','1215-worldengine','1215-worldengine-throughput','1215-navsim_trajectories'],
 'WM_data_synthesis': ['1211-batch1-edge_six_view_synthesis','1212-batch2-navsafe_video_synthesis'],
 'Qwen-Drive': ['1125-qwen_drive_integration','1126-batch1-baseline','1127-batch2-rl-v1-text-correction','1128-batch3-rl-representation-analysis','1128-batch4-rl-representation-intervention'],
 'ReCogDrive': ['1102-repair_framework_consolidation_batch13','1106-il_v2_core_ablations_batch16','1110-posttrained_base_repair_workflow_batch19','1113-minimal_repair_workflow_cost_batch21','1115-cold_start_posttraining_comparison_batch22','1119-il_v2_repair_clustering_batch23','1028-drivor_batch1','1027-representation_research_briefing','1119-appendix_d_visual_evidence'],
 'ICML2027-Research': ['1130-idea-pilot','1201-submission-study','1201-blind-review'],
 'ICML-Drive-Composition': ['1202-factorial-policy','1202-il-retiming'],
 'ICML-2027-candidate3': ['1202-vla-action-head','1202-vla-benchmark-survey'],
 'ICML-2027-candidate4': ['1202-vla-action-head','1207-ranked-head-selection','1207-shared-generator-scorers','1207-simscale-ranked-pair','1210-navsafe-271011'],
 'FrameMate': [],
}
EXTRA_TREES = [
 'Alpamayo/1127-batch4-edge-navsim-posttraining/vendor/alpamayo-recipes-622f9d23ff9e4961ba8c6aac71367776cdf6b016',
 'Alpamayo/1127-batch4-edge-navsim-posttraining/vendor/alpamayo2-edge-02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e',
 'ReCogDrive/1028-drivor_batch1/upstream/DrivoR',
 'ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2',
 'ReCogDrive/1102-navsim_v2_epdms_evaluation/code',
 'FrameMate/app','FrameMate/model-backend','FrameMate/gradle','FrameMate/tests','FrameMate/doc',
 'compute-pool/poollib',
 'Alpamayo/1126-edge-single-85/checkpoints/v023-stock-rig-motion/policy',
]
EXTRA_FILES = [
 'ICML2027-Research/1201-blind-review/delivery/manuscript.pdf',
 'ICML-Drive-Composition/1202-factorial-policy/delivery/manuscript.pdf',
 'ICML-2027-candidate3/1202-vla-action-head/delivery/submission-h1/manuscript.pdf',
 'ICML-2027-candidate4/1202-vla-action-head/delivery/ab-closed-human-reading-final-dec06/manuscript.pdf',
]
SKIP_DIRS = set('work runs logs log cache caches data datasets weights checkpoints checkpoint env envs venv vendor upstream node_modules build dist target artifacts output outputs runtime pools resources credentials predictions rollouts episodes metric_cache metric_cache_v2 metric_cache_train metric_cache_navhard_v2 inputs reviews review tmp versions backups backup preview frames images videos assets_blob installation extra utilization telemetry quota monitoring'.split())
TASK_SUBDIRS = set('code src scripts configs config notes research results records report paper deploy benchmarks inertial code-fast eval-pipeline tools tests patches adapters source tuning checks manifests'.split())
TEXT_EXT = {'.py','.sh','.bash','.yaml','.yml','.toml','.ini','.cfg','.json','.jsonl','.csv','.tsv','.md','.rst','.tex','.bib','.html','.htm','.css','.js','.ts','.tsx','.kt','.kts','.java','.xml','.proto','.c','.cc','.cpp','.h','.hpp','.cu','.cuh','.cmake','.gradle','.properties','.patch','.diff','.sql'}
SPECIAL = {'LICENSE','LICENSE.txt','LICENSE.md','NOTICE','NOTICE.txt','COPYING','Makefile','CMakeLists.txt','Dockerfile','gradlew','gradlew.bat'}
SENSITIVE_NAMES = {'auth.json','credentials.json','credential.json','token.json','token.txt','access_token','secrets.json','signing.properties','local.properties','authorized_keys','id_rsa','id_ed25519'}
PATTERNS = [
 ('github_token',re.compile(r'\bgh[pousr]_[A-Za-z0-9]{20,}\b')),
 ('github_fine_grained_token',re.compile(r'\bgithub_pat_[A-Za-z0-9_]{30,}\b')),
 ('huggingface_token',re.compile(r'\bhf_[A-Za-z0-9]{25,}\b')),
 ('cloud_access_key',re.compile(r'\b(?:LTAI[A-Za-z0-9]{12,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b')),
 ('openai_key',re.compile(r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}\b')),
 ('nvidia_key',re.compile(r'\bnvapi-[A-Za-z0-9_-]{20,}\b')),
 ('jwt',re.compile(r'\beyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\b')),
 ('bearer_token',re.compile(r'(?i)\bBearer\s+[A-Za-z0-9._-]{28,}')),
 ('credential_url',re.compile(r'https?://[^\s/:\'"<>]+:[^\s@\'"<>]+@[^\s\'"<>]+')),
 ('notification_topic',re.compile(r'https?://(?:ntfy\.sh|ntfy\.[^/\s]+)/[^\s\'"<>]+')),
]
LITERAL = re.compile(r'''(?im)(\b(?:(?:[a-z0-9]+_)*(?:api_key|apikey|access_key_secret|secret_access_key|oauth_token|hf_token|github_token|access_token|password|passwd)|AccessKeyId|AccessKeySecret|SecurityToken|RegistryPassword|AuthToken)\b["']?\s*[:=]\s*)(["'])([^\r\n"']{8,})\2''')
PLACEHOLDER = re.compile(r'(?i)(?:redacted|example|placeholder|your[_ -]|replace|dummy|test[_ -]|changeme|xxxx|<|\$|os\.environ|process\.env)')

def digest(data):
 return hashlib.sha256(data).hexdigest()

def write_json(path, data):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def sanitize(data):
 try: text=data.decode('utf-8')
 except UnicodeDecodeError: return data,{}
 changes=Counter()
 if re.search(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',text):
  return None,{'private_key_file_excluded':1}
 for name,pattern in PATTERNS:
  def replace(match):
   if 'REDACTED' in match.group(): return match.group()
   changes[name]+=1
   return 'REDACTED_SECRET' if name!='notification_topic' else 'https://ntfy.sh/REDACTED_TOPIC'
  text=pattern.sub(replace,text)
 def replace_literal(match):
  # Upstream Ray defines an environment-variable NAME here, not a password.
  # The same identifier is explained in its docstring. Preserve that public API.
  if re.match(r'(?i)^env_var_master_node_password\b',match[1]): return match.group()
  if PLACEHOLDER.search(match[3]): return match.group()
  changes['credential_literal']+=1
  return match[1]+match[2]+'REDACTED_SECRET'+match[2]
 text=LITERAL.sub(replace_literal,text)
 return text.encode('utf-8'),dict(changes)

def collect():
 found={}
 excluded=Counter()
 skipped=[]
 def add(path,report=False,force=False):
  rel=path.relative_to(SOURCE).as_posix()
  if rel in found: return
  name=path.name
  if name.startswith('.') or name.lower() in SENSITIVE_NAMES:
   excluded['private_or_local_filename']+=1; return
  suffix=path.suffix.lower()
  if re.fullmatch(r'(?:[0-9a-f]{16,64}|\d{5,})',path.stem):
   excluded['per_scene_or_numbered_record']+=1; return
  binary=force and suffix=='.pdf'
  image=(report or rel.startswith('FrameMate/app/src/main/res/')) and suffix in {'.png','.jpg','.jpeg','.svg','.webp','.ico'}
  wrapper=rel=='FrameMate/gradle/wrapper/gradle-wrapper.jar'
  allowed=suffix in TEXT_EXT or name in SPECIAL or name.upper().startswith(('LICENSE','COPYING','NOTICE')) or name.startswith(('requirements','constraints')) and suffix=='.txt' or binary or image or wrapper
  if not allowed:
   excluded['non_source_or_large_asset_type']+=1; return
  if FAST_COLLECT:
   found[rel]={'source':str(path),'bytes':0,'project':rel.split('/')[0]}
   return
  try:
   if path.is_symlink():
    resolved=path.resolve(strict=True)
    if not resolved.is_relative_to(SOURCE):
     excluded['external_symlink']+=1; return
   if not path.is_file(): return
   size=path.stat().st_size
  except OSError:
   excluded['unreadable_or_broken_link']+=1; return
  limit=12*1024**2 if suffix in {'.html','.htm','.pdf'} else 3*1024**2
  if size>limit:
   excluded['size_limit']+=1
   skipped.append({'path':rel,'bytes':size,'reason':'size_limit'})
   return
  found[rel]={'source':str(path),'bytes':size,'project':rel.split('/')[0]}
 def walk(root,report=False,upstream=False):
  if not root.is_dir():
   excluded['missing_optional_tree']+=1; return
  evidence=root.name in {'results','records','checks','manifests'} and not upstream
  for current,dirs,files in os.walk(root,followlinks=False):
   depth=len(Path(current).relative_to(root).parts)
   kept=[]
   for name in sorted(dirs):
    p=Path(current)/name
    is_pruned=name in SKIP_DIRS and not (upstream and name=='data')
    raw_evidence=evidence and name in {'simulation','scenes','scenarios','observations','per_scene','per-scene','per_episode','per-episode','scores_by_scene','details','raw'}
    if name.startswith('.') or is_pruned or raw_evidence or name.startswith(('checkpoint-','metric_cache','__pycache__')) or re.fullmatch(r'[0-9a-f]{16,64}',name) or (not FAST_COLLECT and p.is_symlink()) or depth>=(14 if upstream else 2 if evidence else 6):
     excluded['pruned_directory']+=1
    else: kept.append(name)
   dirs[:]=kept
   if len(files)>1000 and not upstream:
    files=[name for name in files if re.match(r'(?i)^(?:summary|aggregate|acceptance|accepted|final|results|metrics|overview|manifest|coverage)(?:[_.-]|$)',name) or Path(name).suffix in {'.py','.sh','.md','.yaml','.yml'}]
    excluded['large_per_scene_directory']+=1
   for name in sorted(files): add(Path(current)/name,report)
 def task_tree(root,level=0):
  if not root.is_dir():
   excluded['missing_optional_task']+=1; return
  for p in sorted(root.iterdir()):
   if p.is_file(): add(p)
   elif p.is_dir() and not p.is_symlink():
    if p.name in TASK_SUBDIRS: walk(p)
    elif level<3 and re.match(r'^(?:stage\d|phase\d|extension|loss|formal)',p.name): task_tree(p,level+1)
    else: excluded['task_non_source_tree']+=1
 for project,tasks in TASKS.items():
  root=SOURCE/project
  for p in sorted(root.iterdir()):
   if p.is_file(): add(p)
  for name in ['doc/研究导航.md','研究导航.md']:
   p=root/name
   if p.is_file(): add(p)
  for task in tasks:
   print(json.dumps({'collecting':project+'/'+task}),file=__import__('sys').stderr,flush=True)
   task_tree(root/task)
  reports=root/'doc/work-output'
  if reports.is_dir():
   prefixes={x[:4] for x in tasks}
   for p in sorted(reports.iterdir()):
    if p.name[:4] in prefixes or project in {'LoopVLA','TRACE','WM_data_synthesis','FrameMate'}:
     if p.is_dir(): walk(p,True)
     elif p.is_file(): add(p,True)
 for rel in EXTRA_TREES: walk(SOURCE/rel,upstream='/vendor/' in rel or '/upstream/' in rel)
 for rel in EXTRA_FILES:
  p=SOURCE/rel
  if p.is_file(): add(p,force=True)
  else: skipped.append({'path':rel,'reason':'missing_optional_paper'})
 # Include the small raw receipts supporting the headline table and epoch curves.
 primary=SOURCE/'Alpamayo/1214-ga-full-navtrain'
 def source_path(value):
  if value.startswith('/mnt/workspace/'):
   return SOURCE/value.removeprefix('/mnt/workspace/')
  if value.startswith(str(SOURCE)+'/'): return Path(value)
  return None
 for variant in ['ga1','ga2','ga2-ec']:
  selection=json.loads((primary/f'records/{variant}-selected.json').read_text())
  for row in selection['compared']:
   for value in [row['navtest_receipt'],row['checkpoint']+'/accepted.json']:
    p=source_path(value)
    if p and p.is_file(): add(p)
  ledger=json.loads((primary/f'records/{variant}-benchmarks.json').read_text())
  for item in ledger['jobs'].values():
   p=source_path(item['directory']+'/accepted.json')
   if p and p.is_file(): add(p)
 for group in ['g2','g2v2']:
  p=primary/f'runs/formal-{group}/initialization.json'
  if p.is_file(): add(p)
 import csv
 scorecard=SOURCE/'Alpamayo/1214-batch2-edge-navsim-drivor/records/benchmark-scorecard-20261122.csv'
 if scorecard.is_file():
  for row in csv.DictReader(scorecard.open(encoding='utf-8-sig')):
   if row.get('model') not in ['原始 Alpamayo 2 Edge','新版 nCoC']: continue
   for key,value in row.items():
    if key.endswith('receipt') and value:
     p=source_path(value)
     if p and p.is_file(): add(p)
 baseline_safe=SOURCE/'Alpamayo/1214-navsafe-eight-fast/records/results.json'
 if baseline_safe.is_file():
  data=json.loads(baseline_safe.read_text())
  for key in ['edge','ncoc-e7']:
   p=source_path(data['models'][key]['receipt'])
   if p and p.is_file(): add(p)
 return found,excluded,skipped

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--destination',type=Path,required=True)
 parser.add_argument('--inventory-only',action='store_true')
 args=parser.parse_args()
 inventory,excluded,skipped=collect()
 totals=defaultdict(lambda:{'files':0,'bytes':0,'python':0})
 for rel,row in inventory.items():
  d=totals[row['project']]
  d['files']+=1; d['bytes']+=row['bytes']; d['python']+=rel.endswith('.py')
 report={'source_root':str(SOURCE),'projects':dict(totals),'selected_files':len(inventory),'selected_bytes':sum(x['bytes'] for x in inventory.values()),'excluded_counts':dict(excluded),'notable_exclusions':skipped}
 if args.inventory_only:
  print(json.dumps(report,ensure_ascii=False,indent=2)); return
 destination=args.destination.resolve()
 if (destination/'provenance/FILES.jsonl').exists():
  raise SystemExit('Archive already exists; refusing to overwrite a completed export')
 records=[]; transformations=[]; changed=[]
 def export_one(item):
  rel,row=item
  source=Path(row['source']); before=source.stat()
  data=source.read_bytes(); after=source.stat()
  unstable=(before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns)
  exported,redactions=sanitize(data)
  if exported is None:
   return None,None,rel if unstable else None
  outrel='projects/'+rel
  if source.name=='AGENTS.md': outrel=str(Path(outrel).with_name('SOURCE_GUIDELINES.md'))
  output=destination/outrel
  output.parent.mkdir(parents=True,exist_ok=True)
  output.write_bytes(exported)
  output.chmod(0o755 if before.st_mode&stat.S_IXUSR and output.suffix=='.sh' or source.name=='gradlew' else 0o644)
  record={'path':outrel,'source_relative':rel,'source_sha256':digest(data),'sha256':digest(exported),'bytes':len(exported),'source_mtime_utc':dt.datetime.fromtimestamp(after.st_mtime,dt.timezone.utc).isoformat()}
  if source.is_symlink(): record['materialized_symlink']=str(source.readlink())
  if redactions:
   record['redactions']=redactions
  return record,{'path':outrel,'redactions':redactions} if redactions else None,rel if unstable else None
 with ThreadPoolExecutor(max_workers=12) as executor:
  for index,(record,transformation,unstable) in enumerate(executor.map(export_one,sorted(inventory.items())),1):
   if unstable: changed.append(unstable)
   if record is None: excluded['private_key_file_excluded']+=1
   else: records.append(record)
   if transformation: transformations.append(transformation)
   if index%500==0: print(json.dumps({'exported':index,'total':len(inventory)}),flush=True)
 if changed:
  write_json(destination/'provenance/CHANGED_DURING_EXPORT.json',changed)
  raise SystemExit('Source changed while being read; inspect changed-file report')
 (destination/'provenance').mkdir(exist_ok=True)
 (destination/'provenance/FILES.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records))
 report.update(exported_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),exported_files=len(records),exported_bytes=sum(x['bytes'] for x in records),excluded_counts=dict(excluded))
 write_json(destination/'provenance/EXPORT_SUMMARY.json',report)
 write_json(destination/'provenance/REDACTIONS.json',transformations)
 write_json(destination/'provenance/SELECTION.json',{'tasks':TASKS,'extra_source_trees':EXTRA_TREES,'selected_papers':EXTRA_FILES,'pruned_directory_names':sorted(SKIP_DIRS),'original_source_root':str(SOURCE)})
 print(json.dumps({'exported_files':len(records),'bytes':sum(x['bytes'] for x in records),'redacted_files':len(transformations),'destination':str(destination)},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
