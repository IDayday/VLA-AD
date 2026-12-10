#!/usr/bin/env python3
"""Freeze a source-log-isolated train subset for scorer-to-new-G adaptation."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent;P=R/'paired_recovery_20261208';B=P/'systematic_recovery_method';J=B/'joint_paired_quality_pilot';D=J/'dev48';O=J/'fixed_g_scorer_bank'
warm=json.loads((P/'scorer_warm8k/manifest.json').read_text());real=json.loads((P/'real_replay_safety/manifest_qualified.json').read_text());temporal=json.loads((P/'future_frame_scale/index_15shards_verified.json').read_text());pairs=json.loads((B/'paired_quality_expansion/combined_inventory.json').read_text());dev=json.loads((D/'manifest.json').read_text())['recovery_dev']
excluded={r['source_log'] for r in real['real_dev']}|{r['source_log'] for r in temporal['pairs'] if r['split']=='dev'}|{r['source_log'] for r in pairs['items'] if r['split']=='pair_dev'}|{r['source_log'] for r in dev}
eligible=[]
for row in warm['recovery_train']:
 t=row['token'];root=Path(row['feature_root']);ctx=R/'full_recovery_contexts_v2'/f"round{row['recovery_round']}"/'contexts'/f'{t}.pkl.xz'
 if row['source_log'] not in excluded and ctx.is_file() and all((root/k/f'{t}.pt').is_file() for k in ('prefix','dense')):eligible.append(row)
eligible.sort(key=lambda r:hashlib.sha256(('fixedG-scorer-v1:'+r['token']).encode()).digest());chosen=[];logs=set()
for row in eligible:
 if row['source_log'] not in logs:chosen.append(row);logs.add(row['source_log'])
 if len(chosen)==256:break
if len(chosen)!=256 or logs&excluded:raise ValueError('insufficient isolated source logs')
O.mkdir(exist_ok=False);out={'recovery_train':chosen,'recovery_dev':[],'navhard_used_in_training':False,'selection':'hash-order, one sample per source log, no candidate score selection'}
(O/'manifest.json').write_text(json.dumps(out,indent=2)+'\n');(O/'selection_audit.json').write_text(json.dumps({'state':'passed','states':len(chosen),'source_logs':len(logs),'excluded_dev_logs':len(excluded),'uses_navhard_test_data':False,'source_model_pretraining_exposure':'unknown'},indent=2)+'\n');print('selected 256 source-isolated recovery train states')
