#!/usr/bin/env python3
"""Freeze source-isolated 48-scene dev subset for the joint pilot."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent;P=R/'paired_recovery_20261208';B=P/'systematic_recovery_method';O=B/'joint_paired_quality_pilot';src=R/'joint134k_trust45_online/milestones/target_0500/dev_candidates_probe/matched_96/manifest.json'
rows=json.loads(src.read_text())['recovery_dev'][:48];logs={x['source_log'] for x in rows}
if len(rows)!=48 or len(logs)!=48:raise ValueError('dev not one per source log')
real=json.loads((P/'real_replay_safety/manifest_qualified.json').read_text());warm=json.loads((P/'scorer_warm8k/manifest.json').read_text());temp=json.loads((P/'future_frame_scale/index_15shards_verified.json').read_text());ec=json.loads((P/'real_temporal_replay/pairs.json').read_text());matrix=json.loads((B/'recovery_temporal_matrix_scale/manifest.json').read_text());inv=json.loads((B/'paired_quality_expansion/combined_inventory.json').read_text())
excluded={x['source_log'] for x in real['real_dev']}|{x['source_log'] for x in temp['pairs'] if x['split']=='dev'}|{x['source_log'] for x in inv['items'] if x['split']=='pair_dev'}
pools={'real':real['real_train'],'recovery':warm['recovery_train'],'replay':warm['replay_train'],'temporal':[x for x in temp['pairs'] if x['split']=='train'],'real_ec':[x for x in ec['pairs'] if x['split']=='train'],'branch':[x for x in matrix['pairs'] if x['split']=='train']}
overlap={n:len(logs&{x['source_log'] for x in v if x['source_log'] not in excluded}) for n,v in pools.items()}
overlap['paired_actual']=len(logs&{x['source_log'] for x in inv['items'] if x['split']=='pair_train' and any(d<2 for d in x['matching_ade_m'])})
if any(overlap.values()):raise ValueError('train/dev source overlap '+repr(overlap))
for r in rows:
 t=r['token'];root=Path(r['feature_root']);ctx=R/'full_recovery_contexts_v2'/f"round{r['recovery_round']}"/'contexts'/f'{t}.pkl.xz'
 if not ctx.is_file() or not all((root/k/f'{t}.pt').is_file() for k in ('prefix','dense')):raise ValueError('context/features missing '+t)
d=O/'dev48';d.mkdir(exist_ok=False);(d/'manifest.json').write_text(json.dumps({'recovery_dev':rows,'selection':'first 48 of previously frozen 96 source-log-diverse diagnostic, no score filtering'},indent=2)+'\n')
(d/'split_audit.json').write_text(json.dumps({'state':'passed','states':48,'source_logs':48,'overlap':overlap,'source_manifest_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'source_pretraining_exposure':'unknown'},indent=2)+'\n')
print('48 distinct held-out source logs, all gradient pools disjoint')
