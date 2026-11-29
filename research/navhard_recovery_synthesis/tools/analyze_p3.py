"""Complete-cohort paired session analysis of the fixed, single-seed P3 matched-data pilot."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ARMS=['baseline','nominal_matched_random_GS','recovery_matched_random_GS','recovery_easy_GS','recovery_edge_GS']

def main():
 p=argparse.ArgumentParser();p.add_argument('--scores-root',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 args.output.mkdir(parents=True,exist_ok=False)
 base=ROOT/'operations/label_full_20261124T1830/results/summary.json'
 files={'baseline':base,**{n:args.scores_root/n/'summary.json' for n in ARMS[1:]}}
 data={};keys=None;sessions={};raw=[]
 for arm,path in files.items():
  d=json.loads(path.read_text());assert d['status']=='passed' and not d['failures']
  if arm!='baseline':assert d['coverage_scope']=='dev' and d['complete_scope'] and d['requested_records']==180
  rows=[r for r in d['records'] if r['research_split']=='dev'];assert len(rows)==180
  # The aggregate deliberately omits the 67-candidate raw array; each complete
  # per-item JSON is the authoritative component-level record.
  rows={r['key']:json.loads((path.parent/(r['key']+'.json')).read_text()) for r in rows}
  assert len(rows)==180 and all(r['status']=='passed' and len(r['raw_replay_metrics'])==67 for r in rows.values())
  if keys is None:keys=sorted(rows);sessions={k:rows[k]['parent_session'] for k in keys}
  assert sorted(rows)==keys and all(rows[k]['parent_session']==sessions[k] for k in keys)
  data[arm]=rows
  for key in keys:
   row=rows[key]
   for mode,metrics in [('replay',row['raw_replay_metrics'][64]),('reactive_IDM',row['native_selected_reactive_metrics'])]:
    raw.append(dict(arm=arm,key=key,source_kind=row['source_kind'],session=sessions[key],mode=mode,**metrics))
 columns=list(raw[0]);assert all(set(r)==set(columns) for r in raw)
 with (args.output/'raw_dev_metrics.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(raw)
 table=[];comparisons=[];rng=np.random.default_rng(20261124)
 for kind in ['nominal','recovery']:
  chosen=[k for k in keys if data['baseline'][k]['source_kind']==kind];assert len(chosen)==90
  groups=sorted({sessions[k] for k in chosen})
  draws=rng.integers(len(groups),size=(10000,len(groups)))
  for mode in ['replay','reactive_IDM']:
   values={}
   for arm in ARMS:
    records=data[arm]
    metric_rows=[records[k]['raw_replay_metrics'][64] if mode=='replay' else records[k]['native_selected_reactive_metrics'] for k in chosen]
    names=list(metric_rows[0]);array=np.array([[r[m] for m in names] for r in metric_rows]);assert np.isfinite(array).all()
    values[arm]=array[:,names.index('pdm_score')]
    sess=np.array([values[arm][[sessions[k]==g for k in chosen]].mean() for g in groups])
    entry={'arm':arm,'source_kind':kind,'mode':mode,'scenes':90,'sessions':len(groups),
           'scene_mean':float(values[arm].mean()),'equal_session_mean':float(sess.mean()),
           'component_scene_means':{m:float(array[:,i].mean()) for i,m in enumerate(names)}}
    if mode=='replay':
     entry.update(best_single_candidate_scene_mean=float(np.mean([records[k]['best_single_candidate_score'] for k in chosen])),
                  best_candidate_or_native_blend_scene_mean=float(np.mean([records[k]['best_candidate_or_native_blend_score'] for k in chosen])),
                  available_candidate_selection_gap=float(np.mean([records[k]['best_candidate_or_native_blend_score']-records[k]['native_blend_replay_score'] for k in chosen])),
                  feasible_candidate_count_mean=float(np.mean([records[k]['feasible_native_candidates'] for k in chosen])))
    table.append(entry)
   for left,right in [(a,'baseline') for a in ARMS[1:]]+[('recovery_edge_GS','recovery_matched_random_GS'),('recovery_easy_GS','recovery_matched_random_GS'),('recovery_matched_random_GS','nominal_matched_random_GS')]:
    delta=values[left]-values[right]
    sess=np.array([delta[[sessions[k]==g for k in chosen]].mean() for g in groups])
    boots=sess[draws].mean(axis=1);ci=np.quantile(boots,[.025,.975])
    baseline_mean=float(values[right].mean())
    comparisons.append({'left':left,'right':right,'source_kind':kind,'mode':mode,
                        'scene_mean_delta':float(delta.mean()),'equal_session_mean_delta':float(sess.mean()),
                        'relative_scene_mean_improvement':float(delta.mean()/baseline_mean) if baseline_mean else None,
                        'equal_session_95pct_bootstrap_ci':ci.tolist(),'session_differences':dict(zip(groups,sess.tolist())),
                        'sessions_improved':int((sess>0).sum()),'sessions_worsened':int((sess<0).sum())})
 scope=('Single training seed; 30 matched examples per arm, residual acceleration SMD up to0.482. TRAIN-source session-heldout one-frame v2 component diagnostics, '
        'raw human penalty filter disabled. Session bootstrap is exploratory and does not measure training-seed uncertainty. '
        'No official two-stage NavHard/EPDMS or full closed-loop claim. FPD pretraining included SimScale.')
 report={'status':'complete','scope':scope,'sources':{k:str(v) for k,v in files.items()},'table':table,'comparisons':comparisons,
         'bootstrap_replicates':10000,'bootstrap_unit':'equal-weight original driving session, paired across arms',
         'multiple_comparison_adjustment':False,'test_data_used':False,'training_seeds':1}
 (args.output/'analysis.json').write_text(json.dumps(report,indent=2))
 lines=['# P3 固定单种子匹配数据试点','',scope,'','所有场景均保留；评分采用0–100展示。下表是90个场景等权的描述性均值。下方配对差和区间采用25个原始session等权，二者统计口径不同。','',
        '| 分支 | 正常 replay | 恢复 replay | 正常 reactive | 恢复 reactive |',
        '|---|---:|---:|---:|---:|']
 for arm in ARMS:
  cells=[next(t['scene_mean'] for t in table if t['arm']==arm and t['source_kind']==kind and t['mode']==mode)*100
         for kind,mode in [('nominal','replay'),('recovery','replay'),('nominal','reactive_IDM'),('recovery','reactive_IDM')]]
  lines.append('| '+arm+' | '+' | '.join(f'{v:.3f}' for v in cells)+' |')
 lines+=['','恢复状态reactive IDM的session配对差及95%探索性区间（分）：','']
 for c in comparisons:
  if c['source_kind']=='recovery' and c['mode']=='reactive_IDM':
   lo,hi=c['equal_session_95pct_bootstrap_ci'];lines.append(f"- {c['left']} − {c['right']}: {100*c['equal_session_mean_delta']:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]")
 lines+=['','这些结果不能取代正式多种子与官方评测。组件分数、每条记录及session差值均保留在JSON/CSV中。']
 (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print('\n'.join(lines))

if __name__=='__main__':main()
