"""Plot raw VLA/teacher world paths in the physical takeover frame."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);args=p.parse_args();root=args.run_root.resolve()
d=json.loads((root/'physics/summary.json').read_text());teacher=json.loads(Path(d['teacher_summary']).read_text());tw=json.loads(Path(teacher['teacher_path']).with_name('teacher_world.json').read_text());selected=json.loads((root/'physics'/f"candidate_{d['selected_index']:02d}_world.json").read_text());origin=np.array(selected[0]['ego_rear_axle_state'][:3]);c,s=np.cos(origin[2]),np.sin(origin[2]);rot=np.array([[c,-s],[s,c]])
def local(sequence):return (np.array([f['ego_rear_axle_state'][:2] for f in sequence])-origin[:2])@rot
fig,ax=plt.subplots(figsize=(11,4));seen=set()
qualified=sum(r.get('components_valid_for_declared_protocol',r.get('physical_component_metric_scope_valid',r['signal_assumption_passed'])) for r in d['records'])
unknown=64-qualified
for i in range(64):
 valid=d['records'][i].get('components_valid_for_declared_protocol',d['records'][i].get('physical_component_metric_scope_valid',d['records'][i]['signal_assumption_passed']));label=f'{qualified} declared-protocol-qualified VLA candidates' if valid else f'{unknown} candidates outside declared world scope';q=local(json.loads((root/'physics'/f'candidate_{i:02d}_world.json').read_text()));ax.plot(q[:,0],q[:,1],color='#526b8a' if valid else '#b8bcc4',alpha=.7 if valid else .25,lw=1.1 if valid else .8,label=label if label not in seen else None);seen.add(label)
selected_scope=d.get('selected_declared_protocol_components_valid',d['records'][d['selected_index']]['signal_assumption_passed'])
for seq,col,label in [(selected,'#bc3538','Native-selected ('+('qualified declared protocol' if selected_scope else 'world scope unknown')+')'),(tw,'#16805c','Saved physically checked recovery target')]:
 q=local(seq);ax.plot(q[:,0],q[:,1],color=col,lw=2.5,label=label)
actor_details=[]
for token,col,label in [('53a752aadba255ec','#28578e','Leading minibus'),('19823f3e6998544a','#9c6a22','Following vehicle')]:
 arr=[]
 for f in selected:
  a=next((a for a in f['actors'] if a['track_token']==token),None)
  if a:arr.append(a['center_xy_heading'][:2])
 if arr:
  q=(np.asarray(arr)-origin[:2])@rot;ax.plot(q[:,0],q[:,1],'--',color=col,lw=1.6,label=label+' (selected world)')
 a=next(a for a in selected[0]['actors'] if a['track_token']==token);x,y,yaw=a['center_xy_heading'];length,width,_=a['length_width_height'];corners=np.array([[length/2,width/2],[length/2,-width/2],[-length/2,-width/2],[-length/2,width/2]]);r=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]);corners=(corners@r.T+np.array([x,y])-origin[:2])@rot;ax.add_patch(Polygon(corners,fill=False,edgecolor=col,lw=1.8));actor_details.append({'actor':token,'label':label,'initial_heading_cos_vs_ego':float(np.cos(yaw-origin[2]))})
ax.scatter([0],[0],c='black',s=30,label='Takeover ego');ax.set(xlabel='Forward from physical takeover frame (m)',ylabel='Left (m)',title=f"AA5 t={selected[0]['step']/10:g}s: {qualified}/64 declared-protocol-qualified, {unknown} unknown",xlim=(-35,42),ylim=(-4,7));ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.2);ax.legend(fontsize=7.5,loc='upper left',bbox_to_anchor=(1.01,1));reference_note='Native normalization valid under declared source-status pseudo-world.' if d.get('native_normalized_metric_scope_valid',False) else 'Native normalization scope unqualified.';fig.text(.5,.07,reference_note+' No complete physical-truth, image-quality/training or official EPDMS claim.',ha='center',fontsize=7.5);fig.tight_layout(rect=[0,.10,1,1]);fig.savefig(root/'candidate_coverage_diagnostic.png',dpi=160);plt.close(fig)
(root/'candidate_coverage_plot_sources.json').write_text(json.dumps({'diagnosis':str(root/'physics/summary.json'),'teacher_world':str(Path(teacher['teacher_path']).with_name('teacher_world.json')),'world_trajectories':str(root/'physics/candidate_XX_world.json'),'coordinate_system':'physical current rear-axle XY and heading; forward/left','actors':actor_details,'accepted_for_training':False},indent=2)+'\n');print(root/'candidate_coverage_diagnostic.png')
