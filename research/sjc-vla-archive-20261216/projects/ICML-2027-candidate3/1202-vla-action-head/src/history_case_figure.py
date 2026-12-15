"""Show a real TRAIN request where the learned spatial ranking and reconstructed plan choose different actions."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from agentinput_credit import INPUT
from credit_inertia import Tracker,FEATURES
from credit_inertia_agentinput import model_inputs,tracker_state
from credit_inertia_agentinput_export import requests,load_request
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from spatial_vlm import camera_pixels
from tracking_geometry import activate_runtime

os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
sys.path.append('/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=INPUT/'TRAIN-audit';activate_runtime('v2.2',ROOT/'cache/figure-history-runtime')
    with np.load(root/'current/menu.npz') as z:tok=z['token'];ids=z['ids'];q=z['base'].astype(float)
    raw=root/'strict-ec/menu-ec.npz'
    with np.load(raw) as z:
        np.testing.assert_array_equal(tok,z['token']);np.testing.assert_array_equal(ids,z['ids']);c=z['ec'];ref=z['previous_action_id']
    base=q.argmax(1);hold=(q+.005*np.log(.01+.99*c)).argmax(1)
    can=np.flatnonzero((base!=hold)&(ref>=0));engine=Tracker();source=requests('TRAIN-audit');samples=[]
    for ix in can:
        if c[ix,base[ix]] or not c[ix,hold[ix]]:raise ValueError('Expected a genuine crossing of the compatibility boundary')
        agent,_=load_request(source[ix]);now,previous,states=model_inputs(agent)
        left=engine.run(tracker_state(states[-2],prior=True),engine.vocabulary[ref[ix]:ref[ix]+1])[0]
        pairids=ids[ix,[base[ix],hold[ix]]];right=engine.run(tracker_state(states[-1]),engine.vocabulary[pairids])
        e=engine.comfort_matrix(left[None],right,5)[0];np.testing.assert_array_equal(e,[False,True])
        xy=right[:,5::5,:2]-states[-1,:2];xy=torch.as_tensor(xy[None],dtype=torch.float32)
        pixel,vis,_=camera_pixels(xy,torch.as_tensor(now.calibration[None]))
        u=int((vis[0,0]&vis[0,1]).sum())
        if u<3:continue
        discrepancy=float(np.linalg.norm(right[0,5::5,:2]-right[1,5::5,:2],axis=1).mean())
        samples.append((discrepancy,ix,u,now,left,right,pixel[0].numpy(),vis[0].numpy()))
    if not samples:raise ValueError('No qualifying visible TRAIN example')
    samples.sort(key=lambda v:(v[0],tok[v[1]]));d,i,visible,now,old,cur,pixels,mask=samples[len(samples)//2]
    t=np.arange(36,dtype=float)*.1
    past=engine.comfort.extract_features(old[None,5:],t);actual=engine.comfort.extract_features(cur[:,:-5],t)
    vals={k:engine.comfort.calculate_rms(actual[k]-past[k]) for k in FEATURES}
    ratio={k:v/getattr(engine.comfort,k+'_threshold') for k,v in vals.items()}
    field=max(FEATURES,key=lambda k:ratio[k][0])
    desc={'acceleration':('Acceleration magnitude','m/s²'),'jerk':('Rate of change of |a|','m/s³'),'yaw_rate':('Yaw rate','rad/s'),'yaw_accel':('Yaw acceleration','rad/s²')}
    plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(9.1,4.05));gs=fig.add_gridspec(2,2,width_ratios=[1.35,1],height_ratios=[1,1],wspace=.30,hspace=.74)
    imax=fig.add_subplot(gs[:,0]);plan=fig.add_subplot(gs[0,1]);series=fig.add_subplot(gs[1,1])
    imax.imshow(now.rgb);imax.set_axis_off();imax.set_title('Current forward camera',loc='left',fontweight='bold',fontsize=10)
    colors=['#e26b2c','#007e70'];marks=['x','o'];labels=['Current score alone','Previous-VLA reference']
    for k in range(2):
        xy=pixels[k,mask[k]]
        imax.plot(xy[:,0],xy[:,1],c='white',lw=3.7,zorder=2)
        imax.plot(xy[:,0],xy[:,1],c=colors[k],lw=1.7,marker=marks[k],ms=4,zorder=k+3)
        plan.plot(cur[k,:,0],cur[k,:,1],c=colors[k],lw=1.6,marker=marks[k],markevery=5,ms=3)
        series.plot(t,actual[field][k],c=colors[k],lw=1.65)
    plan.plot(old[5:,0],old[5:,1],c='#424a56',ls='--',lw=1.25)
    series.plot(t,past[field][0],c='#424a56',ls='--',lw=1.25)
    plan.set(title='Tracked motion',xlabel='Forward (m)',ylabel='Lateral (m)');plan.grid(alpha=.23)
    series.set(title=desc[field][0]+' on the shared horizon',xlabel='Time after current request (s)',ylabel=desc[field][1]);series.grid(alpha=.23)
    handles=[plt.Line2D([],[],color=co,lw=1.7,marker=m,ms=4,label=la) for co,m,la in zip(colors,marks,labels)]
    handles.append(plt.Line2D([],[],color='#424a56',ls='--',label='Previously reconstructed plan'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.0),ncol=3,frameon=False,fontsize=8.1)
    fig.subplots_adjust(left=.025,right=.982,top=.9,bottom=.22)
    out=ROOT/'results/figures';fig.savefig(out/'previous-plan-case.pdf');fig.savefig(out/'previous-plan-case.png',dpi=170);plt.close(fig)
    atomic_json(out/'previous-plan-case.json',{'status':'PASS','TRAIN_request_token':str(tok[i]),'cached_menu':sha(root/'current/menu.npz'),'strict_prior':sha(raw),
      'source_count':len(tok),'reselected':len(can),'visible_eligible':len(samples),'selection':'Median mean tracked separation among changed TRAIN-audit choices with three shared visible points.',
      'mean_tracked_separation_m':d,'shared_visible_points':visible,'shown_current_ids':ids[i,[base[i],hold[i]]].tolist(),'previous_id':int(ref[i]),
      'current_unpenalized_score':q[i,[base[i],hold[i]]].tolist(),'compatibility':[False,True],'largest_failed_RMS_channel':field,
      'rms_to_threshold':{k:v.tolist() for k,v in ratio.items()}})
    print(tok[i],len(samples),d,field,flush=True)


if __name__=='__main__':main()
