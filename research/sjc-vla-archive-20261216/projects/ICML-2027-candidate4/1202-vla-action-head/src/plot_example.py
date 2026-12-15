"""Visualize one provenance-checked TRAIN comparison with its measured scores."""
from pathlib import Path
import json
import os
import hashlib

ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    d=json.loads((ROOT/'records/train-illustration.json').read_text());colors=['#087861','#c15a2d'];poses=np.array(d['poses']);fig=plt.figure(figsize=(10.2,3.65));grid=fig.add_gridspec(2,3,width_ratios=[1.25,.72,1.25],height_ratios=[1.07,.61],wspace=.23,hspace=.10,left=.025,right=.975,top=.83,bottom=.10)
    for i,scene in enumerate(d['scenes']):
        col=2*i;src=Path(scene['image']);assert hashlib.sha256(src.read_bytes()).hexdigest()==scene['image_sha256']
        with Image.open(src) as im:
            im=im.convert('RGB');im.thumbnail((760,480));arr=np.asarray(im)
        canvas=fig.add_subplot(grid[0,col]);canvas.imshow(arr);canvas.set_axis_off();canvas.set_title(f'Scene {i+1}   ·   {scene["speed_mps"]:.1f} m/s',fontsize=12,color='#193d31',pad=5)
        bars=fig.add_subplot(grid[1,col]);v=np.array(scene['v1'])*100;bars.barh([1,0],v,color=colors,height=.4);bars.set_yticks([1,0],['A','B'],fontsize=10);bars.set_xlim(0,105);bars.set_xticks([0,50,100]);bars.tick_params(length=0,labelsize=8);bars.spines[['top','left','right']].set_visible(False);bars.spines['bottom'].set_color('#b4bdb8');bars.set_xlabel('Independently simulated PDMS',fontsize=9)
        for idx,val in enumerate(v):bars.text(max(1,val-2) if val>15 else val+2,1-idx,f'{val:.1f}',ha='right' if val>15 else 'left',va='center',color='white' if val>15 else '#202020',fontsize=9,weight='bold')
    ax=fig.add_subplot(grid[:,1]);ax.set_title('Same two actions',fontsize=12,color='#193d31',pad=5)
    for i,curve in enumerate(poses):
        xy=np.vstack((np.zeros((1,2)),curve[:,:2]));ax.plot(-xy[:,1],xy[:,0],'.-',ms=4,lw=1.8,color=colors[i],label=chr(65+i))
    ax.scatter([0],[0],s=24,color='#172924',zorder=8);ax.set_ylabel('Forward (m)',fontsize=9);ax.set_xlabel('Right (m)',fontsize=9);ax.set_xlim(*sorted((-max(2.,float(abs(poses[:,:,1]).max()+.8)),max(2.,float(abs(poses[:,:,1]).max()+.8)))));ax.set_ylim(-1,max(3.,poses[:,:,0].max()*1.10));ax.grid(alpha=.15);ax.tick_params(length=0,labelsize=8);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,ncol=2,fontsize=8,loc='upper left')
    out=ROOT.parent/'doc/work-output/1202-vla-action-head';paper=ROOT/'paper/figures';paper.mkdir(parents=True,exist_ok=True);fig.savefig(out/'matched-example.jpg',dpi=150,bbox_inches='tight');fig.savefig(paper/'matched-example.pdf',dpi=160,bbox_inches='tight',metadata={'Creator':'Matplotlib'});plt.close(fig)

if __name__=='__main__':main()
