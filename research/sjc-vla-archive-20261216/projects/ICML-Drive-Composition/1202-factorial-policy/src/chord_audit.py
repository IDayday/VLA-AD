"""Quantify the chord-versus-arc discrepancy under within-range pace interventions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze import summarize
ROOT=Path(__file__).resolve().parents[1]
def measure():
    rows=[]
    for p in sorted((ROOT/"results/dlc-qwen-test-20261122/scores").glob("*.jsonl")):
        for line in p.read_text().splitlines():
            r=json.loads(line);plans=r['candidates']
            lengths={name:np.linalg.norm(np.diff(np.vstack([np.zeros(2),np.array(plans[name])[:,:2]]),axis=0),axis=1).sum() for name in ('aa','bb','aab','bba')}
            ends=[]
            for orig,cross in [('aa','aab'),('bb','bba')]:
                delta=np.array(plans[orig])[-1]-np.array(plans[cross])[-1]
                delta[2]=np.arctan2(np.sin(delta[2]),np.cos(delta[2]))
                ends.append((np.linalg.norm(delta[:2]),abs(delta[2])))
            rows.append((r['token'],lengths['aa']-lengths['aab'],lengths['bb']-lengths['bba'],max(x[0] for x in ends),max(x[1] for x in ends)))
    return pd.DataFrame(rows,columns=['token','aab_loss','bba_loss','xy_err','yaw_err']).set_index('token').sort_index()
def main():
    frame=measure();assert frame.xy_err.max()<1e-8
    out={'n':len(frame),'max_xy_error_m':frame.xy_err.max(),'max_heading_error_rad':frame.yaw_err.max(),'heading_diff_over_1e-8':int((frame.yaw_err>1e-8).sum())}
    for col in ['aab_loss','bba_loss']:
        out[col]={k:float(x) for k,x in frame[col].quantile([.5,.95,.99,1]).items()}
    support=(frame.aab_loss<=.05)&(frame.bba_loss<=.05)
    p0=ROOT/"results/v2/dlc-qwen-test-20261122";p1=ROOT/"results/v2/dlc-qwen-pace-20261122"
    def v(name,folder):return pd.read_csv(folder/(name+'.csv.gz'),dtype={'token':str}).set_index('token').loc[frame.index]
    aa,bb,aab,bba=v('aa',p0),v('bb',p0),v('aab',p1),v('bba',p1)
    t=aa.sort_values(['log_name','start_time']);prev=support.loc[t.index].groupby(t.log_name).shift(1)
    good=support & ~(t.two_frame_extended_comfort.notna() & (prev==False)).loc[frame.index]
    effects=pd.DataFrame(dict(pace_A=aab.score-aa.score,pace_B=bb.score-bba.score))
    groups=aa.log_name.str.replace(r"_\d+_\d+$","",regex=True)
    out.update(own_under_5cm=int(support.sum()),with_predecessor_under_5cm=int(good.sum()),full=summarize(effects,groups),
               restricted=summarize(effects[good],groups[good]))
    (ROOT/"results/chord-audit.json").write_text(json.dumps(out,indent=2));print(out)
if __name__=="__main__":main()
