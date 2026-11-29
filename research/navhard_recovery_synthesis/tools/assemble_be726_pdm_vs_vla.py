"""Comparison of two executed futures from exactly the same shifted state."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    old=ROOT/'operations/be726_idm_recovery_render_20261126/renders'
    new=ROOT/'operations/be726_chainflow_future_render_20261126/renders'
    old_report=json.loads((old/'summary.json').read_text());new_report=json.loads((new/'summary.json').read_text())
    assert old_report['status']==new_report['status']=='rendered_diagnostic_not_training_qualified'
    oldidx={(r['branch'],r['step']):r for r in old_report['records']};newidx={r['step']:r for r in new_report['records']}
    pdm=json.loads((ROOT/'operations/train_navhard_recovery_bev_20261126/results/be72645dc38f5056/pdm_world.json').read_text())
    vla=json.loads((ROOT/'operations/be726_chainflow_selected_score_20261126/results/selected_world.json').read_text())
    score=json.loads((ROOT/'operations/be726_chainflow_selected_score_20261126/results/summary.json').read_text())
    assert len(pdm)==81 and len(vla)==41 and pdm[40]==vla[0] and not score['custom_gate']
    a.out.mkdir(parents=True,exist_ok=False);writer=cv2.VideoWriter(str(a.out/'pdm_vs_vla.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,(1280,900));assert writer.isOpened()
    origin=np.asarray(pdm[40]['ego_rear_axle_state'][:2]);yaw=pdm[40]['ego_rear_axle_state'][2]
    rotation=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
    def xy(p):
        v=rotation@(np.asarray(p[:2])-origin);return int(640+v[1]*9),int(855-v[0]*9)
    for step in range(20,81,2):
        canvas=np.full((900,1280,3),24,np.uint8)
        paths=[oldidx[('minus_0p5',step)]['path'],oldidx[('minus_0p5',step)]['path'] if step<40 else newidx[step]['path']]
        for j,path in enumerate(paths):
            im=cv2.imread(path);assert im is not None
            canvas[55:415,j*640:(j+1)*640]=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
            title=('PDM | same history' if j==0 else 'ChainFlow | same history') if step<40 else ('PDM | executed future' if j==0 else 'ChainFlow | executed future')
            cv2.putText(canvas,title,(j*640+15,32),cv2.FONT_HERSHEY_SIMPLEX,.68,(235,235,235),2,cv2.LINE_AA)
        cv2.putText(canvas,f'Decision offset -0.5 m  |  t={(step-40)/10:+.1f} s  |  5 Hz',(20,448),cv2.FONT_HERSHEY_SIMPLEX,.62,(220,220,220),2,cv2.LINE_AA)
        cv2.putText(canvas,'TOP-DOWN complete futures shown for inspection; not model input',(20,480),cv2.FONT_HERSHEY_SIMPLEX,.50,(200,200,200),1,cv2.LINE_AA)
        for seq,color in [(pdm[40:],(80,210,90)),(vla,(20,150,255))]:
            pts=np.array([xy(f['ego_rear_axle_state']) for f in seq],np.int32);cv2.polylines(canvas,[pts],False,color,2,cv2.LINE_AA)
            if step>=40:cv2.circle(canvas,xy(seq[step-40]['ego_rear_axle_state']),7,color,-1,cv2.LINE_AA)
        cv2.putText(canvas,'green: PDM   orange: ChainFlow',(20,515),cv2.FONT_HERSHEY_SIMPLEX,.55,(220,220,220),1,cv2.LINE_AA)
        cv2.putText(canvas,'PDM: BEV gate passed  |  ChainFlow: lane-keeping failed  |  visuals unqualified',(20,880),cv2.FONT_HERSHEY_SIMPLEX,.48,(80,150,255),1,cv2.LINE_AA)
        writer.write(canvas)
        if step in (40,60,80):assert cv2.imwrite(str(a.out/f'comparison_step_{step}.jpg'),canvas)
    writer.release();cap=cv2.VideoCapture(str(a.out/'pdm_vs_vla.mp4'));assert cap.isOpened()
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);ok,_=cap.read();cap.release();assert ok and n==31 and abs(fps-5)<.01
    (a.out/'summary.json').write_text(json.dumps({'status':'complete_diagnostic_only','frames':n,'fps':fps,'test_data_used':False,'accepted_for_training':False,
      'scope':'one shifted TRAIN state, same history, privileged PDM vs VLA; lane keeping fails for VLA; known visual defects, not model ranking',
      'video':str(a.out/'pdm_vs_vla.mp4')},indent=2)+'\n')


if __name__=='__main__':main()
