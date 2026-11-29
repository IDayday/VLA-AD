"""Create a labelled qualitative 5 Hz comparison from verified render records."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'operations/pdm_native_same_snapshot_20261126/results'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--renders',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    summary=json.loads((args.renders/'summary.json').read_text())
    assert summary['status']=='rendered_diagnostic_not_training_qualified' and summary['render_hz']==5
    index={(r['branch'],r['step']):r for r in summary['records']}
    names=['pdm_closed_native','chainflow_native_selected']
    worlds={name:json.loads((SOURCE/f'{name}_world.json').read_text()) for name in names}
    args.out.mkdir(exist_ok=False)
    width,height=1280,900
    video=cv2.VideoWriter(str(args.out/'recovery_pair.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,(width,height))
    assert video.isOpened(),'OpenCV MP4 writer unavailable'
    origin=np.array(worlds[names[0]][0]['ego_rear_axle_state'][:2]); yaw=worlds[names[0]][0]['ego_rear_axle_state'][2]
    rotation=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
    def xy(p):
        a=rotation@(np.array(p[:2])-origin)
        return (int(640+a[1]*9),int(855-a[0]*9))
    colors={'pdm_closed_native':(80,210,90),'chainflow_native_selected':(20,150,255)}
    for step in range(10,71,2):
        canvas=np.full((height,width,3),24,np.uint8)
        for j,name in enumerate(names):
            record=index[('common_history',step)] if step<30 else index[(name,step)]
            im=cv2.imread(record['path']);assert im is not None and im.shape==(1080,1920,3)
            canvas[55:415,j*640:(j+1)*640]=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
            title=('PDM-Closed' if j==0 else 'ChainFlow')+('  |  common history' if step<30 else '  |  executed rollout')
            cv2.putText(canvas,title,(j*640+15,32),cv2.FONT_HERSHEY_SIMPLEX,.74,(235,235,235),2,cv2.LINE_AA)
        t=(step-30)/10
        cv2.putText(canvas,f't = {t:+.1f} s   decision at 0.0 s   |   5 Hz', (20,448),cv2.FONT_HERSHEY_SIMPLEX,.65,(220,220,220),2,cv2.LINE_AA)
        cv2.putText(canvas,'TOP-DOWN: complete executed futures shown for inspection; not model input', (20,480),cv2.FONT_HERSHEY_SIMPLEX,.51,(200,200,200),1,cv2.LINE_AA)
        for name in names:
            seq=worlds[name]; pts=np.array([xy(f['ego_rear_axle_state']) for f in seq],np.int32)
            cv2.polylines(canvas,[pts],False,colors[name],2,cv2.LINE_AA)
            if step>=30:
                state=seq[step-30]; pt=xy(state['ego_rear_axle_state'])
                cv2.circle(canvas,pt,7,colors[name],-1,cv2.LINE_AA)
                lead=next((a for a in state['actors'] if a['track_token']=='0ff1b06cf6175b56'),None)
                if lead: cv2.circle(canvas,xy(lead['center_xy_heading']),6,(220,220,220),-1,cv2.LINE_AA)
        cv2.putText(canvas,'green: PDM ego    orange: ChainFlow ego    white: lead vehicle', (20,515),cv2.FONT_HERSHEY_SIMPLEX,.55,(220,220,220),1,cv2.LINE_AA)
        cv2.putText(canvas,'Experimental visualization; incomplete object assets; NOT training qualified', (20,880),cv2.FONT_HERSHEY_SIMPLEX,.5,(80,150,255),1,cv2.LINE_AA)
        video.write(canvas)
        if step in (10,30,50,70): assert cv2.imwrite(str(args.out/f'comparison_step_{step}.jpg'),canvas)
    video.release()
    cap=cv2.VideoCapture(str(args.out/'recovery_pair.mp4')); assert cap.isOpened()
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    ok,first=cap.read();cap.release();assert ok and count==31 and abs(fps-5)<0.01
    (args.out/'summary.json').write_text(json.dumps({'status':'complete_diagnostic_only','frames':count,'fps':fps,
       'input_render_summary':str(args.renders/'summary.json'),'accepted_for_training':False,
       'scope':'Shared 2s history plus two 4s futures, 5Hz; top-down reveals the complete future only for presentation',
       'video':str(args.out/'recovery_pair.mp4')},indent=2)+'\n')


if __name__=='__main__':main()
