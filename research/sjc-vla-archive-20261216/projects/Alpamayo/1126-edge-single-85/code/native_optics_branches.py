from pathlib import Path
import shutil
import tempfile
from checkpoint import TASK,checked,read,save,verify,digest,now
from fork_policy import fork
from native_cohorts import REC,NAMES,SEEDS
EXTRA=('v022-stock-tele','v023-stock-rig-motion')
def main():
    base=checked('v019-stock-native');verify(base.name)
    for i,name in enumerate(EXTRA):
        if checked(name).exists():verify(name);continue
        with tempfile.TemporaryDirectory(dir=TASK/'work') as tmp:
            overlay=Path(tmp);pol=overlay/'policy';pol.mkdir()
            cfg=read(base/'policy/config.json')
            if i==0:
                cfg['virtual_views'].append('camera_front_tele_30fov')
                geo=(base/'policy/camera_geometry.py').read_text()
                before="    FRONT: ('CAM_F0','CAM_L0','CAM_R0'),"
                assert geo.count(before)==1
                (pol/'camera_geometry.py').write_text(geo.replace(before,before+"\n    'camera_front_tele_30fov': ('CAM_F0',),"))
                reason='仅把长焦中心裁剪改为按固定原车长焦光轴及 F-theta 曲线投影同一帧 CAM_F0。'
            else:
                cfg['ego_history_resampling']='body_twist'
                reason='在原车前方与交叉相机标定上单独叠加已冻结的自车历史恒定车体转动插值。'
            save(pol/'config.json',cfg);fork(base.name,name,overlay,reason)
    path=REC/'SELECTION-2.json'
    if not path.exists():
        save(path,dict(utc=now(),parent_rule=digest(REC/'SELECTION.json'),versions={n:digest(checked(n)/'CHECKPOINT.json') for n in (*NAMES,*EXTRA)},
              rule='Keep the same 384-point, log-disjoint confirmation and paired selection rule. Evaluate two additional fixed input-only candidates. Among candidates improving both metrics over strict stock v018 choose the largest minimum paired delta, then mean delta. Complete-reference test is precommitted. No test score enters the decision.',
              confirmation=digest(REC/'cohorts/native384/MANIFEST.json'),seeds=SEEDS))
        path.chmod(0o444)
if __name__=='__main__':main()
