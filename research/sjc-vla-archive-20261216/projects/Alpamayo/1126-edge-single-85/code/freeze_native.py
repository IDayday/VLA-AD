"""Bind each input-only variant to the original SDK and unmodified official single-plan pathway."""
import tempfile
from pathlib import Path
import shutil
from checkpoint import TASK,checked,read,save,verify,digest
from fork_policy import fork

def main():
    base=checked('v000-wide')
    camera=checked('v004-native-cross')
    for p in (base,camera):verify(p.name)
    for name,parent,geom,capture,motion,reason in [
      ('v018-stock-wide',base.name,'wide','previous','linear','移除历史生成超长强制补动作标记，官方原生预测；保留合成前广角与历史选帧。'),
      ('v019-stock-native','v018-stock-wide','native-ftheta','previous','linear','仅将前广角和交叉相机按固定原车 F-theta 标定重投影。'),
      ('v020-stock-clock','v018-stock-wide','wide','nearest_observed','linear','仅改变历史槽位匹配：在规划时刻已观测的四帧中选最近曝光，保留实拍时间。'),
      ('v021-stock-motion','v018-stock-wide','wide','previous','body_twist','仅将已观测的自车历史按相邻位姿的恒定车体转动插值到原生时间轴。')]:
        if checked(name).exists():verify(name);continue
        with tempfile.TemporaryDirectory(dir=TASK/'work') as tmp:
            overlay=Path(tmp);p=overlay/'policy';p.mkdir()
            cfg=dict(read(base/'policy/config.json'),planner_contract='stock-edge-input-only-v1',geometry=geom,capture_rule=capture,ego_history_resampling=motion)
            if geom=='native-ftheta':
                cfg['virtual_views']=read(camera/'policy/config.json')['virtual_views']
                for f in ('native-profile.json','native_lens.py','camera_geometry.py'):shutil.copyfile(camera/'policy'/f,p/f)
            save(p/'config.json',cfg)
            shutil.copyfile(TASK/'code/native_policy/observed.py',p/'observed.py')
            s=(camera/'policy/infer_edge.py').read_text().replace("from adapter import configure, infer, observations","from adapter import infer, observations\nfrom observed import load_native, curved_history")
            a="    model = infer.load_model(cfg['model'])\n    configure(model, cfg['model'], 'wide', tuple(model.camera_ids))"
            assert s.count(a)==1;s=s.replace(a,"    model = load_native(actor,cfg)")
            a='        plans = [infer.trajectory(';assert s.count(a)==1
            s=s.replace(a,"        if cfg['ego_history_resampling']=='body_twist':\n            inputs['ego_pose_history']=curved_history(inputs['ego_pose_history'])\n"+a)
            (p/'infer_edge.py').write_text(s)
            fork(parent,name,overlay,reason)
if __name__=='__main__':main()
