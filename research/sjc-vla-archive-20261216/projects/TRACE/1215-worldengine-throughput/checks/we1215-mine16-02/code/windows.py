"""Non-reactive traffic ahead of each decision. Never passed to a driver."""
import numpy as np

def future(scene):
    # Rebuild the SimEngine NR actor set. Dimensions stay fixed over a valid track period.
    from worldengine.utils.type import WorldEngineObjectType
    meta=scene['metadata']; offset=np.asarray(meta['old_origin_in_current_coordinate'])[:2]
    rows=list(meta['openscene_data_infos_dict'].values())
    active=[{},{}]; objects={}
    for k,a in scene['object_track'].items():
        if k=='ego' or a['type'] in ('PEDESTRIAN','CYCLIST'):continue
        st=a['state']; valid=st['valid'].reshape(-1)==1
        if not valid.any():continue
        moving=WorldEngineObjectType.is_participant(a['type']) and np.max(np.std(st['position'][valid,:2],axis=0))>3
        category={'traffic_barrier':'barrier','traffic_object':'generic_object'}.get(a['type'].lower(),a['type'].lower())
        objects[k]=(active[0 if moving else 1],st,valid,category)
    for i,row in enumerate(rows):
        for k,(group,st,valid,cat) in objects.items():
            if not valid[i]:group.pop(k,None)
            elif k not in group:group[k]=(st,cat,[st[f][i,0] for f in ('length','width','height')])
        boxes=[]; types=[]; ids=[]; velocities=[]
        for group in active:
            for key,(st,cat,dims) in group.items():
                boxes.append([*st['position'][i,:2],0.,*dims,st['heading'][i]])
                types.append(cat); ids.append(key);velocities.append([*st['velocity'][i,:2],0.])
        # The local coordinate origin is fixed for future environment records.
        # There is no simulated future ego label here.
        xyz=np.array([-offset[0],-offset[1],0.]); rot=np.array([1.,0.,0.,0.])
        pose=np.eye(4);pose[:3,3]=xyz
        ann=dict(gt_boxes=np.array(boxes).reshape(-1,7),gt_names=np.array(types),gt_velocity_3d=np.array(velocities).reshape(-1,3),instance_tokens=ids,track_tokens=ids)
        yield dict(row,log_name=scene['id'],token=row['token']+'-000',frame_idx=i,
                   timestamp=scene['base_timestamp']+i*500000,ego2global_translation=xyz,
                   ego2global_rotation=rot,ego2global=pose,ego_dynamic_state=[0.]*4,
                   anns=ann,lidar_path=None,sample_prev=None,sample_next=None)
