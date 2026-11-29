"""Project unsupported actors into consumed RGB/depth for human review.

Native expected depth is evidence, not true depth. Conservative vertical
envelopes bracket source annotations and reconstruction ground; no automatic
training admission is made by this tool.
"""
import argparse
import itertools
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pyquaternion import Quaternion


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--render-summary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rendered=json.loads(args.render_summary.read_text())
    worlds=json.loads(Path(rendered['world_source']).read_text());row=worlds['source_row']
    assert row['research_split']=='train' and row['official_navtrain_membership'] and not worlds['test_data_used']
    scene=pickle.load(open(row['path'],'rb'));meta=scene['metadata']
    current=max((x for x in rendered['records'] if x['condition']==rendered['takeover_condition']),key=lambda x:x['step'])
    assert len(current['depth_paths'])==4
    raw=pickle.load(open(row['source_log_path'],'rb'))[row['source_current_index']+current['step']//5]
    zsource={str(t):i for i,t in enumerate(raw['anns']['track_tokens'])}
    lib_index=meta['digitaltwin_library_frame_tokens'].index(raw['token'])
    source_body=np.array(meta['digitaltwin_ego2globals'][lib_index],copy=True)
    origin=np.asarray(meta['digitaltwin_recon2world_translation'])
    source_body[:3,3]+=origin
    directory=Path(row['asset_root'])/row['scene_id']/'road_height_map'
    ground=np.load(directory/'road_height_map.npy');sim=json.loads((directory/'sim2.json').read_text())
    ego=np.asarray(current['actual_poses']['ego']['pose'])
    cameras={}; overlays={};crops=[];records=[]
    for name,source in current['image_paths'].items():
        calibration=scene['cameras'][name];c2e=np.eye(4)
        c2e[:3,:3]=Quaternion(calibration['sensor2ego_rotation']).rotation_matrix
        c2e[:3,3]=calibration['sensor2ego_translation']
        cameras[name]=(np.linalg.inv(ego@c2e),np.asarray(calibration['intrinsic']),np.asarray(calibration['distortion']),
                       np.load(current['depth_paths'][name])['depth'])
        overlays[name]=cv2.imread(source)
    for actor in current['world_actors_without_separate_asset']:
        if actor['kind'] not in ('PEDESTRIAN','BICYCLE') or actor['ego_distance_m'] >= 80: continue
        token=actor['track_token'];actual=next(a for a in current['world_actors'] if a['track_token']==token)
        center=np.asarray(actual['center_xy_heading']);length,width,height=actual['length_width_height']
        local_xy=center[:2]-origin[:2]
        pixel=(local_xy@np.asarray(sim['R']).T+np.asarray(sim['t']))*sim['s'];ix,iy=np.rint(pixel).astype(int)
        ground_z=float(ground[iy,ix]+origin[2]) if 0<=iy<ground.shape[0] and 0<=ix<ground.shape[1] else None
        if ground_z is not None and not np.isfinite(ground_z):ground_z=None
        j=zsource[token];box=np.asarray(raw['anns']['gt_boxes'][j]);source_z=float((source_body@np.r_[box[:3],1.])[2])
        hypotheses=[source_z-height/2,source_z+height/2]
        if ground_z is not None:hypotheses.extend([ground_z,ground_z+height])
        zlo,zhi=min(hypotheses)-1.,max(hypotheses)+1.
        c,s=np.cos(center[2]),np.sin(center[2]);rot=np.asarray([[c,-s],[s,c]])
        corners=np.asarray([[*(np.asarray([x,y])@rot.T+center[:2]),z]
                            for x,y,z in itertools.product([-length/2,length/2],[-width/2,width/2],[zlo,zhi])])
        views=[]
        for name,(w2c,K,dist,depth) in cameras.items():
            points=(np.c_[corners,np.ones(len(corners))]@w2c.T)[:,:3]
            info={'camera':name}
            if (points[:,2]<=.01).all():info['disposition']='behind_camera'
            elif (points[:,2]<=.01).any():info['disposition']='unresolved_near_plane'
            else:
                projected=cv2.projectPoints(np.ascontiguousarray(points,dtype=np.float64),
                    np.zeros(3),np.zeros(3),K,dist)[0][:,0,:]
                lo=np.floor(projected.min(axis=0)-4).astype(int);hi=np.ceil(projected.max(axis=0)+4).astype(int)
                h,w=depth.shape
                if hi[0]<0 or hi[1]<0 or lo[0]>=w or lo[1]>=h:info['disposition']='outside_projected_frustum'
                else:
                    x0,y0=np.maximum(lo,[0,0]);x1,y1=np.minimum(hi,[w-1,h-1]);patch=depth[y0:y1+1,x0:x1+1]
                    nearest=float(points[:,2].min());valid=bool(np.isfinite(patch).all() and (patch>0).all())
                    maximum=float(patch.max());occluded=valid and maximum<nearest-2.
                    info.update(disposition='expected_depth_supports_occlusion' if occluded else 'needs_visible_crop_review',
                        projected_box=[int(x0),int(y0),int(x1),int(y1)],actor_nearest_camera_z_m=nearest,
                        expected_depth_min_m=float(patch.min()),expected_depth_max_m=maximum,
                        expected_depth_p95_m=float(np.percentile(patch,95)),full_positive_finite_depth=valid)
                    image=overlays[name];color=(0,160,0) if occluded else (0,120,255)
                    cv2.rectangle(image,(x0,y0),(x1,y1),color,2)
                    cv2.putText(image,token[:6],(x0,max(18,y0-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
                    # Crops use the original RGB; overlays never become model inputs.
                    plain=cv2.imread(current['image_paths'][name]);margin=24
                    crop=plain[max(0,y0-margin):min(h,y1+margin+1),max(0,x0-margin):min(w,x1+margin+1)]
                    target=args.output/f'{token}_{name}.png';cv2.imwrite(str(target),crop)
                    info['crop']=str(target.resolve());crops.append((target,token[:6]+' '+name+' '+info['disposition']))
            views.append(info)
        records.append({'track_token':token,'kind':actor['kind'],'views':views,
                        'source_calibrated_z_m':source_z,'reconstruction_ground_z_m':ground_z,
                        'vertical_envelope_m':[zlo,zhi],
                        'scope':'Conservative projection/soft expected-depth evidence; no 3D-ground-truth or automatic visibility/admission claim.'})
    for name,im in overlays.items():cv2.imwrite(str(args.output/(name+'_overlay.png')),im)
    sheet=Image.new('RGB',(960,max(1,(len(crops)+2)//3)*260),'white');draw=ImageDraw.Draw(sheet)
    for i,(path,label) in enumerate(crops):
        with Image.open(path) as im:
            im.thumbnail((316,225));sheet.paste(im,((i%3)*320,(i//3)*260+30))
        draw.text(((i%3)*320+2,(i//3)*260+3),label,fill='black')
    sheet.save(args.output/'contact_sheet.jpg',quality=95)
    summary={'status':'visibility_evidence_requires_review','source_render_summary':str(args.render_summary.resolve()),
             'step':current['step'],'records':records,'test_data_used':False,'GPU_hours':0,
             'accepted_for_training':False,'complete_actor_visual_consistency_qualified':False,
             'scope':'Only unsupported PEDESTRIAN/BICYCLE within 80m at current t3 frame, not all actors or all history frames; four consumed cameras only. Native expected depth is not ground-truth depth; manual actor/vehicle/lamp inspection and disposition remain necessary.'}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'actors':len(records),'projected_view_crops':len(crops),'dispositions':[
        {'token':x['track_token'],'views':[(v['camera'],v['disposition']) for v in x['views']]} for x in records]}))


if __name__=='__main__':main()
