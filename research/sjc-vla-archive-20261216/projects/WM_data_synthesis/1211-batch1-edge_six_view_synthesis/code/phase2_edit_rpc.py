"""Register a scene's inserts through the native NuRec Sensorsim RPC."""

import argparse
import json
from math import cos, sin
import os
from pathlib import Path

import grpc
from slang_ppu import enable_slangtorch_ppu

enable_slangtorch_ppu(Path(os.environ['SLANGC_PATH']))

from nurec.grpc.protos import common_pb2 as common
from nurec.grpc.protos import sensorsim_pb2 as sim
from nurec.grpc.protos.sensorsim_pb2_grpc import SensorsimServiceStub


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('address')
    parser.add_argument('--restore',action='store_true')
    args=parser.parse_args()
    case=json.loads(args.manifest.read_text())
    clip=case['clip_id']
    with grpc.insecure_channel(args.address,options=(('grpc.enable_http_proxy',0),)) as channel:
        client=SensorsimServiceStub(channel)
        if args.restore:
            client.restore_model_parameters(sim.RestoreModelParametersRequest(scene_id=clip),timeout=360)
            print('RESTORED',clip,flush=True)
            return
        tracks=[]
        for actor in case['actors']:
            l,w,h=actor['size']
            samples=[]
            for now, xyz, yaw in zip(case['world_time_us'],actor['world_xyz'],actor['world_yaw'],strict=True):
                samples.append(common.PoseAtTime(timestamp_us=now,pose=common.Pose(
                    vec=common.Vec3(x=xyz[0],y=xyz[1],z=xyz[2]),
                    quat=common.Quat(w=cos(yaw/2),z=sin(yaw/2)))))
            for key,path in actor['visual_assets'].items():
                tracks.append(sim.DynamicObjectTrack(id=key,semantic_class=actor['label'], asset_id=path,
                    trajectory=common.Trajectory(poses=samples),object_size=common.AABB(size_x=l,size_y=w,size_z=h)))
        response=client.edit_assets(sim.EditAssetsRequest(scene_id=clip,insert=tracks),timeout=420)
        if not response.success:
            raise RuntimeError(response.message)
        observed=client.get_dynamic_objects(sim.AvailableDynamicObjectsRequest(scene_id=clip),timeout=300)
        observed_ids={track.id for track in observed.dynamic_objects}
        if not {t.id for t in tracks} <= observed_ids:
            raise ValueError(f'Insertion did not register all visual tracks: {observed_ids}')
        print('EDITED',clip,[t.id for t in tracks],flush=True)


if __name__=='__main__':
    main()
