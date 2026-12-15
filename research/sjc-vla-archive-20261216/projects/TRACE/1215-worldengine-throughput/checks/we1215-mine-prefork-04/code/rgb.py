"""RGB-only MTGS path. Keep the public asset order, camera order and raster flags."""
from itertools import groupby
import cv2
import torch
from gsplat.cuda._wrapper import spherical_harmonics
from gsplat.rendering import rasterization
from worldengine.render.mtgs.mtgs import VanillaModel, MirroredModel
from worldengine.render.mtgs.gaussian_model.rigid_object_mirrored import flip_spherical_harmonics

def coefficients(obj, timestamp):
    if hasattr(obj,'_nr_sh'):
        return obj._nr_sh
    static=type(obj) is VanillaModel
    dc=obj.features_dc if static else obj.get_true_features_dc(timestamp,None)
    sh=torch.cat([dc[:,None,:],obj.features_rest],dim=1)
    if isinstance(obj,MirroredModel):
        sh=torch.cat((sh,flip_spherical_harmonics(sh)),dim=0)
    if static or obj.config.fourier_features_dim is None:
        obj._nr_sh=sh
    return sh

def colors(renderer, cameras):
    """Materialize view-independent coefficients once. Batch adjacent compatible objects."""
    gs=renderer.collected_gaussians
    models=[renderer.gaussian_models[renderer.submodel_names[t]] for t in renderer.node_types]
    offset=0
    chunks=[]
    for (degree,_),group in groupby(models,lambda m:(m.sh_degree,m.features_rest.shape[1])):
        values=[coefficients(m,renderer.timestamp) for m in group]
        sh=values[0] if len(values)==1 else torch.cat(values)
        n=len(sh)
        xyz=gs['means'][offset:offset+n]
        offset+=n
        if degree>0:
            frames=[]
            for view in cameras.split(1):
                directions=xyz-view[..., :3, 3]
                directions=directions/directions.norm(dim=-1,keepdim=True)
                frames.append(torch.clamp(spherical_harmonics(degree,directions,sh)+.5,0.,1.))
            chunks.append(torch.stack(frames))
        else:
            chunks.append(torch.sigmoid(sh[:,0,:]).unsqueeze(0).expand(len(cameras),-1,-1))
    if offset!=len(gs['means']):raise ValueError('incomplete MTGS features')
    return chunks[0].contiguous() if len(chunks)==1 else torch.cat(chunks,dim=1)

def render_rgb(renderer,state):
    agents=state['agent_state']
    origin=renderer.recon2global_translation
    for box in agents.values():box[:2]-=origin[:2]
    renderer.update_world(state['timestamp'],agents)
    pose=renderer.get_agent_pose('ego',agents['ego'],return_matrix=True)
    cams,intrinsic,maps,shape=renderer.set_sensors(state['cameras'],pose.float())
    rgb=colors(renderer,cams)
    finite=torch.isfinite(rgb).all()
    views=torch.eye(4,dtype=cams.dtype,device=cams.device).repeat(len(cams),1,1)
    rot=cams[:,:3,:3].transpose(1,2)
    views[:,:3,:3]=rot
    views[:,:3,3:4]=-rot@cams[:,:3,3:4]
    gs=renderer.collected_gaussians
    raster,alpha,_=rasterization(means=gs['means'],quats=gs['quats'],scales=gs['scales'],
        opacities=gs['opacities'],colors=rgb,viewmats=views,Ks=intrinsic,
        width=shape['width'],height=shape['height'],tile_size=16,packed=False,
        near_plane=.01,far_plane=1e10,render_mode='RGB',sparse_grad=False,absgrad=True,
        rasterize_mode=renderer.rasterize_mode,radius_clip=renderer.radius_clip)
    out=raster[...,:3]+(1-alpha)*renderer.background_color
    # Keep the same positive truncation as uint8 on the host. Copy HWC bytes, not floats.
    pixels=out.clamp_(0.,1.).mul_(255).to(torch.uint8).cpu().numpy()
    if not finite:raise ValueError('nonfinite MTGS features')
    transform=pose.cpu().numpy()
    transform[:3,3]+=origin[:3]
    return dict(ego2global=transform,cameras={cam:(pixels[i],maps[i]) for cam,i in renderer.sensor_mapping.items()})

def encode_rgb(item):
    raw,(mx,my)=item
    image=cv2.remap(cv2.cvtColor(raw,cv2.COLOR_RGB2BGR),mx,my,cv2.INTER_LINEAR)
    ok,buf=cv2.imencode('.jpg',image)
    if not ok:raise ValueError('failed JPEG')
    return buf.tobytes()
