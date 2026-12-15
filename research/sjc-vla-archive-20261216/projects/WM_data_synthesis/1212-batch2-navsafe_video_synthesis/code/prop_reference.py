"""Rasterize CC0 glTF geometry to object-only VACE references using UVs and a z buffer."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from camera import sha
from geometry import save_json
from extension_models import ROOT,NAMES
from extension_events import PROPS

def meshes(folder):
    model=json.loads((folder/'model.gltf').read_text())
    def local(uri):
        path=(folder/uri).resolve()
        if not path.is_relative_to(folder):raise ValueError('Non-local glTF component')
        return path
    blobs=[local(b['uri']).read_bytes() for b in model['buffers']]
    def get(i):
        a=model['accessors'][i];v=model['bufferViews'][a['bufferView']]
        dtype=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']])
        width={'VEC3':3,'VEC2':2,'SCALAR':1}[a['type']]
        return np.ndarray((a['count'],width),dtype,buffer=blobs[v['buffer']],
            offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',width*dtype.itemsize),dtype.itemsize))
    for node in model['nodes']:
        if 'mesh' not in node or 'rust' in node['name'] or 'trash_can_lid' in node['name']:continue
        if node.get('children') or 'matrix' in node:raise ValueError(node)
        rotation=Rotation.from_quat(node.get('rotation',[0,0,0,1])).as_matrix()
        for primitive in model['meshes'][node['mesh']]['primitives']:
            attr=primitive['attributes']
            xyz=(get(attr['POSITION'])*node.get('scale',[1.,1.,1.]))@rotation.T+node.get('translation',[0.,0.,0.])
            normals=get(attr['NORMAL'])@rotation.T
            uv=get(attr['TEXCOORD_0'])
            texture=model['materials'][primitive['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
            image=local(model['images'][model['textures'][texture]['source']]['uri'])
            yield xyz,normals,uv,get(primitive['indices']).reshape(-1,3),np.asarray(Image.open(image).convert('RGB'))


def render(name,folder,output):
    parts=list(meshes(folder))
    rotation=Rotation.from_euler('y',32,degrees=True)*Rotation.from_euler('x',90 if name=='old_tyre' else 0,degrees=True)
    view=Rotation.from_euler('x',30 if name=='old_tyre' else 18,degrees=True)*rotation
    joined=view.apply(np.vstack([p[0] for p in parts]))
    size=768; scale=.88*size/np.ptp(joined[:,:2],axis=0).max()
    center=.5*(joined.max(axis=0)+joined.min(axis=0))
    z=np.full((size,size),-np.inf)
    rgb=np.full((size,size,3),147,dtype='uint8')
    for xyz,normals,uv,triangles,texture in parts:
        pos=(view.apply(xyz)-center)*scale
        pos[:,:2]=pos[:,:2]*[1.,-1.]+size/2
        shade=.63+.52*np.maximum(0.,view.apply(normals)@np.array([-.52,.77,.36]))
        for face in triangles:
            pts=pos[face]
            lo=np.floor(pts[:,:2].min(0)).astype(int);hi=np.ceil(pts[:,:2].max(0)).astype(int)
            a,b,c=pts
            x1,y1=(b-a)[:2];x2,y2=(c-a)[:2]
            denom=x1*y2-x2*y1
            if abs(denom)<.04:continue
            yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            u=((xx-a[0])*y2-(yy-a[1])*x2)/denom
            v=((yy-a[1])*x1-(xx-a[0])*y1)/denom
            depth=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])
            keep=(u>=0)&(v>=0)&(u+v<=1)&(depth>z[yy,xx])
            if not keep.any():continue
            y,x=yy[keep],xx[keep]
            z[y,x]=depth[keep]
            weights=np.stack((1.-u[keep]-v[keep],u[keep],v[keep]),axis=1)
            tx,ty=((weights@uv[face]%1)*[texture.shape[1],texture.shape[0]]).astype(int).T
            rgb[y,x]=np.clip(texture[ty,tx]*(weights@shade[face])[:,None],0,255)
    coverage=float(np.isfinite(z).mean())
    if coverage<.08:raise ValueError(f'No usable coverage for {name}')
    Image.fromarray(rgb).resize((512,512),Image.Resampling.LANCZOS).save(output)
    return dict(id=name,triangles=sum(len(p[3]) for p in parts),projected_fraction=coverage,
                sha256=sha(output),path=str(output),simulation_size_m=PROPS[name][0],caption=PROPS[name][1])


if __name__=='__main__':
    out=ROOT/'renders'
    out.mkdir(exist_ok=True)
    assets=json.loads((ROOT/'models.json').read_text())
    results=[]
    for key in NAMES:
        folder=ROOT/'models'/key
        for rel,meta in assets[key]['files'].items():
            if sha(folder/rel)!=meta['sha256']:raise ValueError(rel)
        results.append(render(key,folder,out/(key+'.png')))
        save_json(ROOT/'renders.json',results)
        print(key,results[-1]['triangles'],flush=True)
