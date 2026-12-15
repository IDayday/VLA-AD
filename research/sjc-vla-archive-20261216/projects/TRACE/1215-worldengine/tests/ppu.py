import torch,json
from gsplat.rendering import rasterization
from pathlib import Path
@torch.inference_mode()
def run():
    device="cuda"
    def t(xs): return torch.tensor(xs,dtype=torch.float32,device=device)
    view=torch.eye(4,device=device)[None].repeat(2,1,1);view[1,0,3]=0.35
    rgb,alpha,_=rasterization(means=t([[0,0,4],[0,1,5]]),quats=t([[1,0,0,0]]*2),scales=t([[.25,.25,.25]]*2),opacities=t([0.9,0.85]),colors=t([[1,0,0],[0,1,0]]),viewmats=view,Ks=t([[[100,0,64],[0,100,64],[0,0,1]]]*2),width=128,height=128,tile_size=16,packed=False,near_plane=0.01,far_plane=1e10,render_mode="RGB",sparse_grad=False,absgrad=True,rasterize_mode="antialiased",radius_clip=0.)
    torch.cuda.synchronize()
    assert rgb.shape==(2,128,128,3) and rgb.isfinite().all() and alpha.isfinite().all() and (rgb[0]-rgb[1]).abs().sum()>1 and alpha.max()>0.05
    data=dict(device=torch.cuda.get_device_name(0),torch=torch.__version__,shape=list(rgb.shape),difference=float((rgb[0]-rgb[1]).abs().sum()),max_alpha=float(alpha.max()),test='two gaussians, two cameras, forward only')
    Path('receipts/kernel.json').write_text(json.dumps(data)); print(data)
if __name__=='__main__':run()
