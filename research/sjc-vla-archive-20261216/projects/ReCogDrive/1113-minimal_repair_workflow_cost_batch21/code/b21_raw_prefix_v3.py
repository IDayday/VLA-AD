"""Raw front JPEG/state to shared frozen VLM and native DrivoR features."""
from b21_native_setup_v1 import *
import argparse,pickle,collections,io,resource,importlib.util

class Cases:
    def __init__(self):self.data=read(NV/'resources/DATA.json');self.logs=collections.OrderedDict()
    def one(self,index):
        import numpy as np
        row=self.data['rows'][index];path=row['raw_path']
        if path not in self.logs:
            with Path(path).open('rb') as f:self.logs[path]=pickle.load(f)
            if len(self.logs)>12:self.logs.popitem(last=False)
        frames=self.logs[path];j=int(row['frame_index']);assert frames[j]['token']==row['token']
        history=frames[j-3:j+1];assert len(history)==4
        states=[{k:np.asarray(f[k]).tolist() for k in ['ego2global_translation','ego2global_rotation','ego_dynamic_state','driving_command']} for f in history]
        image=Path(row['sensor_root'])/frames[j]['cams']['CAM_F0']['data_path'];assert image.is_file()
        return dict(index=index,token=row['token'],session=row['session'],raw_states=states,images=[str(image)])

class Extractor:
    def __init__(self):
        import torch
        runtime=ROOT/'frozen/main_runtime_v1.py';spec=importlib.util.spec_from_file_location('b21_frozen_main_runtime',runtime);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        cfg=ROOT/'configs/RAW_BASE_V1.json';self.runtime=mod.Runtime(dict(config=dict(path=str(cfg)),Base_only=True))
        self.backbone=self.runtime.backbone;self.head=self.runtime.head
        # This only loads original published Nav1 weights, never a trained selector.
        from omegaconf import OmegaConf
        import navsim.agents
        navsim.agents.__path__.append('/mnt/yehr_workspace/DrivoR/navsim/agents')
        from navsim.agents.drivoR.drivor_model import DrivoRModel
        config=OmegaConf.load('/mnt/yehr_workspace/DrivoR/navsim/planning/script/config/common/agent/drivoR.yaml').config
        weight='/mnt/yehr_workspace/DrivoR/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors'
        config.image_backbone.model_weights=weight;config.lidar_backbone.model_weights=weight
        visual=DrivoRModel(config)
        package=torch.load('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth',map_location='cpu',weights_only=False)['state_dict']
        visual.load_state_dict({k.removeprefix('agent._drivor_model.'):v for k,v in package.items()},strict=True)
        visual=visual.cuda().eval().requires_grad_(False)
        self.visual=visual.image_backbone;self.embeds=visual.scene_embeds[:,:1].detach();self.hist=visual.hist_encoding
        self.size=tuple(config.image_size);self.versions=[(p,p._version) for m in [self.backbone,self.head,self.visual,self.hist] for p in m.parameters()]
    def one(self,case,base_noises=5):
        import torch,numpy as np
        from PIL import Image
        from model.utils.internvl_preprocess import load_image
        from b11_e2e_runtime import observations,prepare_vlm
        from b10_driver_teacher import sample_chain
        before=time.process_time();begin=time.perf_counter()
        image=Image.open(case['images'][0]).convert('RGB');features,aux,ego=observations(case)
        pixels=load_image(np.asarray(image),max_num=12);host,flags=prepare_vlm(self.backbone,features,pixels)
        inputs={k:v.cuda(non_blocking=True) for k,v in host.items()};aux=aux.cuda(non_blocking=True)
        with torch.no_grad():
            hidden=self.backbone.model(**inputs,image_flags=flags,use_cache=True,output_hidden_states=False,return_dict=True).logits.float()
            z=self.head.feature_encoder(hidden);mask=inputs['attention_mask'].bool()
            x=np.transpose((np.asarray(image.resize(self.size),np.float32)/255.-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32),(2,0,1))
            scene=self.visual(torch.tensor(x,device='cuda')[None,None],self.embeds)
            ego=self.hist(ego.cuda())[:,None]
            plans=np.stack([sample_chain(self.head,z,aux,case['token'],noise=n)[1].cpu().numpy() for n in range(base_noises)]) if base_noises else np.empty((0,8,3),np.float32)
            out={k:v.cpu().numpy()[0] for k,v in dict(z=z,mask=mask,aux=aux,scene=scene,ego=ego).items()}
        assert all(p._version==v and p.grad is None for p,v in self.versions)
        out['trajectories']=plans
        return out,dict(wall_seconds=time.perf_counter()-begin,CPU_seconds=time.process_time()-before,raw_front_images=1,VLM_calls=1,
            DrivoR_front_visual_calls=1,Base_G5_calls=base_noises,GPU_peak_bytes=torch.cuda.max_memory_allocated())

def smoke():
    native_setup('raw_prefix/DSW')
    import torch,numpy as np
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from b13_il_library import Inputs
    inputs=Inputs(core_config('raw')['driver_conditions']);cases=Cases();runtime=Extractor();rows=[]
    ids=cases.data['indices']['TRAIN'][:2]+cases.data['indices']['TUNE'][:1]
    scenes=np.load(W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1/scene.npy',mmap_mode='r')
    egos=np.load(W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1/ego.npy',mmap_mode='r')
    for index in ids:
        case=cases.one(index);out,cost=runtime.one(case)
        old=inputs.one(index);error={k:float(abs(out[k].astype(np.float64)-old[k]).max()) for k in ['z','aux']}
        assert np.array_equal(out['mask'],old['mask'])
        pop=next(p for p in ['TRAIN','TUNE'] if index in cases.data['indices'][p])
        p=read(NV/'il_baseline/predictions'/pop/case['token']/'COMPLETE.json')
        trajectory_error=float(abs(out['trajectories']-np.load(p['artifact']['path'])['trajectories']).max())
        scene_error=float(abs(out['scene']-scenes[index,:16]).max());ego_error=float(abs(out['ego']-egos[index]).max())
        assert error['z']<2e-4 and error['aux']<1e-6 and trajectory_error<2e-4,(index,error,trajectory_error)
        assert scene_error<2e-4 and ego_error<2e-4,(index,scene_error,ego_error)
        dest=ROOT/'engineering/raw_prefix_DSW_v2'/case['token'];dest.mkdir(parents=True,exist_ok=True)
        for k,v in out.items():np.save(dest/(k+'.npy'),v)
        rows.append(dict(index=index,token=case['token'],errors=error,mask_exact=True,trajectory_error=trajectory_error,scene_error=scene_error,ego_error=ego_error,cost=cost))
        print('B21_RAW_PREFIX_PARITY',index,rows[-1],flush=True)
    save(ROOT/'engineering/RAW_PREFIX_DSW_V2.json',dict(status='PASS_B21_RAW_FRONT_PREFIX_BOTH_VISUALS_AND_NATIVE_G5',time=stamp(),rows=rows,
        no_trained_A_or_F_loaded=True,all_five_noises=True,raw_images_not_cached_features=True,
        CPU_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke']);args=p.parse_args();smoke()
