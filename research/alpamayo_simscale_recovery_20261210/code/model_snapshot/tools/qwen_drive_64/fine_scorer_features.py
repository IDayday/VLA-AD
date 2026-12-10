"""Frozen current-image DINO and coarse-scorer features for full-data fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

from tools.qwen_drive_64.recovery import write_json


DINO_MODEL='vit_small_patch14_reg4_dinov2.lvd142m'
DINO_WEIGHTS=Path('/mnt/project/navhard-recovery-research-20261124T170555Z/checkpoints/dinov2/model.safetensors')
DINO_SPEC='dinov2_vits14_reg4_current3cam_resize336x672_pool16x24_bf16_v1'
COARSE_SPEC='frozenG61_S35_coarse_pre_norm512_native64_fp32_v1'
CAMERAS=('CAM_F0','CAM_L0','CAM_R0')


class FrozenDinoCurrent:
    def __init__(self,device='cuda',weights=DINO_WEIGHTS):
        import timm
        from safetensors.torch import load_file
        self.device=torch.device(device)
        self.model=timm.create_model(DINO_MODEL,pretrained=False,num_classes=0,dynamic_img_size=True)
        self.model.load_state_dict(load_file(str(weights),device='cpu'),strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        cfg=self.model.pretrained_cfg
        self.mean=torch.tensor(cfg['mean'],device=self.device)[None,:,None,None]
        self.std=torch.tensor(cfg['std'],device=self.device)[None,:,None,None]
        self.io=ThreadPoolExecutor(max_workers=4)

    @staticmethod
    def pixels(image):
        # Reuse the released driving loader, including lazy online RGB frames.
        from tools.qwen_drive_64.prefix import CameraFrame
        from PIL import Image
        picture=CameraFrame(image=image).load().resize((672,336),Image.Resampling.BICUBIC)
        return torch.from_numpy(np.asarray(picture,dtype=np.uint8).copy()).permute(2,0,1)

    @torch.inference_mode()
    def batch(self,rows):
        pictures=[row['images'][-1][camera] for row in rows for camera in CAMERAS]
        image=torch.stack(list(self.io.map(self.pixels,pictures))).to(self.device).float()/255.
        image=(image-self.mean)/self.std
        with sdpa_kernel(SDPBackend.MATH),torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
            tokens=self.model.forward_features(image)[:,self.model.num_prefix_tokens:]
        grid=tokens.transpose(1,2).reshape(len(pictures),384,24,48).float()
        pooled=F.adaptive_avg_pool2d(grid,(16,24)).permute(0,2,3,1).reshape(len(rows),1152,384)
        return pooled.to(torch.bfloat16).cpu()

    def __call__(self,row):return self.batch([row])[0]


def initialize(work,root,kind,source_checkpoint=None,coarse_spec=COARSE_SPEC):
    entries=json.loads(Path(work).read_text());root=Path(root);root.mkdir(parents=True,exist_ok=True)
    path=root/'features.json'
    if path.exists():raise FileExistsError('retain feature cache; producers resume completed rows')
    shapes=({'fine_visual_prefix':((1152,384),np.uint16)} if kind=='dino'
            else {'coarse_hidden':((64,512),np.float32),'coarse_logits':((64,),np.float32)})
    fields={};needed=sum(len(entries)*int(np.prod(shape))*np.dtype(dtype).itemsize for shape,dtype in shapes.values())
    disk=os.statvfs(root)
    if disk.f_bavail*disk.f_frsize<needed+16*1024**3:raise OSError('feature cache storage and16GiB reserve unavailable')
    for key,(shape,dtype) in shapes.items():
        size=len(entries)*int(np.prod(shape))*np.dtype(dtype).itemsize
        with (root/(key+'.bin')).open('xb') as stream:stream.truncate(size)
        fields[key]=dict(shape=list(shape),dtype=np.dtype(dtype).str,file=key+'.bin',bytes=size)
    ready=np.lib.format.open_memmap(root/'ready.npy',mode='w+',dtype=np.bool_,shape=(len(entries),));ready[:]=False;ready.flush();del ready
    write_json(path,dict(feature_spec=DINO_SPEC if kind=='dino' else coarse_spec,kind=kind,
               tokens=[entry['token'] for entry in entries],fields=fields,work=str(Path(work).resolve()),
               source_checkpoint=str(source_checkpoint) if source_checkpoint else None,
               model=DINO_MODEL if kind=='dino' else None,observations_only=True))


def copy_labels(source,root,report,include_trajectories=False):
    from tools.qwen_drive_64.bank_records import LABEL_KEYS
    source=Path(source);root=Path(root);root.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((source/'metadata.json').read_text())
    if metadata['state']!='complete':raise RuntimeError('source label bank is not complete')
    fields=LABEL_KEYS+(('candidate_trajectories',) if include_trajectories else ())
    path=root/'metadata.json';prior=json.loads(path.read_text()) if path.exists() else {}
    reused=prior.get('state')=='complete' and set(fields).issubset(prior.get('fields',{}))
    if not reused:
        compact=dict(metadata,fields={key:metadata['fields'][key] for key in fields},
                     state='copying_labels',compact_label_source=str(source))
        compact['bytes']=sum(value['bytes'] for value in compact['fields'].values())
        write_json(path,compact)
        for value in compact['fields'].values():
            target=root/value['file'];temporary=target.with_suffix(target.suffix+'.copying')
            shutil.copyfile(source/value['file'],temporary);os.replace(temporary,target)
        compact['state']='complete';write_json(path,compact)
    write_json(report,dict(state='passed',completed=len(metadata['tokens']),expected=len(metadata['tokens']),
                           source=str(source),source_generator_checkpoint=metadata['generator_checkpoint'],
                           label_fields=list(LABEL_KEYS),fields=list(fields),reused=reused,new_PDM_evaluations=0))


class FineFeatureStore:
    def __init__(self,root,writable=False):
        self.root=Path(root);self.metadata=json.loads((self.root/'features.json').read_text())
        self.tokens=self.metadata['tokens'];self.indices={t:i for i,t in enumerate(self.tokens)}
        mode='r+' if writable else 'r'
        self.maps={k:np.memmap(self.root/v['file'],dtype=np.dtype(v['dtype']),mode=mode,
                              shape=(len(self.tokens),*v['shape'])) for k,v in self.metadata['fields'].items()}
        self.ready=np.load(self.root/'ready.npy',mmap_mode=mode)

    def available(self,token):return token in self.indices and bool(self.ready[self.indices[token]])

    def batch(self,tokens,device):
        index=[self.indices[t] for t in tokens]
        if not self.ready[index].all():raise RuntimeError('requested frozen features are still being produced')
        result={}
        for key,array in self.maps.items():
            value=torch.from_numpy(array[index])
            if array.dtype==np.uint16:value=value.view(torch.bfloat16)
            result[key]=value.to(device,non_blocking=True)
        return result

    def put(self,token,values):
        index=self.indices[token]
        for key,array in self.maps.items():
            value=values[key].detach().cpu().contiguous()
            array[index]=value.view(torch.uint16).numpy() if array.dtype==np.uint16 else value.float().numpy()
            row_bytes=int(np.prod(array.shape[1:]))*array.dtype.itemsize;start=index*row_bytes;page=start//4096*4096
            array._mmap.flush(page,start+row_bytes-page)
        self.ready[index]=True;self.ready.flush()

    def close(self):
        for array in self.maps.values():array._mmap.close()
        self.ready._mmap.close()


def build(args):
    cache=FineFeatureStore(args.out,writable=True);entries=json.loads(args.work.read_text())
    selected=list(range(args.shard_index,len(entries),args.shard_count));connections={};encoder=None;source=None;visual=None
    stop={'requested':False}
    def signal_stop(number,frame):stop['requested']=True
    signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)
    started=time.monotonic();report=dict(state='running',completed=0,expected=len(selected),new_rows=0,reused_rows=0,
              optimizer_updates=0,feature_spec=cache.metadata['feature_spec']);write_json(args.report,report)
    try:
        if args.kind=='coarse':
            from tools.qwen_drive_64.scorer_tensor_cache import MMapScorerScenes
            from tools.qwen_drive_64.vision_token_cache import VisionTokenCache
            from tools.qwen_drive_64.inference import FrozenPlanner
            source=MMapScorerScenes(args.tensor_cache);source_index={t:i for i,t in enumerate(source.tokens)}
            visual=VisionTokenCache(args.dense_features);planner=FrozenPlanner(args.checkpoint,'cuda')
        for offset in range(0,len(selected),args.batch_size):
            if stop['requested'] or (args.out/'STOP').exists():break
            ids=selected[offset:offset+args.batch_size]
            pending=[i for i in ids if not cache.available(entries[i]['token'])]
            if pending:
                tokens=[entries[i]['token'] for i in pending]
                if args.kind=='dino':
                    rows=[]
                    for i in pending:
                        entry=entries[i];database=entry['database']
                        if database not in connections:connections[database]=sqlite3.connect(f'file:{database}?mode=ro',uri=True)
                        record=connections[database].execute('SELECT payload FROM scenes WHERE token=?',(entry['token'],)).fetchone()
                        rows.append(json.loads(record[0]))
                    if encoder is None:encoder=FrozenDinoCurrent()
                    values={'fine_visual_prefix':encoder.batch(rows)}
                else:
                    from tools.qwen_drive_64.training_data import INPUT_KEYS
                    batch=source.batch([source_index[t] for t in tokens],planner.device,keys=INPUT_KEYS+('candidate_trajectories',))
                    batch['dense_prefix']=visual.batch(tokens,planner.device)
                    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),torch.autocast('cuda',dtype=torch.bfloat16):
                        outputs=planner.model.score_trajectories(batch,batch['candidate_trajectories'],return_hidden=True)
                    values={'coarse_hidden':outputs['coarse_hidden'].float().cpu(),'coarse_logits':outputs['score_logits'].float().cpu()}
                for j,token in enumerate(tokens):cache.put(token,{key:value[j] for key,value in values.items()})
                report['new_rows']+=len(pending)
            report['reused_rows']+=len(ids)-len(pending);report['completed']+=len(ids)
            if offset==0 or report['completed']%32<args.batch_size:
                report['seconds']=time.monotonic()-started;write_json(args.report,report)
        report['state']='passed' if report['completed']==report['expected'] else 'stopped_at_scene_boundary'
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        cache.close()
        if source is not None:source.close()
        if visual is not None:visual.close()
        for connection in connections.values():connection.close()
        report['seconds']=time.monotonic()-started;write_json(args.report,report)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=('initialize','build','copy-labels'))
    parser.add_argument('--kind',choices=('dino','coarse'));parser.add_argument('--work',type=Path)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--report',type=Path)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--tensor-cache',type=Path)
    parser.add_argument('--dense-features',type=Path);parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--coarse-spec',default=COARSE_SPEC)
    parser.add_argument('--include-trajectories',action='store_true')
    parser.add_argument('--shard-count',type=int,default=8);parser.add_argument('--batch-size',type=int,default=4)
    args=parser.parse_args();torch.set_num_threads(2)
    if args.operation=='copy-labels':copy_labels(args.tensor_cache,args.out,args.report,args.include_trajectories)
    elif args.operation=='initialize':initialize(args.work,args.out,args.kind,args.checkpoint,args.coarse_spec)
    else:build(args)


if __name__=='__main__':main()
