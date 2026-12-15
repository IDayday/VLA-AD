"""Lossless, per-log store of six camera views after the official Edge CPU resize."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import zlib
import numpy as np
import torch
from torchvision.transforms.functional import resize, InterpolationMode
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from navsim_data import RAW, image_at, load

TASK=Path(__file__).resolve().parents[2]
OPT=TASK/'cache_opt'
INDEX=TASK/'work/index'
CAMERAS=tuple(RAW)
BOUNDS={c:(163840,196608) if c in (1,6) else (81920,98304) for c in CAMERAS}
SCHEME='v023-resized-rgb8-v1'
CACHE=OPT/'frames'/SCHEME
HEADER='header.json'
SOURCE=OPT/'config/source.json'

@lru_cache(maxsize=1)
def identity():
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()

def shape(camera,h,w):
    h,w=smart_resize(h,w,factor=32,min_pixels=BOUNDS[camera][0],max_pixels=BOUNDS[camera][1])
    return (3,h,w)

def resize_view(rgb,camera):
    frame=torch.from_numpy(rgb).permute(2,0,1)
    return resize(frame,shape(camera,*rgb.shape[:2])[1:],interpolation=InterpolationMode.BICUBIC).contiguous()

def make_frame(root,views):
    decoded={}
    return [resize_view(image_at(root,views,c,True,decoded),c) for c in CAMERAS]

def read_frame(log,indices):
    hdr,positions,lengths=layout(log)
    where=[positions[i] for i in indices]
    if where!=list(range(where[0],where[0]+len(where))): raise ValueError('Incomplete observation window')
    stride=sum(lengths)
    with (CACHE/log/'frames.bin').open('rb') as f:
        f.seek(where[0]*stride)
        data=f.read(len(where)*stride)
    if len(data)!=len(where)*stride: raise IOError(f'Truncated frame pack {log}')
    result=[]
    for j,pos in enumerate(where):
        buf=memoryview(data)[j*stride:(j+1)*stride]
        if zlib.crc32(buf)!=hdr['crc32'][pos]: raise IOError(f'Checksum mismatch {log} {indices[j]}')
        offset=0; images={}
        for c,s,n in zip(CAMERAS,hdr['shapes'],lengths,strict=True):
            # Use private writable RAM for all downstream transforms.
            images[c]=torch.from_numpy(np.frombuffer(buf[offset:offset+n],np.uint8).copy().reshape(s))
            offset+=n
        result.append(images)
    return result

@lru_cache(maxsize=96)
def layout(log):
    hdr=json.loads((CACHE/log/HEADER).read_bytes())
    if hdr['identity']!=identity() or hdr['cameras']!=list(CAMERAS) or hdr['log']!=log:
        raise ValueError(f'Incompatible cache {log}')
    return hdr,{i:p for p,i in enumerate(hdr['frames'])},[int(np.prod(s)) for s in hdr['shapes']]
