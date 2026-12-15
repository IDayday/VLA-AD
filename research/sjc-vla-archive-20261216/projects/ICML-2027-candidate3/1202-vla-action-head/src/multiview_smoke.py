"""Compare three-view features against InternVL's native multi-image prompt path."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from multiview_inputs import ROWS, camera_paths
from multiview_prefix import MultiViewPrefix,PATCHES,REPRESENTATION
from vlm_extract import SOURCES, policy_inputs, read_json
from vlm_prefix import ReCogDrivePrefix, SEQUENCE_LENGTH, TASK, UPSTREAM, configure_runtime, load_file_module
from zero_hug_protocol import write


class NativeTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer=tokenizer

    def __getattr__(self, key):
        return getattr(self.tokenizer,key)

    def __call__(self, prompt, **kwargs):
        self.encoded=self.tokenizer(prompt,padding='max_length',max_length=SEQUENCE_LENGTH,**kwargs)
        return self.encoded


def oracle(model,images,pixels,ids,mask,question):
    expected_transform=load_file_module('multiview_official_internvl_preprocess',
                                        UPSTREAM/'utils/internvl_preprocess.py')
    native=[]
    transform=expected_transform.build_transform(448)
    for path in images:
        with Image.open(path) as image:
            tiles=expected_transform.dynamic_preprocess(image.convert('RGB'),min_num=2,max_num=2,
                                                         image_size=448,use_thumbnail=True)
        if len(tiles)!=3:
            raise ValueError('Native 2×1+thumbnail preprocessing differs from the pinned view layout')
        native.extend(transform(tile) for tile in tiles)
    torch.testing.assert_close(torch.stack(native),pixels,rtol=0,atol=0)
    captured={}
    language=model.model.language_model
    generate=language.generate
    system=model.model.system_message
    tokenizer=NativeTokenizer(model.tokenizer)
    try:
        model.model.system_message=model.system_prompt
        def record(**kwargs):
            torch.testing.assert_close(tokenizer.encoded['input_ids'].to(model.device),ids,rtol=0,atol=0)
            torch.testing.assert_close(kwargs['attention_mask'],mask,rtol=0,atol=0)
            positions=mask.long().cumsum(-1)-1
            positions.masked_fill_(mask==0,1)
            outputs=language(inputs_embeds=kwargs['inputs_embeds'],attention_mask=mask,position_ids=positions,
                             use_cache=True,output_hidden_states=True,return_dict=True)
            captured['hidden']=outputs.hidden_states[-1][0]
            return ids[:,-1:]
        # InternVL's native generate method performs the vision forward and
        # multi-image embedding insertion. Only autoregressive decoding is
        # replaced to read the pre-generation language hidden state.
        language.generate=record
        native_patches=torch.stack(native).to(model.device,dtype=torch.bfloat16)
        model.model.chat(tokenizer,native_patches,question,{},num_patches_list=list(PATCHES))
    finally:
        language.generate=generate
        model.model.system_message=system
    return captured['hidden']


def run(output):
    configure_runtime(TASK/'cache/multiview-runtime'/'smoke')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=MultiViewPrefix('cuda:0')
    hard={row['token']:row for row in read_json(SOURCES['hard'])['cases']}
    samples=[(s,read_json(ROWS/f'{s}.json')['rows'][0]) for s in ('TRAIN','TUNE','TEST')]
    cases=read_json(ROWS/'NAVHARD.json')['rows']
    samples.extend([('NAVHARD',next(r for r in cases if r['synthetic']==flag)) for flag in (False,True)])
    results=[]
    for split,row in samples:
        triplet=camera_paths(row,hard)
        image,states=policy_inputs(row)
        torch.cuda.synchronize()
        t0=time.perf_counter()
        multi=model.encode(triplet,states,return_hidden=True)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t0
        old=ReCogDrivePrefix.encode(model,image,states,return_hidden=True)
        np.testing.assert_array_equal(multi['aux'],old['aux'])
        if not np.isfinite(multi['prefix']).all():
            raise ValueError('Nonfinite sampled multiview feature')
        pixels,ids,mask,_,query=model.prepare_views(triplet,states)
        native=oracle(model,triplet,pixels,ids,mask,query)
        delta=float(np.max(np.abs(native.float().cpu().numpy()-multi['hidden'])))
        if delta:
            raise ValueError(f'Native multi-image hidden state differs {delta}')
        results.append({'split':split,'token':row['token'],'synthetic':row.get('synthetic',False),
            'oracle_hidden_max_abs_delta':delta,'native_pixels_and_token_ids_bit_exact':True,
            'same_aux_as_single':True,'single_tiles':old['layout'][0]*old['layout'][1]+int(old['layout']!=[1,1]),
            'multiview_tiles':sum(PATCHES),'multiview_image_tokens':2304,'padded_sequence_tokens':ids.shape[1],
            'unpadded_sequence_tokens':int(mask.sum()),
            'shape':list(multi['prefix'].shape),'images':triplet,'wall_seconds':elapsed,
            'prefix_sha256':hashlib.sha256(multi['prefix'].tobytes()).hexdigest()})
        print(split,row['token'],f'{elapsed:.3f}s',flush=True)
    write(output,{'status':'PASS_MULTIVIEW_DSW','representation':REPRESENTATION,'rows':results,
                  'peak_device_bytes':torch.cuda.max_memory_allocated()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
