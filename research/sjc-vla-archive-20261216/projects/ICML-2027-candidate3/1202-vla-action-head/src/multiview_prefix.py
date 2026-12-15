"""Three-current-camera variant of the frozen ReCogDrive driving prefix."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vlm_prefix import (
    FEATURE_ROWS, HIDDEN_SIZE, SEQUENCE_LENGTH, TOKENS_PER_TILE,
    ReCogDrivePrefix, observations, question,
)

REPRESENTATION='recogdrive2b-pre1536-lfr-grid8-v1'
ROLES=('Left camera','Front camera','Right camera')
VIEW_COLUMNS=(2,4,2)
PATCHES=(3,3,3)
TILE_SIZE=448


def view_tiles(source):
    """Use the release's PIL resize and normalization with a fixed 2×1 grid."""
    from PIL import Image
    from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

    if isinstance(source,(Path,str)):
        with Image.open(source) as image_file:
            return view_tiles(image_file.convert('RGB'))
    image=Image.fromarray(source).convert('RGB') if isinstance(source,np.ndarray) else source.convert('RGB')
    wide=image.resize((2*TILE_SIZE,TILE_SIZE))
    tiles=[wide.crop((i*TILE_SIZE,0,(i+1)*TILE_SIZE,TILE_SIZE)) for i in range(2)]
    tiles.append(image.resize((TILE_SIZE,TILE_SIZE)))
    transform=Compose([Resize((TILE_SIZE,TILE_SIZE),interpolation=InterpolationMode.BICUBIC),ToTensor(),
                       Normalize((.485,.456,.406),(.229,.224,.225))])
    return [transform(tile) for tile in tiles]


def multiview_question(history,command):
    views='\n'.join(f'{role}: <image>' for role in ROLES)
    prompt=question(history,command)
    if not prompt.startswith('<image>\n'):
        raise ValueError('Unexpected base ReCogDrive prompt')
    driving=prompt.split('\n',1)[1].split('\nOutput requirements:',1)[0]
    driving=driving.replace('front camera view','left, front, and right camera views',1)
    # Camera labels and image separators add tokens. Keep the original
    # history and route text verbatim and shorten only the output template.
    return views+'\n'+driving+'\nOutput: eight (x, y, heading) waypoints in [PT, ...].'


def pool_views(hidden,ids,mask,image_id):
    import torch
    import torch.nn.functional as F

    image_mask=(ids==image_id)&mask
    visual=hidden[image_mask].float()
    text=hidden[(ids!=image_id)&mask].float()
    if visual.shape!=(sum(PATCHES)*TOKENS_PER_TILE,HIDDEN_SIZE) or not text.shape[0]:
        raise ValueError('Expected exactly nine InternVL image tiles and a driving prompt')
    output=[]
    for source,columns in zip(visual.reshape(3,3,16,16,HIDDEN_SIZE),VIEW_COLUMNS,strict=True):
        # Thumbnail is retained in the global average only. Spatial slots use
        # the two tiles from the current camera, in physical left-right order.
        local=source[:2].permute(1,0,2,3).reshape(16,32,HIDDEN_SIZE)
        pooled=F.adaptive_avg_pool2d(local.permute(2,0,1)[None],(8,columns))[0]
        output.append(pooled.permute(1,2,0))
    grid=torch.cat(output,dim=1).reshape(64,HIDDEN_SIZE)
    summary=torch.stack([visual.mean(0),text.mean(0),hidden[mask][-1].float()])
    return torch.cat((grid,summary),dim=0)


class MultiViewPrefix(ReCogDrivePrefix):
    def prepare_views(self,images,states):
        import torch

        if len(images)!=3:
            raise ValueError('Inputs must be current CAM_L0, CAM_F0, CAM_R0 in that order')
        history,command,aux=observations(states)
        pixels=torch.stack([tile for image in images for tile in view_tiles(image)])
        query=multiview_question(history,command)
        conv=self.conversation.get_conv_template('internvl2_5')
        conv.system_message=self.system_prompt
        conv.append_message(conv.roles[0],query)
        conv.append_message(conv.roles[1],None)
        prompt=conv.get_prompt()
        for count in PATCHES:
            tokens=self.image_start+self.image_marker*TOKENS_PER_TILE*count+self.image_end
            prompt=prompt.replace('<image>',tokens,1)
        if '<image>' in prompt:
            raise ValueError('Unexpanded multi-image placeholder')
        self.tokenizer.padding_side='left'
        encoded=self.tokenizer([prompt],return_tensors='pt',padding='max_length',max_length=SEQUENCE_LENGTH)
        ids=encoded['input_ids']
        mask=encoded['attention_mask']
        count=int(((ids==self.image_token_id)&mask.bool()).sum())
        if ids.shape!=(1,SEQUENCE_LENGTH) or count!=2304:
            raise ValueError(f'Expected shape (1, {SEQUENCE_LENGTH}) and 2304 image tokens, found {tuple(ids.shape)} and {count}')
        ids=ids.to(self.device)
        mask=mask.to(self.device)
        return pixels,ids,mask,aux,query

    def hidden(self,pixels,ids,mask):
        import torch

        positions=mask.long().cumsum(-1)-1
        positions.masked_fill_(mask==0,1)
        with torch.inference_mode():
            result=self.model(pixel_values=pixels.to(self.device,dtype=torch.bfloat16),input_ids=ids,
                attention_mask=mask,position_ids=positions,
                image_flags=torch.ones(len(pixels),dtype=torch.long,device=self.device),
                use_cache=True,output_hidden_states=False,return_dict=True)
            return result.logits[0]

    def encode(self,images,states,*,return_hidden=False):
        import torch

        pixels,ids,mask,aux,_=self.prepare_views(images,states)
        raw=self.hidden(pixels,ids,mask)
        with torch.inference_mode():
            prefix=pool_views(raw,ids[0],mask[0].bool(),self.image_token_id)
            if prefix.shape!=(FEATURE_ROWS,HIDDEN_SIZE):
                raise ValueError('Wrong 67-row prefix format')
            result={'prefix':prefix.to(dtype=torch.float16).cpu().numpy(),'aux':aux}
            if return_hidden:
                result['hidden']=raw.float().cpu().numpy()
            return result
