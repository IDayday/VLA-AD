"""Released Qwen-Drive VLM features at its native direct-planning prefill boundary."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from qdrive_prefix_inputs import WEIGHTS, activate

VERSION='qwen-drive-1.0-4b-direct-prefill-grid8-v1'
FEATURE_ROWS=67
HIDDEN_SIZE=2560
CURRENT_IMAGE_INDICES=(7,3,11)
VIEW_COLUMNS=(2,4,2)


def configure_runtime(root):
    for variable in ('HF_HOME','HF_MODULES_CACHE','TORCH_HOME','XDG_CACHE_HOME','TMPDIR','TRITON_CACHE_DIR'):
        path=Path(root)/variable.lower()
        path.mkdir(parents=True,exist_ok=True)
        os.environ[variable]=str(path)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')


def native_observation(case):
    activate()
    from nav_input import load_scene

    scene,meta=load_scene(case)
    if max(meta['camera_timestamps_us'])>meta['published_timestamps_us'][-1]:
        raise ValueError(f'Future camera frame for {case["token"]}')
    return scene,meta


def observation_arrays(scene):
    return {'history':np.asarray(scene.history,dtype=np.float32),
            'velocity':np.asarray(scene.history_velocity,dtype=np.float32),
            'acceleration':np.asarray(scene.history_acceleration,dtype=np.float32),
            'ego_status':np.asarray(scene.ego_status,dtype=np.float32),
            'navigation':np.asarray(scene.nav_command,dtype=np.uint8)}


def pool_prefix(hidden, input_ids, grids, image_token, merge):
    import torch
    import torch.nn.functional as F

    mask=input_ids==image_token
    image_rows=hidden[mask].float()
    text_rows=hidden[~mask].float()
    dimensions=[(h//merge,w//merge) for t,h,w in grids.tolist() if t==1 and not h%merge and not w%merge]
    if len(dimensions)!=12 or sum(h*w for h,w in dimensions)!=len(image_rows):
        raise ValueError('Qwen prefill did not return the four-by-three native camera grids')
    images=image_rows.split([h*w for h,w in dimensions],dim=0)
    blocks=[]
    for index,columns in zip(CURRENT_IMAGE_INDICES,VIEW_COLUMNS,strict=True):
        height,width=dimensions[index]
        pixel_grid=images[index].reshape(height,width,HIDDEN_SIZE).permute(2,0,1)
        blocks.append(F.adaptive_avg_pool2d(pixel_grid[None],(8,columns))[0].permute(1,2,0))
    grid=torch.cat(blocks,dim=1).reshape(64,HIDDEN_SIZE)
    pooled=torch.stack([image_rows.mean(0), text_rows.mean(0), hidden[-1].float()])
    return torch.cat((grid,pooled),dim=0)


class QDrivePrefix:
    """One resident native backbone. A published planning expert is never loaded."""

    def __init__(self, device='cuda:0', weights=WEIGHTS):
        import torch

        activate()
        from qwen_drive import QwenDriveForPlanning

        self.device=torch.device(device)
        model=QwenDriveForPlanning.from_pretrained(str(weights),dtype=torch.bfloat16,planner=None,
                                                  attn_implementation='sdpa',local_files_only=True)
        # The author wrapper constructs an expert for other modes. This one has
        # no released planner weights and is discarded before device transfer.
        del model.planning_expert
        self.model=model.to(self.device).eval().requires_grad_(False)
        self.processor=model.processor
        self.merge=model.config.image_spatial_merge_size
        self.image_token=model.config.vlm_config.image_token_id
        if model.config.vlm_config.text_config.hidden_size!=HIDDEN_SIZE or model.config.num_history_points!=16:
            raise ValueError('Unexpected released Qwen-Drive backbone contract')

    def prepare(self,scene):
        if (scene.instruction_text is not None or scene.history.shape!=(16,3) or
            scene.history_velocity.shape!=(16,2) or scene.history_acceleration.shape!=(16,2) or
            any(len(v)!=4 for v in scene.views.values())):
            raise ValueError('Expected native three-camera, four-frame causal scene and generated navigation prompt')
        return self.processor(scene,with_reasoning=False,device='cpu')

    def native_hidden(self,inputs):
        import torch

        ids=inputs['input_ids'].to(self.device)
        pixels=inputs['pixel_values'].to(self.device)
        grids=inputs['image_grid_thw'].to(self.device)
        outputs=self.model.vlm.model(input_ids=ids,pixel_values=pixels,image_grid_thw=grids,
                                    mm_token_type_ids=self.model._modality_ids(ids),use_cache=True)
        return outputs

    def from_inputs(self,inputs,*,return_hidden=False):
        import torch

        ids=inputs['input_ids'][0].to(self.device)
        grids=inputs['image_grid_thw']
        end=[self.processor.im_end_id,*self.processor.newline_ids]
        if ids[-len(end):].tolist()!=end:
            raise ValueError('Direct planning must end at the closed empty assistant turn')
        with torch.inference_mode():
            native=self.native_hidden(inputs)
            hidden=native.last_hidden_state[0]
            features=pool_prefix(hidden,ids,grids,self.image_token,self.merge)
            result={'prefix':features.to(torch.float16).cpu().numpy(),
                    'prompt_tokens':len(ids),'image_tokens':int((ids==self.image_token).sum()),
                    'image_grid_thw':grids.cpu().numpy().astype(np.int16)}
            if return_hidden:
                result['native']=native
            return result

    def encode(self,scene,*,return_hidden=False):
        return self.from_inputs(self.prepare(scene),return_hidden=return_hidden)|observation_arrays(scene)
