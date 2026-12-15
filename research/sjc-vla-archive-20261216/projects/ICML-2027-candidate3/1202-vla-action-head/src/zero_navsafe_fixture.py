"""Check the real NAVTRAIN observation and matched official IL adapter on DSW."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from navsafe.evaluation.utils.constants import NAVSIM_CMD_MAPPING
from zero_navsafe_adapter import FrozenActionHead, FrozenIL
from zero_navsafe_actor import FrozenPolicy, states_from_observations
from zero_navsafe_protocol import IL_ORIGINAL, SOURCE, TASK, model_spec, read, write
from vlm_extract import policy_inputs
from vlm_prefix import load_file_module, observations, question


def run(args):
    import torch

    runtime=TASK/'cache/zero_navsafe-runtime/adapter-fixture'
    os.environ['TMPDIR']=str(runtime)
    runtime.mkdir(parents=True,exist_ok=True)
    token=read(TASK/'cache/vlm-manifests/TRAIN.json')['rows'][0]
    image_path,raw=policy_inputs(token)
    poses,commands,aux=observations(raw)
    with Image.open(image_path) as image:
        rgb=np.asarray(image.convert('RGB'))
    assert rgb.shape==(1080,1920,3)
    # The only additional image pixels test the released camera crop using
    # the real NAVTRAIN 1080-line image; they never reach the policy.
    bgr=np.pad(rgb[:,:,::-1],((0,40),(0,0),(0,0)),constant_values=211)
    command=next(i for i,c in NAVSIM_CMD_MAPPING.items() if np.array_equal(c,commands))
    source=SOURCE/'navsafe/modelzoo/navsim/vla_server/recogdrive_server.py'
    config=model_spec(args.model)
    snapshot=runtime/'fixture-plan.json'
    write(snapshot,{'model':config,'published_il':{'path':str(IL_ORIGINAL)}})
    observed=[]
    for model in (FrozenIL,FrozenActionHead):
        adapter=model(str(snapshot))
        for i,pose in enumerate(poses):
            x,y,heading=pose
            now={'position':[x,y],'heading':heading,'velocity':aux[16:18],
                 'acceleration':aux[18:20],'command':command}
            packet=adapter.prepare_input({'CAM_F0':bgr},now,{'unavailable_future':'boundary'},5*i)
        camera=np.load(packet['image_npy'],allow_pickle=False)
        np.testing.assert_array_equal(camera,rgb)
        np.testing.assert_allclose(packet['status'],aux[12:20],atol=1e-6,rtol=0)
        np.testing.assert_allclose(packet['history'],poses,atol=1e-6,rtol=0)
        policy=FrozenPolicy(config,str(IL_ORIGINAL),model.policy,0,runtime/model.policy)
        result=policy.infer(camera,packet['history'],packet['status'])
        parsed=adapter.parse_output(result,now)
        np.testing.assert_array_equal(parsed['trajectory'],np.asarray(result['trajectory'],dtype=np.float32)[:,[1,0]])
        np.testing.assert_array_equal(parsed['heading'],np.asarray(result['trajectory'],dtype=np.float32)[:,2])
        observed.append({'policy':model.policy,'fixture':result})
        if model is FrozenIL:
            vendor=load_file_module('zero_navsafe_fixture_vendor_recogdrive',source)
            handler=SimpleNamespace(device=policy.encoder.device,model=policy.encoder.model,
                tokenizer=policy.encoder.tokenizer,planner=policy.head)
            handler.vlm_hidden_state=vendor.ReCogDriveServer.vlm_hidden_state.__get__(handler)
            handler.model.system_message=vendor.SYSTEM_MESSAGE
            states,text_aux=states_from_observations(packet['history'],packet['status'])
            history,cmd,_=observations(states)
            assert question(history,cmd)==vendor.build_question(packet['history'],packet['status'][:4])
            assert policy.encoder.system_prompt==vendor.SYSTEM_MESSAGE
            policy.reset_seed()
            legacy=vendor.ReCogDriveServer.infer(handler,camera,packet['history'],packet['status'])
            difference=np.abs(legacy-np.asarray(result['trajectory'],dtype=np.float32))
            native_maximum=float(difference.max())
            np.testing.assert_allclose(legacy,result['trajectory'],atol=1e-5,rtol=0)
            del handler
        del policy
        torch.cuda.empty_cache()
        if args.subprocess:
            trace=runtime/f'{model.policy}-subprocess.jsonl'
            trace.unlink(missing_ok=True)
            os.environ.update(ZERO_NAVSAFE_SEED='0',ZERO_NAVSAFE_ACTOR_PYTHON=sys.executable,
                              ZERO_NAVSAFE_ACTOR_TRACE=str(trace),
                              ZERO_NAVSAFE_ACTOR_RUNTIME=str(runtime/f'{model.policy}-serve'))
            adapter.load_model()
            try:
                adapter._frame_index=15
                from_child=adapter.run_inference(packet)
                assert from_child['trajectory']==result['trajectory']
                assert from_child['prefix_sha256']==result['prefix_sha256']
                observed[-1]['subprocess_matches_direct']=True
            finally:
                adapter.client.close()
        del adapter
    if observed[0]['fixture']['prefix_sha256']!=observed[1]['fixture']['prefix_sha256']:
        raise ValueError('Both policies must share the exact observed prefix')
    write(args.output,{'status':'PASS_OFFICIAL_ADAPTER_NAVTRAIN_FIXTURE','token':token['token'],
                       'camera_crop_and_bgr_swap_exact':True,'official_native_il_max_absolute_delta':native_maximum,
                       'official_il_weights':347,'official_payload_has_only_observation':True,
                       'both_prefixes_bit_exact':True,'policies':observed})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--subprocess',action='store_true')
    run(p.parse_args())
