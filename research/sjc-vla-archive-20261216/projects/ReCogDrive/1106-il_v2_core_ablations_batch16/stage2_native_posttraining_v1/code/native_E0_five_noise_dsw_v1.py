"""Independent initial-policy parity on eight real contexts and all five noises."""
from native_common_v1 import *
import fcntl
if __name__=='__main__':
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('E0_five_noise_DSW');import torch,numpy as np
        from native_model_v3 import head,Reader
        from transformers.feature_extraction_utils import BatchFeature
        from b13_common import seed
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.device_count()==1
        model=head().eval().requires_grad_(False);reader=Reader();data=read(ROOT/'manifests/DATA_V1.json');meta=read(NV/'resources/DATA.json');rows=[*data['real'][:3],*[data['real'][j] for j in data['hard_offsets'][:3]],*[dict(meta['rows'][i],domain='REAL') for i in meta['indices']['TUNE'][:2]];checks=[]
        for row in rows:
            h,aux,_=reader.batch([row]);h=h.cuda();aux=aux.cuda();pop='TUNE' if row['global_index'] in set(meta['indices']['TUNE']) else 'TRAIN'
            source=read(IL/f'predictions/{pop}'/row['token']/'COMPLETE.json');expected=np.load(source['artifact']['path'])['trajectories'];errors=[]
            for n in range(5):
                torch.manual_seed(seed(row['token'],n));torch.cuda.manual_seed_all(seed(row['token'],n))
                with torch.no_grad():plan=model.get_action(h,BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20])),deterministic=False)['pred_traj'][0].cpu().numpy()
                error=float(abs(plan-expected[n]).max());assert error<2e-4;errors.append(error)
            checks.append(dict(index=row['global_index'],token=row['token'],population=pop,errors=errors))
        save(ROOT/'acceptance/E0_FIVE_NOISE_DSW_V1.json',dict(status='PASS_NATIVE_E0_ORIGINAL_IL_EIGHT_CONTEXTS_ALL_FIVE_NOISES',scenes=8,checks=checks,maximum_error=max(max(r['errors']) for r in checks),same_original_IL_state=True))
        print('NATIVE_E0_ALL_FIVE_NOISE_PARITY_PASS',flush=True)
