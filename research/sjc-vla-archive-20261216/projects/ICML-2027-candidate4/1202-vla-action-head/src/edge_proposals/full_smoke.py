"""Exercise full training objectives and the single deployed readout on true DSW observations."""
from full_fit import (OUT, POINTS, SOURCE, basis, create_model, deployed, json_file, objective, read, sha)
from edge_proposals.data import ROOT, observations
from edge_proposals.model import anchors
from edge_student.model import training_loss
import numpy as np
import torch


def main():
    device = torch.device('cuda:0')
    if torch.cuda.device_count() != 1:
        raise ValueError('DSW smoke expects one visible card')
    file = ROOT / 'fit-labels/supervision.npz'
    with np.load(file) as z:
        tokens = z['tokens'][:8].astype(str).tolist()
        batch = {key:torch.from_numpy(z[name][:8].copy()).to(device) for key,name in [('poses','proposals'),('top','selected'),('values','teacher_value'),('native','native_value')]}
    obs = observations('release','fit',tokens,device)
    batch['aux'] = obs['aux']
    full_tokens = np.load(SOURCE/'token.npy')[np.load(SOURCE/'fit-rows.npy')]
    lookup = {t:i for i,t in enumerate(full_tokens)}
    batch['gt'] = torch.tensor(np.load(SOURCE/'gt.npy')[[lookup[t] for t in tokens]],device=device)
    ids = torch.arange(8,device=device)
    a, b = basis(batch['aux'],batch['poses']), anchors(batch['aux'].cpu(),batch['poses'].cpu()).to(device)
    if not torch.allclose(a,b,atol=3e-4,rtol=3e-4): raise ValueError('Blockwise exact initialization differs')
    metrics = {}
    for method in (*POINTS,'winner','set-teacher','set-native'):
        torch.manual_seed(270991)
        model = create_model(method,a).to(device)
        batch['target'] = batch['poses'][ids,batch['top'][:,int(method=='point-v2')]]
        loss = objective(model,method,batch,ids,obs['z'],obs['query'])
        if method=='point-v1-demo':
            with torch.autocast('cuda',dtype=torch.bfloat16):
                baseline_loss=training_loss('drivor-v1',model,{**obs,'gt':batch['gt'],'teacher':batch['target']})
            if not torch.equal(loss,baseline_loss): raise ValueError('Matched teacher-swap training loss differs')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.00032);optimizer.step()
        command=deployed(model.eval(),method,obs['z'],obs['query'],obs['aux'])
        if command.shape!=(8,8,3) or not torch.isfinite(command).all(): raise ValueError('Invalid deployed commands')
        metrics[method]=[float(loss.detach()),float(norm)]
    OUT.mkdir(parents=True,exist_ok=True)
    json_file(OUT/'dsw-smoke.json',{'status':'TRUE_EDGE_FULL_OBJECTIVES_AND_COMMON_READOUT','tokens':tokens,'labels_sha256':sha(file),
              'objectives':metrics,'max_template_abs_error':float((a-b).abs().max()),'matched_teacher_swap_loss_bitwise':True,
              'device':torch.cuda.get_device_name(0)})
    print(metrics,flush=True)

if __name__=='__main__': main()
