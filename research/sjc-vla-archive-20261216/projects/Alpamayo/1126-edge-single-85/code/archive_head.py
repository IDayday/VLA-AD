"""Produce a new frozen branch from accepted fitted parameters without touching the current working policy."""
import fcntl
import os
from pathlib import Path
import shutil
import tempfile

from checkpoint import TASK,ROOT,checked,digest,files,now,read,save,verify

NAME='v007-wide-residual'
PARENT='v000-wide'
FIT='f001-trajectory-residual'

def main():
    fitdir=TASK/'fits'/FIT
    fit=TASK/'work/f001-fit'
    receipt=read(fit/'ACCEPTED.json')
    bindings={'params_sha256':fit/'head.npz','recipe_sha256':fitdir/'recipe.json',
              'training_sha256':fitdir/'train.json','validation_sha256':fitdir/'validation.json',
              'implementation_sha256':fitdir/'train.py','decoder_sha256':fitdir/'calibrate.py'}
    if receipt['smoke'] or receipt['status']!='accepted' or any(receipt[k]!=digest(p) for k,p in bindings.items()):
        raise ValueError('Incomplete or incompatible fitted head')
    if receipt['train_trajectories']!=16384*3 or receipt['validation_trajectories']!=1024*3:
        raise ValueError('Wrong fit population')
    verify(PARENT)
    destination=checked(NAME)
    with (ROOT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if destination.exists():
            verify(NAME)
            if digest(destination/'policy/head.npz')!=receipt['params_sha256']:raise ValueError('Different fit already published')
            return
        src=Path(tempfile.mkdtemp(prefix='.fit-',dir=ROOT))
        try:
            # copyfile makes the new staging tree independent of read-only parent inodes.
            for sub in ('policy','manifests'):
                for original in (checked(PARENT)/sub).rglob('*'):
                    new=src/original.relative_to(checked(PARENT))
                    if original.is_dir():new.mkdir(parents=True,exist_ok=True)
                    elif original.is_file():
                        new.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copyfile(original,new)
            policy=src/'policy'
            shutil.copyfile(fit/'head.npz',policy/'head.npz')
            shutil.copyfile(fitdir/'calibrate.py',policy/'calibrate.py')
            provenance=src/'training'
            provenance.mkdir()
            for original in fitdir.iterdir():
                if original.is_file():shutil.copyfile(original,provenance/original.name)
            shutil.copyfile(fit/'ACCEPTED.json',provenance/'FIT.json')
            entry=policy/'infer_edge.py'
            s=entry.read_text()
            init="    configure(model, cfg['model'], 'wide', tuple(model.camera_ids))"
            call="        plans = [infer.trajectory(model.predict(infer.PredictionInput(**inputs,inference_seed=s))).tolist() for s in args.seeds]"
            if s.count(init)!=1 or s.count(call)!=1:raise ValueError('Unexpected parent code')
            s=s.replace(init,init+"\n    from calibrate import ResidualHead\n    calibrate = ResidualHead(HERE / 'head.npz')")
            s=s.replace(call,"""        i=locator['frame_index']
        history=infer.log(locator['raw_path'])[i-3:i+1]
        plans=[]
        for seed in args.seeds:
            prediction=model.predict(infer.PredictionInput(**inputs,inference_seed=seed))
            plan=calibrate(history,infer.trajectory(prediction))
            if plan.shape!=(8,3) or not np.isfinite(plan).all():
                raise ValueError('Invalid calibrated trajectory')
            plans.append(plan.tolist())""")
            entry.write_text(s)
            config=read(policy/'config.json')
            config.update(residual_head=FIT,head_sha256=receipt['params_sha256'],training_sensor='original',inference_sensor='wide')
            save(policy/'config.json',config)
            copied={str(p.relative_to(src)):digest(p) for p in files(src)}
            previous=read(checked(PARENT)/'CHECKPOINT.json')['sha256']
            meta=dict(id=NAME,parent=PARENT,parent_sha256=digest(checked(PARENT)/'CHECKPOINT.json'),created=now(),
                      change='在已验收前广角单轨迹上施加固定的训练侧轻量残差，保存权重和完整训练配方；验证跨视野迁移。',
                      changed_paths=sorted(k for k in previous.keys()|copied.keys() if previous.get(k)!=copied.get(k)),sha256=copied)
            save(src/'CHECKPOINT.json',meta)
            os.rename(src,destination)
            for p in destination.rglob('*'):p.chmod(0o555 if p.is_dir() else 0o444)
            destination.chmod(0o555)
        finally:
            if src.exists():shutil.rmtree(src)
    verify(NAME)
    print(NAME,digest(destination/'CHECKPOINT.json'),flush=True)
if __name__=='__main__':main()
