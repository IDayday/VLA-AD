"""Use selected NAVTRAIN base units and publish generated scenarios to the caller's output."""
from pathlib import Path
import os,sys,argparse,subprocess,json,random
from omegaconf import OmegaConf
root=Path(os.environ['WORLDENGINE_ROOT'])
eng=root/'source/projects/BWM/scripts/generation_general'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokens',nargs='+',required=True,help='NAVTRAIN tokens listed in the reconstruction metadata')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seed',type=int,default=20261122)
    p.add_argument('--attempts',type=int,default=None,help='optional limit per task')
    p.add_argument('--validate',action='store_true')
    p.add_argument('--publish',action='store_true')
    args=p.parse_args();out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    configs=json.loads((root/'manifests/navtrain-configs.json').read_text())
    idx={t:k for k,r in configs.items() for t in r['tokens']}
    raw=root/'data/raw'; db=raw/'nuplan/dataset/nuplan-v1.1'
    sources=out/'base_assets';sources.mkdir(exist_ok=True)
    for token in args.tokens:
        if token not in idx:raise ValueError('No NAVTRAIN reconstruction for token: '+token)
        key=idx[token];target=Path(os.environ['WE_ASSETS'])/'navtrain/assets'/key
        if not (target/'video_scene_dict.pkl').is_file():raise FileNotFoundError(target)
        dest=sources/(configs[key]['log']+'-'+token)
        if not dest.is_symlink():dest.symlink_to(target)
        if dest.resolve()!=target.resolve():raise FileExistsError(dest)
    subset=out/'scenes.yaml';config=out/'config.yaml'
    spec=dict(scenario_name='variants',data_type='navtrain',scene_filter_path=str(subset),
              output_dir=str(out/'staging'),log_dir=str(out/'logs'),publish_root=str(out/'published'),
              digitaltwin_data_root=str(sources),openscene_data_root=str(raw/'openscene-v1.1'),
              checkpoint=str(Path(os.environ.get('WE_CHECKPOINT_ROOT',root/'data/alg_engine/ckpts'))/'nuplan.ckpt'),
              scenario_builder=dict(data_root=str(db/'trainval'),map_root=str(raw/'nuplan/dataset/maps'),sensor_root=str(db/'sensor_blobs')))
    if args.attempts is not None:
        if args.attempts<=0:raise ValueError('attempts must be positive')
        spec['generation']=dict(tasks={k:dict(max_attempts=args.attempts,max_success=1) for k in ['goal_conditional_copy_with_noise','intent_attack_with_goal_selection']})
    for dest,payload in [(subset,dict(tokens=args.tokens)),(config,spec),(out/'seed.yaml',dict(seed=args.seed))]:
        value=OmegaConf.to_yaml(OmegaConf.create(payload))
        if dest.exists() and dest.read_text()!=value:raise FileExistsError('Choose an empty output for a changed configuration')
        dest.write_text(value)
    sys.path.insert(0,str(eng))
    if args.publish:
        subprocess.run([sys.executable,'-B',str(eng/'publish_scenarios.py'),'--config',str(config)],check=True,cwd=out)
        return
    import torch,numpy as np
    random.seed(args.seed);torch.manual_seed(args.seed);np.random.seed(args.seed)
    import pipeline_w_opt
    # nuPlan ego_pose velocities are vehicle-relative. BWM positions/agents use
    # translated global axes. Match the rotation used in SimEngine's extract_traffic.
    from data_loaders import database_loader
    raw_features=database_loader.compute_features
    def world_features(builder,vector_data):
        ego=vector_data.data['ego']
        heading=ego[:,2]
        c,s=np.cos(heading),np.sin(heading)
        for start in (3,5):
            x,y=ego[:,start:start+2].copy().T
            ego[:,start]=c*x-s*y
            ego[:,start+1]=s*x+c*y
        return raw_features(builder,vector_data)
    # Control run with unmodified velocity fields.
    original=pipeline_w_opt.convert_scene_tensor_wrapper_to_scenario_description
    def convert(*a,**kw):
        descriptions=original(*a,**kw)
        for item in descriptions.values():
            m=item['metadata']
            unit=idx[m['scenario_token']]
            if m['log_name']!=configs[unit]['log']:raise ValueError('mismatched log for asset')
            m['digitaltwin_asset_id']=unit
        return descriptions
    pipeline_w_opt.convert_scene_tensor_wrapper_to_scenario_description=convert
    os.chdir(out)
    result=pipeline_w_opt.main(['--config',str(config)]+(['--validate-config'] if args.validate else []))
    if result:raise SystemExit(result)
    if not args.validate and not list((out/'staging').glob('*/*.pkl')):raise SystemExit('No variants passed the upstream filter.')
if __name__=='__main__':main()
