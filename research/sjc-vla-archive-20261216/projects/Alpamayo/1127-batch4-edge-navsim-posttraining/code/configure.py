from pathlib import Path
from hydra import initialize_config_dir,compose
from omegaconf import OmegaConf, open_dict
import json
task=Path(__file__).resolve().parents[1]
recipe=next((task/'vendor').glob('alpamayo-recipes-*/recipes/alpamayo2edge_sft'))
jobs=('dlcdi0uff8vhciu2','dlc1vm4wlneg3r9p','dlc1jf3mkrufjx9s','dlc1y4rxu3c0eowm')
with initialize_config_dir(version_base=None,config_dir=str(recipe/'configs')):
    for i,name in enumerate(jobs,1):
        c=compose(config_name='sft_joint_nav')
        stage='expert' if i%2 else 'joint'
        with open_dict(c):
            c.model.training_stage=stage
            c.model.pretrained_model_name_or_path=str(task.parent/'public/models/Alpamayo2-Edge')
            c.paths.output_dir=str(task/'runs'/f'g{i}-r1')
            for key,split,limit in [('train_dataset','TRAIN',None),('val_dataset','TUNE',256)]:
                pre=OmegaConf.to_container(c.data[key].preprocess)
                c.data[key]={'_target_':'navsim_data.NavsimDataset','_recursive_':False,
                             'index_dir':str(task/'work/index'),'split':split,'wide':i>=3,'limit':limit,
                             'camera_pixel_bounds':'${camera_pixel_bounds}','preprocess':pre}
            c.callbacks={'audit':{'_target_':'audit_training.Audit'}}
            c.trainer.deepspeed=None
            c.trainer.gradient_accumulation_steps=4
            c.trainer.dataloader_num_workers=2
            c.trainer.dataloader_pin_memory=False
            c.trainer.eval_on_start=False
            c.trainer.logging_steps=1
            c.trainer.save_total_limit=None
            c.trainer.run_name=f'edge-navsim-b4-g{i}'
            c.trainer.ddp_find_unused_parameters=True
            c.trainer.logging_nan_inf_filter=False
        OmegaConf.save(c,task/'configs'/f'g{i}.yaml')
(task/'configs/nodes.json').write_text(json.dumps({f'g{i}':j for i,j in enumerate(jobs,1)},indent=2)+'\n')
