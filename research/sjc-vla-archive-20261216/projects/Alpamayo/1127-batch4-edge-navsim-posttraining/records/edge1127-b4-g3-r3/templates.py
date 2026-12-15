from pathlib import Path
from collections import defaultdict
import json
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from alpamayo2_edge.config import Alpamayo2EdgeConfig
from navsim_data import COMMANDS,load
from cache_format import TASK,OPT,CACHE,INDEX,identity

def dataset(split='train_dataset',cached=False):
    trainer=OmegaConf.load(TASK/'configs/g3.yaml')
    cfg=trainer.data[split]
    if cached: cfg._target_='cached_dataset.CachedNavsimDataset'
    model=Alpamayo2EdgeConfig.from_pretrained(str(TASK.parent/'public/models/Alpamayo2-Edge'))
    model._name_or_path=str(TASK.parent/"public/models/Alpamayo2-Edge")
    return instantiate(cfg,_partial_=True,_convert_='partial')(model_config=model)

if __name__=='__main__':
    torch.set_num_threads(1);ds=dataset(); templates={};sources={}
    for pos,(token,log,i) in enumerate(ds.rows):
        _,_,observations=load(INDEX/f'{log}.inputs.pkl')
        text=COMMANDS[observations[i][1]]
        if text not in templates:
            item=ds[pos]['tokenized_data']
            assert set(item)=={'input_ids','attention_mask','mm_token_type_ids','image_grid_thw','pixel_values','_label_components','_generation_mode'}
            item.pop('pixel_values')
            # The official prompt represents numerical history/future by fixed placeholders.
            # This metadata contains the command, camera/time labels, and placeholder tokens only.
            item['_label_components']=list(item['_label_components'])
            templates[text]=item;sources[text]=token
        if len(templates)==len(set(COMMANDS)): break
    assert set(templates)==set(COMMANDS)
    tmp=OPT/'config/nav-templates.tmp'
    torch.save(dict(identity=identity(),by_nav=templates,sources=sources),tmp);tmp.replace(OPT/'config/nav-templates.pt')
    print(sources)
