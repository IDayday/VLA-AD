"""Exact frozen language inputs plus mask/aux, without unused old labels or IL outputs."""
from b19_common import *

class FastInputs:
    def __init__(self):
        self.cases=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/CASES.json')['cases']
    def one(self,row):
        import torch
        i=row['global_index'];case=self.cases[i];assert case['token']==row['token']
        path=VLM_SOURCE/'cache/language_inputs/cases'/row['token']/'COMPLETE.json';d=read(path)
        assert d['status']=='COMPLETE_EXACT_FROZEN_LANGUAGE_INPUT' and d['index']==i
        prefix=torch.load(d['array']['path'],map_location='cpu',weights_only=True,mmap=True)
        p=case['cache']['path'].replace('/mnt/sjc_workspace/ReCogDrive/',str(W)+'/')
        cached=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
        return dict(features={'_language_prefix':prefix},mask=cached['attention_mask'].flatten().bool(),aux=cached['aux'].float().flatten())
