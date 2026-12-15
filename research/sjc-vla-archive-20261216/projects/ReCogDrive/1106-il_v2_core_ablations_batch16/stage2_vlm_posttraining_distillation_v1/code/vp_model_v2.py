"""Same student function, with exact frozen pre-language cache reuse."""
from vp_model_v1 import *
class Reader(Reader):
    def one(self,row,raw=True):
        path=ROOT/'cache/language_inputs/cases'/row['token']/'COMPLETE.json'
        if path.exists() and raw:
            d=read(path);assert d['status']=='COMPLETE_EXACT_FROZEN_LANGUAGE_INPUT' and d['index']==row['global_index']
            item=super().one(row,raw=False);item['features']={'_language_prefix':torch.load(d['array']['path'],map_location='cpu',weights_only=True,mmap=True)};return item
        return super().one(row,raw)
class Model(Model):
    def hidden(self,features):
        if '_language_prefix' not in features:return super().hidden(features)
        inputs={k:v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in features['_language_prefix'].items()}
        with torch.autocast('cuda',enabled=False):h=self.backbone.model.language_model(**inputs).hidden_states[-1].float()
        return h,inputs
