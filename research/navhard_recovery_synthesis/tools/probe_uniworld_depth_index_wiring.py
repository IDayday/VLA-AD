"""CPU-only synthetic wiring check; does not run the model or establish real-data leakage."""
import ast,copy,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];path=root/'repos/UniWorldVLA/models/depth_encoder.py';tree=ast.parse(path.read_text());matches=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='rebuild_depth_embeddings'];assert len(matches)==1
module=ast.Module(body=[matches[0]],type_ignores=[]);ast.fix_missing_locations(module)
class TorchStub:
 @staticmethod
 def cat(seq,dim=0): return np.concatenate(seq,axis=dim)
namespace={'torch':TorchStub};exec(compile(module,str(path),'exec'),namespace);fn=namespace['rebuild_depth_embeddings']
class Stub: enable_context=True;enable_dynamic=True
x={'prev_1s_context_attended':np.zeros((1,2,1)), 'prev_2s_context_attended':np.zeros((1,2,1)), 'next_context_attended':np.zeros((1,2,1)), 'prev_1s_dynamic_attended':np.zeros((1,9,1)), 'prev_2s_dynamic_attended':np.zeros((1,9,1)), 'next_dynamic_attended':np.zeros((1,8,1)),'index':1}
y=copy.deepcopy(x);y['next_dynamic_attended'][0,1,0]=123.;a=fn(Stub(),x);b=fn(Stub(),y);assert a['dynamic_attended'].shape==b['dynamic_attended'].shape==(1,1,1) and float(a['dynamic_attended'][0,0,0])==0 and float(b['dynamic_attended'][0,0,0])==123
out={'status':'confirmed_synthetic_index_wiring','index':1,'next_feature_index_changed':1,'changed_selected_feature':True,'training_or_test_used':False,'scope':'Extracted original rebuild_depth_embeddings function, synthetic numpy inputs and equivalent concatenate only; does not establish actual timestamps, enabled flags, attention influence or output leakage.'};dest=root/'operations/navhard_baseline_selection_20261125/UNIWORLD_SYNTHETIC_DEPTH_INDEX_PROBE.json';dest.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
