"""Load only vision_model keys and verify the entire InternVL tower strictly."""
import sys, os, hashlib, json, types, importlib, torch
from pathlib import Path
from safetensors import safe_open
def tower(a):
    root = a.model
    pkg = types.ModuleType('internvl_local26')
    pkg.__path__ = [str(root)]
    sys.modules[pkg.__name__] = pkg
    module = importlib.import_module(pkg.__name__+'.modeling_intern_vit')
    config = json.loads((root/'config.json').read_bytes())['vision_config']
    config['use_flash_attn']=False
    net=module.InternVisionModel(module.InternVisionConfig(**config))
    with safe_open(str(root/'model.safetensors'),framework='pt',device='cpu') as f:
        weights={k[len('vision_model.'):]:f.get_tensor(k) for k in f.keys() if k.startswith('vision_model.')}
    net.load_state_dict(weights,strict=True)
    net=net.eval().bfloat16()
    digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode())
    for k,v in net.state_dict().items():
        digest.update(k.encode())
        digest.update(v.contiguous().reshape(-1).view(torch.uint8).numpy())
    return net,digest.hexdigest()
if __name__=='__main__':
    sys.path.insert(0,os.environ['J'])
    import pack26
    if sys.argv[1]=='test':
        from types import SimpleNamespace
        model,key=tower(SimpleNamespace(model=Path(os.environ['VISION'])))
        print(key,model.config.patch_size)
        with torch.inference_mode():
            print(pack26.encode(model.float(),torch.zeros(1,3,252,420),'internvl').shape)
    else:
        pack26.load_vision=tower
        pack26.main()
