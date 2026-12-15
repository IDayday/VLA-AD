"""Build the training-only interpreter from the host PPU stack and project libraries."""
from pathlib import Path
import sysconfig
import venv
task=Path(__file__).resolve().parents[1]
env=task/'work/ppu-venv'
venv.EnvBuilder(with_pip=False,symlinks=True).create(env)
target=env/'lib/python3.12/site-packages'
skip=('deepspeed','peft','datasets','bitsandbytes','transformer_engine','flash_attn','flash-attn','apex','pyarrow','onnxruntime')
for src in (task/'vendor/extra',task.parent/'public/envs/alpamayo-drivers-ppu22/lib/python3.12/site-packages',Path(sysconfig.get_paths()['purelib'])):
    for p in src.iterdir():
        if p.name.startswith(skip) or p.name.startswith('.') or (p.suffix=='.pth' and p.name!='distutils-precedence.pth') or p.name in ('__pycache__','bin','include'): continue
        dest=target/p.name
        if not dest.is_symlink() and not dest.exists(): dest.symlink_to(p,target_is_directory=p.is_dir())
