"""CPU-only HUGSIM build in a private env inheriting the working Torch.

This deliberately deviates from upstream Python/Torch versions. Native CUDA
imports and rendering are deferred to a separately reviewed authorized host.
"""
import argparse
import datetime
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume-existing-env', action='store_true')
    parser.add_argument('--minimal-render-deps', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    target = ROOT / 'envs/hugsim_py39'
    uv = ROOT / 'envs/backend_tools/bin/uv'
    python = target / 'bin/python'
    start = time.monotonic()
    report = {'status':'running', 'stage':'initializing', 'CPU_only':True, 'GPU_hours':0,
              'target_environment':str(target), 'commands':[], 'source_commits':{},
              'shared_conda_environment_modified':False, 'test_data_used':False,
              'upstream_environment_deviation':'Private Python3.9 environment inherits existing navsim Torch2.5.1+cu124 and torchvision0.20.1+cu124. Upstream Python3.11/Torch2.4.1+cu118 differs. Native CUDA import/render parity remains untested.'}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', CUDA_HOME='/usr/local/cuda',
               TORCH_CUDA_ARCH_LIST='8.0', TCNN_CUDA_ARCHITECTURES='80',
               MAX_JOBS='2', CMAKE_BUILD_PARALLEL_LEVEL='2', UV_CONCURRENT_BUILDS='1',
               UV_CACHE_DIR=str(ROOT/'cache/uv_hugsim_py39'), UV_SYSTEM_CERTS='true',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    def flush():
        report['wall_seconds'] = time.monotonic() - start
        (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(stage, argv, timeout=900):
        report['stage'] = stage
        item = {'stage':stage, 'argv':[str(v) for v in argv],
                'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        report['commands'].append(item);flush();print(json.dumps(item),flush=True)
        result = subprocess.run(item['argv'],env=env,cwd=ROOT,timeout=timeout)
        item.update(returncode=result.returncode,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());flush()
        result.check_returncode()
    try:
        if args.resume_existing_env:
            assert python.is_file(), 'Resume only the existing private environment'
            report['recovery_reason'] = 'jaxtyping0.2.38 requires Python>=3.10. Let the resolver select a compatible version below0.2.38 for the actual private Python3.9, then freeze installed versions.'
        else:
            assert not target.exists(), 'Do not overwrite an existing task environment'
        for name in ['HUGSIM','HUGSIM_splat','tiny-cuda-nn']:
            report['source_commits'][name] = subprocess.check_output(
                ['git','rev-parse','HEAD'],cwd=ROOT/'repos'/name,text=True).strip()
        if not args.resume_existing_env:
            run('create_private_inherited_environment',[uv,'venv','--python',
                '/root/miniconda3/envs/navsim/bin/python','--system-site-packages',target])
        before = subprocess.check_output([str(python),'-c',
            'import json,torch,sys;assert not torch.cuda.is_initialized();'
            'print(json.dumps({"python":sys.version,"torch":torch.__version__,"torch_path":torch.__file__,"CUDA_initialized":False}))'],env=env,text=True)
        report['inherited_torch'] = json.loads(before)
        assert report['inherited_torch']['torch'] == '2.5.1+cu124'
        packages = [
            'setuptools==78.1.0','wheel','packaging==24.2','ninja==1.11.1.4',
            'numpy==1.26.4','roma==1.5.2.1','plyfile==1.1',
            'imageio==2.37.0','jaxtyping<0.2.38','rich==13.9.4','tyro==0.9.2']
        if args.minimal_render_deps:
            patch = ROOT/'operations/hugsim_optional_open3d_import_patch_20261125/receipt.json'
            assert patch.is_file()
            report['optional_Open3D_patch'] = str(patch)
            report['dependency_scope'] = 'Native Gaussian checkpoint restoration/render path only. Open3D point-cloud initialization/export is optional and not installed here.'
        else:
            packages.append('open3d==0.18.0')
        run('install_private_renderer_dependencies',[uv,'pip','install','--python',python,'--index-url','https://pypi.org/simple']+packages,timeout=600)
        # A source checkout without its pinned GLM submodule cannot compile
        # the native HUGSIM gsplat fork. Fetch exactly the recorded gitlink.
        if not (ROOT/'repos/HUGSIM_splat/gsplat/cuda/csrc/third_party/glm/glm/glm.hpp').is_file():
            run('initialize_pinned_gsplat_GLM_submodule', ['git','-c','http.version=HTTP/1.1',
                '-C',ROOT/'repos/HUGSIM_splat','submodule','update','--init','--recursive','--depth','1'], timeout=300)
        report['source_commits']['HUGSIM_splat_GLM'] = subprocess.check_output(
            ['git','rev-parse','HEAD'],cwd=ROOT/'repos/HUGSIM_splat/gsplat/cuda/csrc/third_party/glm',text=True).strip()
        for name,path in [('simple_knn',ROOT/'repos/HUGSIM/submodules/simple-knn'),
                          ('hugsim_gsplat',ROOT/'repos/HUGSIM_splat'),
                          ('tinycudann',ROOT/'repos/tiny-cuda-nn/bindings/torch')]:
            run('build_'+name,[uv,'pip','install','--python',python,'--no-build-isolation','--no-deps',path])
        # tinycudann imports intentionally query the GPU; do not import it on
        # the CPU-only development host merely to check package installation.
        package_names = ['torchvision','gsplat','simple-knn','tinycudann','roma','numpy']
        if not args.minimal_render_deps:
            package_names.append('open3d')
        metadata = subprocess.check_output([str(python),'-c',
            'import json,torch,sys;from importlib.metadata import version;'
            'assert not torch.cuda.is_initialized();'
            'print(json.dumps({"python":sys.version,"torch":torch.__version__,"CUDA_initialized":False,'
            '"packages":{k:version(k) for k in '+repr(package_names)+'}}))'],env=env,text=True)
        report.update(status='passed_environment_build_only',stage='completed',installed_metadata=json.loads(metadata),
                      native_CUDA_import_test_executed=False,render_test_executed=False)
        frozen = subprocess.check_output([str(uv),'pip','freeze','--python',str(python)],env=env,text=True)
        (args.output/'installed_packages.txt').write_text(frozen)
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        flush()


if __name__ == '__main__':
    main()
