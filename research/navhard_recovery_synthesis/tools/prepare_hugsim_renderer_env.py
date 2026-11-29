"""Prepare a task-private HUGSIM renderer environment on CPU only.

Downloads and compiles the native renderer dependencies; never creates a CUDA
context, renders, trains, or modifies the shared navsim environment. The CUDA
wheel variant differs from upstream cu118 and is recorded explicitly.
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
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    target = ROOT / 'envs/hugsim_runtime'
    uv = ROOT / 'envs/backend_tools/bin/uv'
    python = target / 'bin/python'
    report = {'status': 'running', 'stage': 'initializing', 'CPU_only': True, 'GPU_hours': 0,
              'target_environment': str(target), 'commands': [], 'source_commits': {},
              'shared_conda_environment_modified': False, 'test_data_used': False,
              'official_environment_difference': 'Same Python3.11.10/Torch2.4.1/Torchvision0.19.1; use official cu124 wheels with local CUDA12 toolkit instead of upstream cu118. Native render parity remains untested.'}
    def flush():
        report['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', CUDA_HOME='/usr/local/cuda',
               TORCH_CUDA_ARCH_LIST='8.0', TCNN_CUDA_ARCHITECTURES='80',
               MAX_JOBS='2', CMAKE_BUILD_PARALLEL_LEVEL='2', UV_CONCURRENT_BUILDS='1',
               UV_CACHE_DIR=str(ROOT / 'cache/uv_hugsim'), UV_SYSTEM_CERTS='true',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    def run(stage, argv, cwd=ROOT, timeout=1100):
        report['stage'] = stage
        item = {'stage': stage, 'argv': [str(x) for x in argv], 'cwd': str(cwd),
                'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        report['commands'].append(item); flush()
        print(json.dumps(item), flush=True)
        result = subprocess.run(item['argv'], cwd=cwd, env=env, timeout=timeout)
        item['returncode'] = result.returncode
        item['ended_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        flush(); result.check_returncode()
    try:
        if args.resume_existing_env:
            assert python.is_file(), 'Resume only this existing task environment'
            report['recovery_from'] = str(ROOT / 'operations/hugsim_renderer_env_20261125T021453Z/build/summary.json')
            report['recovery_reason'] = 'Original uv CUDA wheel download timed out after1100s; pip uses HTTP1.1/direct official wheels and PyPI dependencies. No Torch version change.'
        else:
            assert not target.exists(), 'Do not replace an existing task environment'
        for repo in ['HUGSIM', 'HUGSIM_splat', 'tiny-cuda-nn']:
            report['source_commits'][repo] = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT / 'repos' / repo, text=True).strip()
        report['source_commits']['HUGSIM_vendored_simple_knn'] = {
            'repository_commit': report['source_commits']['HUGSIM'], 'path': 'submodules/simple-knn'}
        if not args.resume_existing_env:
            run('create_private_python311', [uv, 'venv', '--python',
                ROOT / 'envs/uv_python/cpython-3.11.10-linux-x86_64-gnu/bin/python3.11', target])
        run('bootstrap_task_pip', [uv, 'pip', 'install', '--python', python,
            'pip==25.2', '--index-url', 'https://pypi.org/simple'])
        wheels = json.loads((ROOT / 'operations/HUGSIM_TORCH_WHEEL_URLS_20261125.json').read_text())
        pip = [python, '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple',
               '--timeout', '300', '--retries', '5', '--progress-bar', 'off']
        run('install_official_torch_cu124_HTTP1', pip + [wheels['torch'], wheels['torchvision'],
            'numpy==1.26.4'], timeout=2400)
        run('install_renderer_python_dependencies_HTTP1', pip + [
            'setuptools==78.1.0', 'wheel', 'packaging==24.2', 'ninja==1.11.1.4',
            'numpy==1.26.4', 'roma==1.5.2.1', 'omegaconf==2.3.0', 'Pillow==11.2.1',
            'scipy==1.15.2', 'matplotlib==3.10.1', 'tqdm==4.67.1', 'einops==0.8.1',
            'plyfile==1.1', 'opencv-python==4.11.0.86', 'open3d==0.18.0',
            'imageio==2.37.0', 'pyquaternion==0.9.9', 'PyYAML==6.0.2'], timeout=1800)
        for name, path in [('simple_knn', ROOT / 'repos/HUGSIM/submodules/simple-knn'),
                           ('hugsim_gsplat', ROOT / 'repos/HUGSIM_splat'),
                           ('tinycudann', ROOT / 'repos/tiny-cuda-nn/bindings/torch')]:
            run('build_' + name, [uv, 'pip', 'install', '--python', python,
                                  '--no-build-isolation', '--no-deps', path])
        metadata = subprocess.check_output([str(python), '-c',
            "import json,torch,sys;from importlib.metadata import version;"
            "assert not torch.cuda.is_initialized();"
            "print(json.dumps({'python':sys.version,'torch':torch.__version__,'CUDA_initialized':False,"
            "'packages':{k:version(k) for k in ['torchvision','gsplat','simple-knn','tinycudann','numpy']}}))"],
            env=env, text=True)
        report['installed_metadata'] = json.loads(metadata)
        frozen = subprocess.check_output([str(uv), 'pip', 'freeze', '--python', str(python)], env=env, text=True)
        (args.output / 'installed_packages.txt').write_text(frozen)
        report.update(status='passed_environment_build_only', stage='completed',
                      render_test_executed=False, teacher_or_policy_test_executed=False)
    except Exception:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        flush()


if __name__ == '__main__':
    main()
