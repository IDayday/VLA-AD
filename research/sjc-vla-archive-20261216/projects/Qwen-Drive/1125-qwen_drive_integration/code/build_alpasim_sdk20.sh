#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
build="$task/work/alpasim-sdk20"
python="$task/work/env/bin/python"
export CUDA_HOME="${CUDA_HOME:-/usr/local/PPU_SDK/CUDA_SDK}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}" MAX_JOBS="${MAX_JOBS:-3}"
mkdir -p "$build/src" "$build/native"

case "${1:-}" in
    tcnn)
        source_dir="$build/src/tcnn"
        if [[ ! -f "$source_dir/bindings/torch/setup.py" ]]; then
            mkdir -p "$source_dir"
            for entry in bindings dependencies include src CMakeLists.txt; do
                cp -a "$shared/public/tools/tiny-cuda-nn-lod/$entry" "$source_dir/"
            done
        fi
        cd "$source_dir/bindings/torch"
        export TCNN_CUDA_ARCHITECTURES="${TCNN_CUDA_ARCHITECTURES:-80}"
        exec "$python" -B setup.py build_py --build-lib "$build/native" build_ext --build-lib "$build/native"
        ;;
    gsplat)
        source_dir="$build/src/gsplat"
        if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
            mkdir -p "$source_dir"
            tar -C "$shared/public/gsplat-nurec-26.10" --exclude=.git -cf - . | tar -C "$source_dir" -xf -
            patch -d "$source_dir" -p1 < "$task/code/gsplat-sdk20.patch"
        fi
        cmake -S "$source_dir" -B "$build/gsplat-v2" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$build/gsplat-install" \
            -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
            -DCMAKE_CUDA_ARCHITECTURES=80 -DPython_EXECUTABLE="$python" \
            -DTORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" \
            -DGSPLAT_BUILD_TESTS=OFF -DGSPLAT_BUILD_CAMERA_WRAPPERS=OFF \
            -DCPM_SOURCE_CACHE="$build/cpm-cache" \
            -DCPM_cccl_SOURCE="$shared/public/tools/cccl-a5630ac57111e1aaef8cfe0069ede566c3d15f60" \
            -DCPM_glm_SOURCE="$shared/public/tools/glm-2d4c4b4dd31fde06cfffad7915c2b3006402322f"
        cmake --build "$build/gsplat-v2" --parallel "$MAX_JOBS"
        exec cmake --install "$build/gsplat-v2"
        ;;
    nurec)
        source_dir="$build/public/nurec-26.10"
        mkdir -p "$build/public/tools" "$build/config/nurec-ppu"
        if [[ ! -f "$source_dir/pyproject.toml" ]]; then
            mkdir -p "$source_dir"
            tar -C "$shared/public/nurec-26.10" --exclude=.git --exclude='*.so' -cf - . | tar -C "$source_dir" -xf -
        fi
        ln -sfn "$shared/public/tools/slang-nurec-26.10" "$build/public/tools/slang-nurec-26.10"
        cp "$shared/config/nurec-ppu/"{build-native.py,slang_ppu.py} "$build/config/nurec-ppu/"
        sed -i 's/nurec-sdk22-native/nurec-sdk20-native/' "$build/config/nurec-ppu/build-native.py"
        sed -i 's|slang = project / "public/tools/slang-nurec-26.10"|slang = (project / "public/tools/slang-nurec-26.10").resolve()|' \
            "$build/config/nurec-ppu/build-native.py"
        shift
        if [[ $# -eq 0 ]]; then
            set -- nvjpeg vren camera lidar pose-calib packed-ops quaternion pose-kernels pytorch3d-knn \
                background-sampling payload-ops ppisp-legacy bilateral-grid gsplat-strategy collector
        fi
        for component in "$@"; do
            printf 'Building %s\n' "$component"
            "$python" -B "$build/config/nurec-ppu/build-native.py" "$component"
        done
        ;;
    python-ext)
        shift
        if [[ $# -eq 0 ]]; then
            set -- lietorch-e7df86554156b36846008d8ddbcc4d8521a16554 ppisp-1.3.0 \
                torch-scatter-6cf77c420f837a427b0d57965e414d68c1bd89ec
        fi
        for package in "$@"; do
            source_dir="$build/src/$(basename -- "$package")"
            if [[ ! -f "$source_dir/setup.py" ]]; then
                mkdir -p "$source_dir"
                tar -C "$shared/public/tools/$package" --exclude=.git --exclude=build -cf - . \
                    | tar -C "$source_dir" -xf -
            fi
            cd "$source_dir"
            "$python" -B setup.py build_py --build-lib "$build/native" build_ext --build-lib "$build/native"
        done
        ;;
    *)
        printf 'Usage: %s {tcnn|gsplat|nurec [components...]|python-ext [packages...]}\n' "$0" >&2
        exit 2
        ;;
esac
