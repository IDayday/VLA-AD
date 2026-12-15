#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
origin=/mnt/workspace/Alpamayo/public/nurec-26.10
profile=/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/alpasim-sdk20/public/nurec-26.10
export GIT_OPTIONAL_LOCKS=0
revision=$(git -C "$origin" rev-parse HEAD)
if [[ "$revision" != ffce3667841691c7fe2ca763c5c10e2949c8ca0e ]]; then
    echo "The reference NuRec checkout changed" >&2
    exit 78
fi
for file in nurec/config/version.py nurec/grpc/serve.py bazel/version/workspace_status.sh bazel/version/version_string.sh; do
    cmp --silent "$origin/$file" "$profile/$file"
done
# The SDK 2.0 build copies this checkout without .git. Supply its genuine
# workspace to the release's own version resolver, including its dirty flag.
export BUILD_WORKSPACE_DIRECTORY="$origin" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B "$task_dir/src/zero_alpa_run.py" "$@"
