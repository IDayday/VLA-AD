set -euo pipefail
source dlc.sh
export PYTHONPATH="$R/code:$G:$PYTHONPATH" CUDA_VISIBLE_DEVICES=$1
port=$2
shift 2
exec torchrun --nproc_per_node=8 --nnodes=1 --master_addr=127.0.0.1 --master_port="$port" "$R/code/train.py" "$@"
