set -eu
export CUDA_VISIBLE_DEVICES=10
bash run.sh generate smoke --rank 0 --world 256
source "$X/live-env.sh"
env_live
export CUDA_VISIBLE_DEVICES=''
python -Bu "$P/noisemap24-intent-results/code/check_live.py"
