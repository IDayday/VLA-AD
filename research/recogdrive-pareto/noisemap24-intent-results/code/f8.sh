set -eu
export CUDA_VISIBLE_DEVICES=12
bash run.sh fresh generate --limit 8
bash run.sh fresh score --limit 8 --workers 8
bash run.sh fresh verify --limit 8 > "$OUT/verified-8.json"
