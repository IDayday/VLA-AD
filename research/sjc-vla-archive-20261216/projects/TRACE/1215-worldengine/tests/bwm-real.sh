set -eu
source tests/run_env.sh
while ! test -s "$WE_ASSETS/navtrain/assets/$unit/video_scene_dict.pkl" || ! test -s "receipts/downloads/79df1f853d428813b14f7e04959d24d2a0045c9b8f7df448665c71aba71110a8.json";do sleep 10;done
args=(--tokens "$anchor" --attempts 2 --out work/first-bwm)
stage/bin/we bwm "${args[@]}" --validate
stage/bin/we bwm "${args[@]}"
stage/bin/we bwm "${args[@]}" --publish
