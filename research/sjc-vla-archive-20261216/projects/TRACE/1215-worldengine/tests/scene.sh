set -eu
source tests/run_env.sh
until test -f "$WE_ASSETS/navtrain/assets/$unit/video_scene_dict.pkl" && test -f "$WE_ASSETS/navtrain/configs/$unit.yaml" && test -f receipts/downloads/79df1f853d428813b14f7e04959d24d2a0045c9b8f7df448665c71aba71110a8.json; do sleep 10; done
stage/bin/we convert navtrain --tokens "$anchor" --out work/conversion
stage/bin/we drive --split navtrain --scene "work/conversion/$anchor.pkl" --planner stage/examples/constant_speed.py --steps 8 --native --out work/first-drive
