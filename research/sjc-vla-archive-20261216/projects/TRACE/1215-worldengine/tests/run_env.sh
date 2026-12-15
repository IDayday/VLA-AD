stage_root=$(python3 -B -c 'import json;print(json.load(open("receipts/staging.json"))["root"])')
export WE_ASSETS=$stage_root/data/sim_engine/assets WE_CHECKPOINT_ROOT=$stage_root/data/alg_engine/ckpts
export WE_WORK=$PWD/work/isolated
anchor=1fa6b58828545c76
unit=2021.10.11.08.31.07_veh-50_01576_01734-$anchor
