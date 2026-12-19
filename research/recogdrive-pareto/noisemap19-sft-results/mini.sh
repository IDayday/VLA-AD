source dlc.sh
export QUICK_IL=1
python - <<'PY'
import os,numpy as np,pathlib
p=pathlib.Path(os.environ['P1'])
done=np.memmap(pathlib.Path(os.environ['FEATURE_LOCAL'])/'done.dat',mode='r',dtype='uint8',shape=103288)
split=np.load(p/'design/split.npy')
for k,n in enumerate((8192,1024)):
 col=np.flatnonzero(done[split==k])[:n]
 assert len(col)==n
 with (p/('mini-train.npy' if not k else 'mini-val.npy')).open('xb') as f:np.save(f,col)
PY
bash launch.sh 0,1,2,3,4,5,6,7 28140 B "$P1/il-B" --probe --init il >"$P1"/mini-B.log 2>&1 & bp=$!
bash launch.sh 8,9,10,11,12,13,14,15 28141 D0 "$P1/il-D0" --probe --init il >"$P1"/mini-D0.log 2>&1 & dp=$!
wait $bp
wait $dp
