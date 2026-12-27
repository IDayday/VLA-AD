"""Private annotation packets. No trajectories or map geometry go to Git."""
import numpy as np
from panels import output


def packets(panel, arm, epoch, positions, packs):
    # Two witnessed commands picked before seeing any policies' outcomes.
    rng=np.random.default_rng(330318)
    selected=[]
    for i in positions:
        req=rng.choice(np.flatnonzero(panel.support[i]),2,replace=False)
        selected.append(2*req+rng.integers(2,size=2))
    # Stable private assignments per checkpoint. No arm or request is displayed.
    def order(i):
        return np.random.default_rng([330319,int(i),epoch,ord(arm[0])]).permutation(2)
    traces=np.stack([packs[int(i)]['tracks'][selected[j][order(i)]]
                     for j,i in enumerate(positions)])
    # Merge only by a separate CPU job after all panels in a wave have arrived.
    folder=output()/'private'/'packet-input'/arm
    folder.mkdir(parents=True,exist_ok=True)
    tmp=folder/f'{epoch:02}.part'
    with tmp.open('wb') as f:
        np.savez_compressed(f,tracks=traces,slots=np.stack([selected[j][order(i)]
                  for j,i in enumerate(positions)]),positions=positions,
                  **{f'map_{j}':packs[int(i)]['outlines'] for j,i in enumerate(positions)})
    tmp.replace(folder/f'{epoch:02}.npz')


def combine(epoch):
    from panels import save_json
    base=output()/'private'
    labels=['D0',*'ABCDEF']
    data=[]
    for a in labels:
        with np.load(base/'packet-input'/a/f'{0 if a=="D0" else epoch:02}.npz') as z:
            data.append({k:z[k] for k in z.files})
    n=len(data[0]['positions'])
    order=np.random.default_rng([330320,epoch]).permutation(n*len(data))
    dest=base/'review'/f'epoch{epoch:02}'
    dest.mkdir(parents=True,exist_ok=True)
    mapping=[]
    rows=['pair,first_speed,first_lateral,second_speed,second_lateral,distinct,uncertain,notes']
    for idx,num in enumerate(order):
        model,j=divmod(int(num),n)
        obj=data[model]
        pair=f'pair{idx:04}'
        with (dest/(pair+'.npz')).open('wb') as f:
            np.savez_compressed(f,xy_speed=obj['tracks'][j],lane_outlines=obj[f'map_{j}'])
        mapping.append(dict(pair=pair,arm=labels[model],position=int(obj['positions'][j]),
                            slots=obj['slots'][j].tolist()))
        rows.append(pair+',,,,,,,')
    save_json(base/'mapping'/f'epoch{epoch:02}.json',mapping)
    # Each reviewer makes a copy. Do not overwrite a completed response on resume.
    for r in ('one','two'):
        try:
            with (dest/f'blank-{r}.csv').open('x') as f:
                f.write('\n'.join(rows)+'\n')
        except FileExistsError:
            pass
    return dict(epoch=epoch,pairs=len(rows)-1,reviewers_assigned=0)
