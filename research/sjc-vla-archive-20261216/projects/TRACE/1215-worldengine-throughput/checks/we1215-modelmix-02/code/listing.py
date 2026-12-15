import json, collections, os, pathlib
for split in ('navtrain','navtest'):
    p=pathlib.Path(os.environ['WORLDENGINE_ROOT'])
    rows=json.loads((p/f'manifests/{split}-scenes.json').read_text())
    units=collections.defaultdict(list)
    for k,r in rows.items():
        if r['max_steps']>=20 and not r.get('nuplan_recovered_frames'):
            units[r['unit']].append(k)
    options=sorted([sorted(v) for v in units.values() if len(v)>=8],key=lambda v:rows[v[0]]['vehicles_and_objects'])
    order=[len(options)*i//32 for i in range(32)]
    order[0],order[16]=order[16],order[0]
    selected=[options[i][:8] for i in order]
    print(split,len(options),len(set(order)),selected[0], rows[selected[0][0]]['unit'])
    for n in [1,2,4,8,16,32]:
        for k in [1,2,4,8]:
            (pathlib.Path('manifests')/f'{split}-{n}x{k}.txt').write_text(''.join(t+'\n' for v in selected[:n] for t in v[:k]))
