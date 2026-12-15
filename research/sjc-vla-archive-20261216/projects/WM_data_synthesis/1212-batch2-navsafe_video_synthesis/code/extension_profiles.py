"""Derive optional supplemental searches without changing the frozen source index."""
from itertools import islice
from pathlib import Path
import argparse,json
from extension_windows import TASK,ROOT
from geometry import save_json


def write(folder,name,rows):
    folder.mkdir(exist_ok=True,parents=True)
    destination=folder/(name+'.jsonl')
    if destination.exists():raise FileExistsError(destination)
    with destination.open('w') as out:
        for row in rows:out.write(json.dumps(row)+'\n')
    save_json(folder/'summary.json',{name:{'missing':125}})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path,help='new directory for the supplemental profiles')
    args=p.parse_args()
    base=ROOT/'windows'
    junctions={json.loads(line)['token'] for line in (TASK/'inputs/junction-source-windows.jsonl').open()}
    with (base/'V-9.jsonl').open() as file:
        write(args.output/'intersections','V-9',(r for r in map(json.loads,file)
              if r['token'] in junctions and r['speed']<9.8))
    highway=[]
    with (base/'V-5.jsonl').open() as file:
        for i,row in enumerate(map(json.loads,file)):
            v=row['speed']
            if v>=7 and row['progress_m']>5.3*v and row['command']==1:
                cost=abs(11-v)+row['nearby'].get('vehicle',0)*.27+.6*(i>13400)+i/35000
                highway.append((cost,dict(row,speed_profile=True)))
    highway.sort(key=lambda pair:pair[0])
    write(args.output/'highway','V-5',(row for cost,row in highway))
    with (base/'I-1.jsonl').open() as file:
        write(args.output/'props-index','I-1',(dict(json.loads(line),prop_bank=True) for line in islice(file,1150,5350)))


if __name__=='__main__':main()
