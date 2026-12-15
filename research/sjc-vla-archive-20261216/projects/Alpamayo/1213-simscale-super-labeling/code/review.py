"""Five diagnostic cases at most. Export only those frames for human inspection."""
from base import *
from collections import defaultdict
from PIL import Image
import csv
def choose(cases,tests):
    for i,test in enumerate(tests):
        options=[x for x in cases if test(x)]
        if options:
            return min(options,key=lambda x:sha(('42:'+x.get('token',x['parent'])).encode())),i,len(options)
    raise ValueError('no eligible case')
def main():
    old=read(DATA/'a64.json')
    facts=read(DATA/'motion.json')
    rows=list(csv.DictReader((DATA/'screen.csv').open()))
    short={r['token']:r for r in rows if r['horizon']=='4'}
    long={r['token']:r for r in rows if r['horizon']=='6.4'}
    groups={g:[r for r in short.values() if r['group']==g] for g in 'ABC'}
    selected=[]
    def pick(g,title,tests):
        r,i,n=choose(groups[g],tests)
        selected.append((title,r['token'],i,n))
    pick('A','长短对照',[
        lambda r:r['speed_check']=='opposite' and long[r['token']]['speed_check']=='match',
        lambda r:r['action']!=long[r['token']]['action'] and long[r['token']]['speed_check']=='match',
        lambda r:r['action']!=long[r['token']]['action'],lambda r:True])
    pick('B','动作告警',[lambda r:r['stop_up']=='True',lambda r:r['speed_check']=='opposite' and r['trend']=='up',lambda r:r['speed_check']=='opposite',lambda r:True])
    pick('B','同向对照',[lambda r:r['speed_check']=='match' and r['trend']=='down' and r['lead']=='True' and r['lead_missing']=='False',
       lambda r:r['speed_check']=='match' and r['trend']=='down',lambda r:r['speed_check']=='match',lambda r:True])
    pairs=list(csv.DictReader((DATA/'pairs.csv').open()))
    pair,i,n=choose(pairs,[lambda p:p['both_corrections']=='True' and p['same']=='True',lambda p:p['both_corrections']=='True',
          lambda p:p['same']=='True' and all(facts[p[k]]['nav']==1 for k in ('left','right')),lambda p:True])
    for k,title in [('left','同父 · 左偏转'),('right','同父 · 右偏转')]:selected.append((title,pair[k],i,n))
    assert len(selected)==len({x[1] for x in selected})==5
    overview=Image.new('RGB',(960,5*182),'white')
    info=[]
    for j,(label,t,index,n) in enumerate(selected):
        d=read(WORK/'pilot'/(t+'.json'))
        r=short[t];m=facts[t]
        paths=d['camera_paths_by_frame'][-1]
        for col,path in enumerate(paths[:3]):
            with Image.open(path) as im:
                overview.paste(im.convert('RGB').resize((320,178),Image.Resampling.LANCZOS),(320*col,182*j))
        info.append(dict(label=label,token=t,rule=index,eligible=n,text=r['text'],
            longer=old[t]['coc']['chain_of_causation'] if t in old else '',paths=paths[:3],
            speeds=m['speeds'],yaw=m['yaw'],road=m.get('road_delta'),lead=m.get('car_distance')))
    overview.save(DATA/'review.jpg',quality=90)
    dump(DATA/'review.json',info)
    for d in info:print(d['label'],d['token'],d['text'],d['longer'],d['speeds'][::2],d['yaw'][-1],d['road'],d['lead'])
if __name__=='__main__':main()
