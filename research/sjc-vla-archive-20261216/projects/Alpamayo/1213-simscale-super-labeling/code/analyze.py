"""Conservative text screens, with explicit denominators and unscored cases."""
from base import *
from collections import Counter, defaultdict
import re, statistics, csv, math, itertools, tempfile

RANGE=re.compile(r'\b\d+(?:\.\d+)?\s*(?:[-–—]|to)\s*(\d+(?:\.\d+)?)\s*(?:seconds?\b|s\b)',re.I)
UP=r'^(?:accelerat(?:e|ing)|speed(?:ing)? up|increase (?:the )?speed|pick up speed)\b'
DOWN=r'^(?:decelerat(?:e|ing)|slow(?:ing)? down|brak(?:e|ing)|reduce (?:the )?speed)\b'
STOP=r'^(?:stop|come to a stop|bring .* to a stop)\b'
KEEP=r'^(?:maintain|keep) (?:the |a |current |steady |constant |same )*speed\b'
LAT=re.compile(r'^(?P<verb>turn|steer|nudge|veer|shift|move|merge|bear|change lanes?|make a|take a|slightly turn|slightly steer|correct|drift|adjust)(?:\s+(?:the|to|a|slight|slightly|sharply|wheel|steering|vehicle|toward|towards|lane|lanes|more|bit|car|back|position)){0,6}\s+(?P<side>left|right)\b')
LEAD=r'\b(?:lead(?:ing)? (?:vehicle|car|truck|suv|van|bus)|(?:car|vehicle|truck|van|suv|bus) (?:directly )?(?:in front|ahead))\b'
RED=r'\bred (?:traffic |stop )?(?:light|signal)s?\b'
VRU=r'\b(?:pedestrians?|cyclists?|bicyclists?|bicycles?|walkers?)\b'
def norm(text):
    return ' '.join(text.lower().strip().rstrip('.').split())
def flag(pat,text):
    return bool(re.search(pat,text))
def describe(d,x,horizon):
    c=d['coc']
    text=c['chain_of_causation']
    s=norm(text)
    action=next((k for k,pat in [('up',UP),('down',DOWN),('stop',STOP),('steady',KEEP)] if flag(pat,s)),'other')
    side=LAT.search(s)
    lat=side['side'] if side else ''
    kind=side['verb'] if side else ''
    yaw=x['yaw'][-1]
    # Unambiguous net rotation is a screen. A nudge and a return may have zero net yaw.
    turn='left' if yaw>12 else 'right' if yaw< -12 else ''
    trend=x['trend']
    explicit=action in ('up','down')
    strong=trend in ('up','down')
    speed_check='na'
    if strong and explicit:speed_check='match' if trend==action else 'opposite'
    stop_up=bool(action=='stop' and trend=='up' and min(x['speeds'][1:])>.5)
    keep_change=bool(action=='steady' and strong)
    lat_check=('same' if turn==lat else 'opposite') if turn and lat else 'na'
    if kind.startswith('turn') or kind in ('make a','take a','slightly turn'):steering='turn'
    elif kind:steering='adjust'
    else:steering=''
    elapsed=lambda s:any(float(y)>horizon for y in RANGE.findall(s))
    lead,red,vru=[flag(p,s) for p in (LEAD,RED,VRU)]
    sim=x['group']!='A'
    # Restrict route corrections to small road angle, shrinking heading error and straight commands.
    correction=sim and x['nav']==1 and abs(x['road_delta'])<6 and abs(x['yaw0'])>=6 and abs(x['yaw4'])<abs(x['yaw0'])-3
    case=dict(group=x['group'],main=x['main'],token=x['token'],parent=x['parent'],horizon=horizon,
        seed=d['seed'],attempts=d['generation_attempts'],text=text,words=len(s.split()),action=action,
        trend=trend,speed_check=speed_check,stop_up=stop_up,keep_change=keep_change,
        v0=x['speeds'][0],v4=x['speeds'][-1],yaw4=yaw,rotation=turn,side=lat,steering=steering,
        lat_check=lat_check,correction=correction,turn_on_correction=correction and steering=='turn',
        chain_overtime=elapsed(text),any_overtime=elapsed(' '.join(z for z in c.values() if z)),
        motion_overtime=elapsed(c['ego_vehicle_motion_analysis'] or ''),
        only_chain=sum(bool(z) for z in c.values())==1,
        lead=lead,red=red,vru=vru,lead_missing=sim and lead and not x['near_car'],
        red_missing=sim and red and not x['red_t0'],recover=x.get('recover',False),
        late_speed=x.get('late_speed'),road_delta=x.get('road_delta'),car_distance=x.get('car_distance'))
    return case
def count(rows):
    n=len(rows)
    if not n:return {'n':0}
    out={'n':n,'words_median':statistics.median(r['words'] for r in rows),
         'unique':len({norm(r['text']) for r in rows})}
    for key in ['stop_up','keep_change','turn_on_correction','correction','only_chain','chain_overtime','any_overtime','motion_overtime','lead','red','vru','lead_missing','red_missing','recover']:
        out[key]=sum(r[key] for r in rows)
    for key in ['action','trend','speed_check','lat_check','side','steering','attempts']:
        out[key]=dict(Counter(str(r[key]) for r in rows))
    for trend in ('up','down'):
        sub=[r for r in rows if r['trend']==trend]
        out[trend]=dict(n=len(sub),actions=Counter(r['action'] for r in sub))
    out['speed_compared']=sum(r['speed_check']!='na' for r in rows)
    out['dir_compared']=sum(r['lat_check']!='na' for r in rows)
    out['direction_known']=sum(bool(r['rotation']) for r in rows)
    out['early_warning']=sum(r['speed_check']=='opposite' or r['stop_up'] or r['keep_change'] or r['turn_on_correction'] or r['chain_overtime'] for r in rows)
    return out
def paired_a(a4,a64):
    orig={r['token']:r for r in a64}
    paired=[(r,orig[r['token']]) for r in a4 if r['seed']==orig[r['token']]['seed']]
    matched=[(r,t) for r,t in paired if 'na' not in (r['speed_check'],t['speed_check'])]
    return dict(n=len(paired),same_chain=sum(norm(r['text'])==norm(t['text']) for r,t in paired),
        same_action=sum((r['action'],r['side'])==(t['action'],t['side']) for r,t in paired),
        speed_both=len(matched),speed_table=Counter(r['speed_check']+'_'+t['speed_check'] for r,t in matched),
        short_only=sum(r['speed_check']!='na' and t['speed_check']=='na' for r,t in paired),
        long_only=sum(t['speed_check']!='na' and r['speed_check']=='na' for r,t in paired),
        new_overtime=sum(r['any_overtime'] and not t['any_overtime'] for r,t in paired),
        removed_overtime=sum(not r['any_overtime'] and t['any_overtime'] for r,t in paired),
        action_changes=Counter(t['action']+'>'+r['action'] for r,t in paired if r['action']!=t['action']))
def paired_c(rows):
    parent=defaultdict(list)
    for r in rows:parent[r['parent']].append(r)
    pairs=[]
    for p,group in sorted(parent.items()):
        if len(group)!=2:continue
        l,r=sorted(group,key=lambda x:x['rotation'])
        assert (l['rotation'],r['rotation'])==('left','right')
        n=int(bool(l['side']))+int(bool(r['side']))
        pairs.append(dict(parent=p,left=l['token'],right=r['token'],same=norm(l['text'])==norm(r['text']),sides=n,
            both_match=l['side']=='left' and r['side']=='right',direction_flip=n==2 and l['side']!=r['side'],
            both_corrections=l['correction'] and r['correction'],opposite_speed={l['trend'],r['trend']}=={'up','down'}))
    return pairs,dict(n=len(pairs),sides=Counter(str(p['sides']) for p in pairs),**{k:sum(p[k] for p in pairs) for k in ['same','both_match','direction_flip','both_corrections','opposite_speed']})
def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def main():
    roster=read(DATA/'roster.json')
    inputs=read(DATA/'motion.json')
    old=read(DATA/'a64.json')
    rows=[]; archive=[]; errors=[]; a64=[]
    for r in roster:
        token=r['token'];x=inputs[token]
        p=WORK/'pilot'/(token+'.json')
        if not p.exists():continue
        d=read(p)
        assert (d['token'],d['group'])==(token,r['group'])
        assert x['token']==token and x['parent']==r['parent']
        if 'error' in d:
            assert d['conditioning']['future_trajectory_steps']==40 and d['error']
            errors.append(dict(**d,parent=r['parent']))
            continue
        assert d['parent']==r['parent']
        assert seed(token)+d['generation_attempts']-1==d['seed']
        c=d['conditioning']
        assert c['future_trajectory_steps']==40 and c['history_trajectory_steps']==16 and c['future_trajectory_time_range_s']==[0.1,4.0]
        assert not c['future_camera_frames_consumed'] and c['camera_frame_count']==4
        assert d['camera_ids']==[0,1,2,3,5,6] and len(d['camera_paths_by_frame'])==4 and all(len(ps)==6 for ps in d['camera_paths_by_frame'])
        assert set(d['coc'])=={'critical_components_analysis','ego_vehicle_motion_analysis','trajectory_analysis','chain_of_causation'}
        assert d['coc']['chain_of_causation'].strip() and d['raw_text']
        if r['group']=='A':
            ref=old[token]
            assert ref['camera_paths_by_frame']==d['camera_paths_by_frame']
            assert ref['conditioning']['future_trajectory_steps']==64 and ref['conditioning']['camera_time_offsets_s']==c['camera_time_offsets_s']
            a64.append(describe(ref,x,6.4))
        else:assert all('/'+token+'/' in path and '/'+r['partition']+'/' in path for f in d['camera_paths_by_frame'] for path in f)
        rows.append(describe(d,x,4))
        archive.append(d)
    g={k:[r for r in rows if r['group']==k] for k in 'ABC'}
    snap={k:count(v) for k,v in g.items()}
    snap.update(A64=count(a64),A_pair=paired_a(g['A'],a64))
    cpairs,snap['C_pair']=paired_c(g['C'])
    snap['strata']={main:count([r for r in g['B'] if r['main']==main]) for main in sorted(set(r['main'] for r in g['B']))}
    snap['errors']=len(errors)
    snap['missing']=len(roster)-len(rows)-len(errors)
    if snap['missing'] or not (REC/'inference.json').exists():
        dump(REC/'partial.json',snap)
        print('partial',len(rows),len(errors))
        return
    inf=read(REC/'inference.json')
    assert inf['failed']==len(errors) and inf['n']==len(roster) and len({r['token'] for r in archive+errors})==len(roster)
    dump(DATA/'errors.json',errors)
    save_csv(DATA/'screen.csv',rows+a64)
    save_csv(DATA/'pairs.csv',cpairs)
    with (DATA/'labels4.jsonl').open('w') as f:
        for d in archive: print(json.dumps(d,ensure_ascii=False),file=f)
    dump(REC/'metrics.json',snap)
    print('final',len(rows),len(errors))
if __name__=='__main__':main()
