"""Offline interactive audit drawn from the saved labels, map and object trajectories."""
from common import *
import math,numpy as np,shapely
from collections import defaultdict
from event_motion import actor_pose
from geometry import LABEL_TIME,Scene,ego_rectangle
from shapely.geometry import LineString
import argparse

def distribution(rows):
    if not (REC/'label-audit.json').exists():return ''
    audit=read(REC/'label-audit.json')
    stats=audit['overall']
    if len(rows)!=stats['edits']:return ''
    p=stats['paired']
    names={'I-3':'其他交通事件','C-2':'侧面碰撞','C-10':'逆行事故','V-2':'未让行','R-3':'微出行工具',
        'R-2':'自行车','V-11':'逆向行驶','R-4':'动物','C-9':'单车事故','V-10':'不安全汇入','C-7':'正面碰撞',
        'V-1':'红灯与停车标志','C-5':'路口事故','C-6':'驶离道路','V-8':'违规转向','R-1':'行人','C-4':'多车事故',
        'V-4':'鲁莽驾驶','C-8':'倒车事故','I-2':'施工区域','V-7':'未保持车道','C-3':'侧面剐蹭','V-6':'跟车过近',
        'V-9':'堵塞路口','I-1':'道路障碍','C-1':'追尾','V-5':'超速','V-3':'不安全变道'}
    def row(rank):
        c=rank['category'];r=audit['category'][c];n=r['n']
        data=(f"{rank['mean_ds']:.2f}",n,r['edits'],r['sources'].get('real',0),r['sources'].get('relabel',0),
              r['new']['turns'],r['lateral'],r['rejoined'],f"{r['new']['stops']/n:.1%}",f"{r['planned_mass']:.2%}")
        cells=''.join(f'<td>{v}</td>' for v in data)
        return f'<tr><td>{c}　{names[c]}</td>{cells}</tr>'
    body=''.join(row(x) for x in read(RANK)['ranking'])
    return f"""
    <article class="stats"><h2>相同场景换一条专家轨迹</h2>
    <p>保留底片、时刻和插入对象的 {p['n']:,} 条样本中，末段近停从 {p['prior']['stops']:,} 条降至 {p['new']['stops']:,} 条，净转向超过 30° 从 {p['prior']['turns']} 条增至 {p['new']['turns']} 条。此处比较离线监督标签，模型得分仍待训练后复测。</p>
    <h2>28 类新增训练候选</h2>
    <p>共 {stats['n']:,} 条。其中 {stats['edits']:,} 条待世界模型生成，另外 {stats['n']-stats['edits']:,} 条使用实录画面。预计采样占比仅适用于这批候选，视频质检后会重新归一化。</p>
    <div style="overflow:auto"><table><thead><tr><th>类别</th><th>基线 DS</th><th>合计</th><th>待生成</th><th>实录</th><th>重标</th><th>转向</th><th>横移</th><th>回归</th><th>近停率</th><th>预计采样</th></tr></thead><tbody>{body}</tbody></table></div>
    <small>每个类别的基线为 10 个回合平均。近停按最后 0.5 秒平均速度低于 0.5 m/s 计算。转向按净航向变化超过 30° 统计。横移只统计明确规划的避让动作，回归是其中在 6.4 秒内重回原路线的子集。行为可以重叠。</small></article>"""

def encode(r,old):
    s=Scene(r['log'],r['index'])
    base=np.array(r['original_poses_local'])
    poses=np.array(r['poses_local'])
    region=LineString(s.world_xy(base[:,:2])).buffer(12.)
    road=s.road
    lanes=[]
    for idx in road.lane_tree.query(region,predicate='intersects'):
        lane=road.lane_rows[idx]
        clipped=region.intersection(lane.polygon)
        for p in getattr(clipped,'geoms',[clipped]):
            if p.geom_type=='Polygon':lanes.append(s.local_xy(np.array(p.exterior.coords)).round(2).tolist())
    connectors=[]
    for idx in road.connectors_tree.query(region,predicate='intersects'):
        p=road.connectors[idx]
        if p.geom_type=='Polygon':connectors.append(s.local_xy(np.array(p.exterior.coords)).round(2).tolist())
    objects=[dict(size=a['size'][:2],poses=actor_pose(a,LABEL_TIME).round(3).tolist()) for a in r['actors']]
    m=r['selected']
    return dict(id=r['sample_id'],code=r['event']['kind'],map=r['map'],raw=base.round(3).tolist(),
                now=poses.round(3).tolist(),prev=old.get(r['sample_id']),objects=objects,lanes=lanes,connectors=connectors,
                progress=round(m['progress_m'],1),end=round(m['end_mps'],2),turn=round(m['turn_deg'],1),
                score=round(m['native_metrics']['pdm_score'],3),keeper=m['native_metrics']['lane_keeping'],
                clearance=round(m['min_edit_margin_m'],2),method=m['family'])

def main():
    p=argparse.ArgumentParser();p.add_argument('selection',type=Path)
    a=p.parse_args()
    rows=list(lines(a.selection));by=defaultdict(list)
    for r in rows:by[r['event']['kind']].append(r)
    labels={'I-1':'障碍避让并回归','I-3':'故障车绕行','C-2':'路口左转','V-6':'保持跟车距离','V-1':'停止等待',
            'R-3':'微出行工具','R-4':'动物过街','V-10':'自车汇入','V-3':'自车变道','C-7':'迎面会车','I-2':'施工区侧移'}
    ids={r['id'] for r in read(ROOT/'existing-smoke/paired.json')}
    def quality(r):
        m=r['selected'];c=r['event']['kind']
        if c in ('I-1','I-3','I-2') and not m.get('maneuver'):return -1
        if c=='I-3' and abs(m['maneuver']['offset_m'])<2.5:return -1
        if c=='I-1' and not m['maneuver']['rejoined']:return -1
        if c=='V-1' and m['end_mps']>=.5:return -1
        if c=='C-2' and m['turn_deg']<45:return -1
        if c=='V-6' and m['family']!='headway':return -1
        return 4*(r['sample_id'] in ids)+.35*(r['stage3_source']=='prior_edit')+m['native_metrics']['pdm_score']+.01*min(m['progress_m'],35)
    examples=[]
    old={r['sample_id']:r['poses_local'] for r in read(SOURCE)}
    for c,title in labels.items():
        if not by[c]:continue
        row=max(by[c],key=quality)
        if quality(row)<0:continue
        examples.append(dict(encode(row,old),title=title))
    template=(Path(__file__).parent/'trajectories.html').read_text()
    payload=json.dumps(examples,ensure_ascii=False,separators=(',',':'))
    from exemplars import html
    (REC/'trajectories.html').write_text(template.replace('/*DATA*/',payload).replace('<!--STATS-->',html()+distribution(rows)))
    save_json(REC/'example-ids.json',[r['id'] for r in examples])
    print('MAP_EXAMPLES',len(examples))
if __name__=='__main__':main()
