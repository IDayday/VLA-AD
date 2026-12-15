"""Generate a compact self-contained reference inventory for a prepared batch."""
import argparse,base64,html,io,json
from collections import Counter
from pathlib import Path
from PIL import Image,ImageOps
from extension_appearance import BANK,CROPS
from prepare_inputs import TASK,BATCH1

NAMES=dict(car_1='深蓝色紧凑车',car_2='橙色皮卡',taxi='粉色轿车',robot='白色配送机器人',coco_robot='红色配送机器人',
           dog='金色犬',horse='马',pig='猪',pedestrian='行人',worker='施工人员',cone='交通锥',barrier='安全隔离栏',
           cargo='掉落的床垫',bike='自行车骑行者',no_left_turn='禁止左转',no_right_turn='禁止右转',no_u_turn='禁止掉头',
           commons_0='银色紧凑轿车',commons_6='浅银色三门车',commons_10='灰色两厢车',commons_19='红色跨界车',
           commons_28='蓝色家用轿车',commons_30='白色皮卡',commons_43='红色两厢车',commons_52='白色 SUV',commons_59='银色轿车',
           front_0='银色轿车正面',front_1='深灰色厢式车',front_2='白色紧凑车正面',front_3='白色 SUV 正面',
           side_0='灰色轿车侧面',side_1='银色 SUV 侧面',side_2='深灰色 SUV 侧面',
           rider_0='深色衣着骑手',walker_0='灰衣行人',walker_1='蓝衣行人',cc_extra_0='黄衣骑行者',
           cc_extra_3='棕色犬',cc_extra_8='德国牧羊犬',old_tyre='旧轮胎',wooden_crate_01='木箱',
           plastic_crate_01='塑料筐',cardboard_box_01='纸箱',barrel_03='蓝色桶',trashbag='垃圾袋',metal_trash_can='金属垃圾桶')
ESC=html.escape


def read(path):return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('prepared',type=Path)
    args=parser.parse_args()
    root=args.prepared.resolve()
    stats=read(root/'appearance.json')
    bank=read(root/'asset-inventory.json')
    props=read(BANK/'models.json')
    robots={'robot':read(BATCH1/'inputs/references/manifest.json')['robot'],
            'coco_robot':read(TASK/'inputs/references/manifest.json')['coco_robot']}
    add=read(root/'extension-audit.json')
    used=Counter()
    for group in add['extension_categories'].values():used.update(group['assets'])
    cards=[]
    for k,asset in sorted(bank.items(),key=lambda item:-stats['after'][item[0]]):
        with Image.open(asset['path']) as image:
            thumb=image.convert('RGB')
            if k in CROPS:thumb=thumb.crop(CROPS[k])
            if k=='car_2':thumb=thumb.crop((0,56,263,275))
            thumb.thumbnail((420,250),Image.Resampling.LANCZOS)
            buffer=io.BytesIO();thumb.save(buffer,format='JPEG',quality=86,optimize=True)
        data=base64.b64encode(buffer.getvalue()).decode()
        url='';author=''
        if k in props:
            origin='Poly Haven · 三维模型';url=props[k]['source'];author=', '.join(props[k]['authors'])
        elif k in robots or asset['origin']=='commons_cc0':
            origin='Wikimedia Commons'
            record=robots.get(k,asset)
            url=record.get('upstream') or record.get('page') or record['source']
            author=record['author']
        elif k=='bike' or asset['origin']=='nuplan_train_crop':
            origin='nuPlan 训练录像'
        elif k.startswith('no_'):origin='项目自制标志'
        else:origin='团队参考图'
        source=f'<a href="{ESC(url)}">{origin} ↗</a> · CC0' if url else origin
        tags=' '.join(c for c,hist in stats['by_category'].items() if k in hist)
        old=stats['after'][k]-used[k]
        cards.append(f'<article data-tags="{tags}" data-extra="{int(used[k]>0)}"><img alt="{NAMES[k]}" src="data:image/jpeg;base64,{data}">'
                     f'<div><h3>{NAMES[k]}</h3><b>{stats["after"][k]:,} 次</b><p>前 20 类 {old:,}　新增 8 类 {used[k]:,}</p>'
                     f'<small>{source}<br>{ESC(author)}</small></div></article>')
    options=''.join(f'<option>{c}</option>' for c in stats['by_category'])
    title='7,000 条编辑输入的参考素材'
    head=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1200px;padding:26px;color:#172d38;background:#f2f6f6;font:16px/1.65 system-ui,sans-serif}}
h1{{font-size:clamp(24px,4vw,38px);margin:6px 0}}h3,p{{margin:0}}b,a,em{{color:#086957}}em{{font-style:normal;font-weight:700}}
nav{{position:sticky;top:0;background:#f2f6f6;padding:14px 0}}select{{font:inherit;border-radius:6px;padding:4px 12px}}
main{{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(216px,1fr))}}article{{background:white;border-radius:12px;overflow:hidden}}
img{{width:100%;height:156px;object-fit:contain;background:#e3e8ed;display:block}}article div{{padding:12px 16px}}
article p,small{{font-size:13px}}small{{color:#52636d;overflow-wrap:anywhere}}footer{{padding:20px 0}}
</style><em>第二批合成数据　/　生成前核查</em><h1>{title}</h1>
<p>共 {len(bank)} 份参考素材，含 {stats['distinct_vehicles']} 种车辆外观。按场景中的对象计数，同一对象出现在多台相机中只算一次。</p>
<p>图中展示给模型的外观提示。三维道具先渲染为参考图，最终画面还需经过视频生成和质量检查。</p>
<nav><label>显示范围　<select id="pick"><option>全部素材</option><option>新增 8 类用到的素材</option>{options}</select></label>　<span id="amount"></span></nav>
<main>"""
    suffix="""</main><footer>筛选只改变展示范围。每张卡片的次数均按 7,000 条清单统计，含新旧素材。含内部训练素材，仅供项目组核查。</footer>
<script>
const pick=document.getElementById('pick')
function show(){
 let count=0
 document.querySelectorAll('article').forEach(el=>{
  el.hidden=pick.selectedIndex===0?false:pick.selectedIndex===1?el.dataset.extra!=='1':!el.dataset.tags.split(' ').includes(pick.value)
  if(!el.hidden)count++
 })
 document.getElementById('amount').textContent=count+' 份'
}
pick.onchange=show
show()
</script></html>"""
    output=TASK/'records/extension-reference-gallery.html'
    output.write_text(head+''.join(cards)+suffix)
    print('GALLERY',len(cards),output.stat().st_size)


if __name__=='__main__':main()
