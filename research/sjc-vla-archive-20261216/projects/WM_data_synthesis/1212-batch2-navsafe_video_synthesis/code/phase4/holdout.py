"""Compact independent audit; the review boards omit all automatic scores."""
from PIL import Image, ImageDraw
from cohort import WORK, REC, read, lines


def main():
    ids=read(REC/'freeze.json')['blind_order']
    rows={r['sample_id']:r for r in lines(WORK/'cohort.jsonl') if r['split']=='blind'}
    assert set(ids)==set(rows)
    for start in range(0,len(ids),8):
        sheet=Image.new('RGB',(1344,4*378),'#102128')
        draw=ImageDraw.Draw(sheet)
        for i,key in enumerate(ids[start:start+8]):
            row=rows[key]
            left,top=i%2*672,i//2*378
            refs=' '.join(a['ref'] for a in row['actors'])
            draw.text((left+4,top+2),f"B{start+i+1:02}   {row['category']}   {refs}   {row['event']}",fill='white')
            folder=WORK/'pixels'/key
            cams=read(folder/'metrics.json')['cameras']
            with Image.open(folder/'board.jpg') as board:
                for j in range(min(len(cams)+1,3)):
                    crop=board.crop((0,j*160,896,(j+1)*160))
                    sheet.paste(crop.resize((636,117)),(left,top+17+j*118))
                if len(cams)==1:
                    sheet.paste(board.crop((0,320,896,576)).resize((412,118)),(left,top+253))
        sheet.save(REC/f'blind-{start}.jpg',quality=95)


if __name__=='__main__':
    main()
