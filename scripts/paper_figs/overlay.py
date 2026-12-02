import json,sys,os
from PIL import Image,ImageDraw
D='/data/project/2026summer/defect-seg-benchmark/03_data/pose_transfer'
def overlay(unit,fname,W=600):
    a=json.load(open(f'{D}/{unit}/annotations.json'))
    im=[i for i in a['images'] if os.path.basename(i['file_name'])==fname][0]
    img=Image.open(f'{D}/{unit}/images/{fname}').convert('RGB')
    sc=W/img.width
    img=img.resize((W,round(img.height*sc)),Image.LANCZOS)
    ov=Image.new('RGBA',img.size,(0,0,0,0)); d=ImageDraw.Draw(ov)
    for an in a['annotations']:
        if an['image_id']!=im['id']: continue
        for seg in an['segmentation']:
            pts=[(seg[i]*sc,seg[i+1]*sc) for i in range(0,len(seg),2)]
            d.polygon(pts,fill=(255,0,0,70)); d.line(pts+[pts[0]],fill=(255,0,0,255),width=3)
    return Image.alpha_composite(img.convert('RGBA'),ov).convert('RGB')
if __name__=='__main__':
    out=sys.argv[1]
    for unit in sys.argv[2:]:
        a=json.load(open(f'{D}/{unit}/annotations.json'))
        ims=a['images'][:6]
        print(unit,[(i['file_name'],i['width'],i['height']) for i in ims[:3]], type(a['annotations'][0]['segmentation']))
        tiles=[overlay(unit,os.path.basename(i['file_name']),300) for i in ims]
        h=max(t.height for t in tiles)
        sheet=Image.new('RGB',(300*len(tiles),h),'white')
        for k,t in enumerate(tiles): sheet.paste(t,(300*k,0))
        sheet.save(f'{out}/sheet_{unit}.jpg')
