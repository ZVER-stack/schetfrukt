"""Import human corrections by replacement and mine verified training negatives."""
import json,shutil,zipfile,hashlib,os,sys,collections
from pathlib import Path
BASE=Path(__file__).resolve().parent
OUT=BASE/'round3';DATA=OUT/'data';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(BASE/'project'))
import torch,yaml
from ultralytics.utils import torch_utils
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch_utils.NUM_THREADS=4
from core import Detector,Settings
from metrics import iou
from PIL import Image,ImageDraw
if __name__=='__main__':
    archive=Path(r'C:/Users/andre/Downloads/job_4798699_annotations_2026_12_04_19_34_05_ultralytics yolo detection 1.0.zip')
    shutil.copytree(BASE/'trusted-data',DATA,ignore=shutil.ignore_patterns('*.cache'))
    shutil.copy2(archive,OUT/'human-cvat-export.zip')
    with zipfile.ZipFile(archive) as z:
        names=yaml.safe_load(z.read('data.yaml'))['names'];assert [names[i] for i in range(4)]==['apple','banana','pear','orange']
        for n in [1,2,3,4,5,6,8]:
            name=f'case-{n}';label=f'labels/train/{name}.txt'
            content=z.read(label).decode() if label in z.namelist() else ''
            for line in content.splitlines():
                c,x,y,w,h=map(float,line.split());assert c==int(c) and 0<=c<4 and w>0 and h>0 and x-w/2>=-.00001 and y-h/2>=-.00001 and x+w/2<=1.00001 and y+h/2<=1.00001
            (DATA/f'labels/train/{name}.txt').write_text(content)
            shutil.copy2(BASE/f'user-cases/{name}.jpg',DATA/f'images/train/{name}.jpg')
    model=Detector(BASE/'final/fruit-real-scenes.pt',Settings(image_size=640,confidence=.1))
    negatives=[p for p in (DATA/'images/train').glob('*.jpg') if not (DATA/'labels/train'/p.with_suffix('.txt').name).read_text().strip()]
    crops=[]
    for path in sorted(negatives):
        photo=Image.open(path).convert('RGB');boxes,_=model.predict(photo)
        selected=[]
        for box in sorted(boxes,key=lambda r:-r['confidence']):
            x1,y1,x2,y2=box['xyxy']
            if min(x2-x1,y2-y1)<24 or any(iou(box['xyxy'],b['xyxy'])>.4 for b in selected):continue
            selected.append(box)
            if len(selected)==2:break
        for index,box in enumerate(selected):
            x1,y1,x2,y2=box['xyxy'];dx=(x2-x1)*.18;dy=(y2-y1)*.18
            region=[max(0,int(x1-dx)),max(0,int(y1-dy)),min(photo.width,int(x2+dx+.5)),min(photo.height,int(y2+dy+.5))]
            name=f'hard-negative-{path.stem}-{index}.jpg';photo.crop(region).save(DATA/'images/train'/name,quality=95)
            (DATA/'labels/train'/Path(name).with_suffix('.txt')).write_text('')
            crops.append({'image':name,'parent':path.name,'region':region,'mining_box':box,'truth':'Verified negative parent, no target class; not pseudo-positive labels.'})
    # The user explicitly identified this fruit as pomegranate. Crops avoid the
    # annotated apple above it; the whole basket remains quarantined as ambiguous.
    basket=Image.open(BASE/'user-cases/case-7.jpg').convert('RGB')
    for index,region in enumerate([[.66,.625,.81,.74],[.68,.64,.79,.73]]):
        xy=[int(region[i]*([basket.width,basket.height]*2)[i]) for i in range(4)]
        name=f'user-pomegranate-negative-{index}.jpg';basket.crop(xy).save(DATA/'images/train'/name,quality=95)
        (DATA/'labels/train'/Path(name).with_suffix('.txt')).write_text('')
        crops.append({'image':name,'parent':'case-7.jpg','region':xy,'truth':'User-identified pomegranate; no apple annotation.'})
    previous=(BASE/'trusted-data/train-weighted.txt').read_text().splitlines()
    weighted=[DATA/'images/train'/Path(line).name for line in previous]
    weighted.extend([DATA/'images/train/case-3.jpg']*12)
    for row in crops:weighted.extend([DATA/'images/train'/row['image']]*2)
    (DATA/'train-weighted.txt').write_text('\n'.join(str(p.resolve()).replace('\\','/') for p in weighted)+'\n')
    (DATA/'data.yaml').write_text(yaml.safe_dump({'path':str(DATA.resolve()),'train':'train-weighted.txt','val':'images/train','names':['apple','banana','pear','orange']},sort_keys=False))
    proof={'human_archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'replacement_cases':[1,2,3,4,5,6,8],
         'whole_basket':'Excluded: partially hidden citrus/green fruit identity remains uncertain. Lower-right pomegranate is not apple.',
         'train_unique':len(list((DATA/'images/train').glob('*.jpg'))),'train_weighted':len(weighted),'mined_negative_crops':crops,
         'evaluation':'87 development val retained; 13 prior test photos remain excluded from train and are now known regression, not a new independent test.'}
    (OUT/'provenance.json').write_text(json.dumps(proof,indent=2));print(json.dumps({k:v for k,v in proof.items() if k!='mined_negative_crops'}),flush=True)
    tiles=[]
    for row in crops:
        im=Image.open(DATA/'images/train'/row['image']).convert('RGB');im.thumbnail((150,115));tile=Image.new('RGB',(170,150),'white');tile.paste(im,((170-im.width)//2,0));ImageDraw.Draw(tile).text((3,118),row['parent'][:24],fill='black');tiles.append(tile)
    if tiles:
        grid=Image.new('RGB',(170*6,150*((len(tiles)+5)//6)),'#ddd')
        for i,tile in enumerate(tiles):grid.paste(tile,((i%6)*170,(i//6)*150))
        grid.save(OUT/'negative-crop-review.jpg')
