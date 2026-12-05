"""Reproduce train-only full-resolution crop additions; never consume own val."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image, ImageOps

CLASSES = ['apple','banana','pear','orange','mango','pomegranate','peach','other']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(own, photos, prior, output):
    assert not output.exists(), 'Choose a new output directory.'
    folder = output/'images';folder.mkdir(parents=True)
    old = json.loads((prior/'manifest.json').read_text(encoding='utf-8'))
    assert old['classes'] == CLASSES and 'TRAIN ONLY' in old['split']
    records = []
    for row in old['records']:
        source = prior/row['image'];assert sha(source) == row['sha256']
        name = f'images/{len(records):05d}.png';shutil.copy2(source,output/name)
        records.append({**row,'image':name})
    manifest = json.loads((own/'manifest.json').read_text(encoding='utf-8'));parents=[]
    def add(crop,parent,label,origin):
        name=f'images/{len(records):05d}.png';path=output/name
        ImageOps.pad(crop.convert('RGB'),(224,224),color=(127,127,127)).save(path)
        records.append({'image':name,'class_id':label,'parent':parent,'origin':origin,'weight':1.5,'sha256':sha(path)})
    for row in manifest:
        if row['split'] != 'train':continue
        source = photos/row['image'];assert sha(source) == row['original_sha256']
        with Image.open(source) as raw: photo=ImageOps.exif_transpose(raw).convert('RGB')
        for box in row['boxes']:
            x1,y1,x2,y2=box['xyxy'];x1*=photo.width;x2*=photo.width;y1*=photo.height;y2*=photo.height
            for pad in (0,.06,.12):
                dx=(x2-x1)*pad;dy=(y2-y1)*pad
                crop=photo.crop((max(0,int(x1-dx)),max(0,int(y1-dy)),min(photo.width,int(x2+dx+.5)),min(photo.height,int(y2+dy+.5))))
                add(crop,row['image'],CLASSES.index(box['class']),'own-train-original-full-resolution')
        parents.append({'image':row['image'],'sha256':row['original_sha256'],'split':'train'})
    for name,box in [('20261204_235309',(120,2490,740,3130)),('20261204_234712',(2280,280,2820,860))]:
        row=next(row for row in manifest if row['image']==name+'.jpg');assert row['split']=='train'
        with Image.open(photos/row['image']) as raw:photo=ImageOps.exif_transpose(raw).convert('RGB')
        crop=photo.crop(box)
        for angle in (0,90,180,270):add(crop.rotate(angle,expand=True),row['image'],7,'user-confirmed-nontarget-own-train')
    result={'classes':CLASSES,'records':records,'split':'TRAIN ONLY; preserved public train + original own train','parents':parents}
    (output/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return len(records)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('own','photos','prior','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(prepare(a.own,a.photos,a.prior,a.output),'train-only crops')
