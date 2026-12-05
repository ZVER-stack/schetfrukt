"""Photometric and border-crop views derived strictly from verified training parents."""
import json,hashlib,random
from pathlib import Path
import numpy as np,yaml
from PIL import Image,ImageFilter
import tools.colab_curated as c

def build(root,plan,public,own_root):
 out=root/'robust-train';out.mkdir(parents=True,exist_ok=True)
 own=own_root/'own';orange=root/'orange';data=Path(json.loads((public/'plan.json').read_text())['dataset'])
 lookup={r['image']:r for r in json.loads((own/'manifest.json').read_text()) if r['split']=='train'}
 paths=(root/'train.txt').read_text().splitlines();records=[]
 for entry in plan['entries']:
  if entry['kind']=='own':r=lookup[entry['image']];ip=own/r['output'];lp=own/r['label']
  else:
   if entry['kind']=='public' and int(hashlib.sha256(entry['image'].encode()).hexdigest()[:8],16)%7:continue
   parent=orange if entry['kind']=='orange' else data;ip=parent/entry['image'];lp=parent/entry['image'].replace('images/','labels/').replace('.jpg','.txt')
  if c.sha(ip)!=entry['sha256'] or c.sha(lp)!=entry['label_sha256']:raise ValueError('Training parent changed')
  index=len(records);rng=random.Random(20261205+index);condition=['dark','blur','border-crop'][index%3]
  with Image.open(ip) as f:im=f.convert('RGB')
  labels=c.labels(lp);w,h=im.size
  if condition=='border-crop':
   left=int(w*rng.uniform(0,.12));top=int(h*rng.uniform(0,.12));right=w-int(w*rng.uniform(0,.12));bottom=h-int(h*rng.uniform(0,.12));new=[];valid=True
   for cl,x,y,bw,bh in labels:
    a=max(left,(x-bw/2)*w);b=max(top,(y-bh/2)*h);z=min(right,(x+bw/2)*w);t=min(bottom,(y+bh/2)*h)
    if z<=a or t<=b:continue
    if min(z-a,t-b)<8:valid=False;break
    new.append((cl,((a+z)/2-left)/(right-left),((b+t)/2-top)/(bottom-top),(z-a)/(right-left),(t-b)/(bottom-top)))
   if valid:im=im.crop((left,top,right,bottom));labels=new
   else:condition='blur'
  if condition=='dark':
   pixels=np.asarray(im).astype(np.float32)/255.;pixels=np.clip((pixels**rng.uniform(1.3,1.8))*rng.uniform(.4,.65),0,1);im=Image.fromarray((pixels*255+.5).astype(np.uint8))
  elif condition=='blur':im=im.filter(ImageFilter.GaussianBlur(rng.uniform(.8,1.6)*max(im.size)/640))
  im.thumbnail((640,640));ip2=out/'images/train'/f'robust-{index:04}.jpg';lp2=out/'labels/train'/f'robust-{index:04}.txt';ip2.parent.mkdir(parents=True,exist_ok=True);lp2.parent.mkdir(parents=True,exist_ok=True)
  im.save(ip2,quality=95);lp2.write_text(''.join(f'{int(cl)} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n' for cl,x,y,w,h in labels));c.labels(lp2)
  paths.append(str(ip2.resolve()));records.append({'output':ip2.relative_to(out).as_posix(),'label':lp2.relative_to(out).as_posix(),'sha256':c.sha(ip2),'label_sha256':c.sha(lp2),'parent':entry,'condition':condition})
 (out/'train.txt').write_text('\n'.join(paths)+'\n');spec=out/'data.yaml';spec.write_text(yaml.safe_dump({'path':str(out.resolve()),'train':str((out/'train.txt').resolve()),'val':str((root/'val.txt').resolve()),'names':list(c.NAMES)}))
 identity={'version':1,'base_plan_fingerprint':plan['fingerprint'],'records':records,'weighted_train_images':len(paths),'warning':'Derived training views, NOT new independent photographs. No validation, orange audit18 or organizer parents enter training.'}
 identity['fingerprint']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();c.write_json(out/'manifest.json',identity)
 print('ROBUST TRAIN:',len(records),'derived views;',len(paths),'weighted entries',flush=True)
 return spec,identity
