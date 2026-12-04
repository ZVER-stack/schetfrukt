import csv,hashlib,json,random,sys,os,argparse
from collections import Counter
from pathlib import Path
import torch
from PIL import Image,ImageOps
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'project'))
from crop_refiner import transform,REFINER_CLASSES,create_model

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=BASE/'training-data');parser.add_argument('--output',type=Path,default=BASE/'refiner');parser.add_argument('--hardcases',action='store_true');args=parser.parse_args()
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(20261205)
 torch.hub.set_dir(str(BASE/'torch-cache'))
 from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
 pretrained=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).eval()
 model=create_model();model.features.load_state_dict(pretrained.features.state_dict());model.eval()
 for p in model.features.parameters():p.requires_grad=False
 records=[]
 for p in sorted((args.data/'images/train').glob('*.jpg')):
  im=Image.open(p).convert('RGB');w,h=im.size
  labels=(args.data/'labels/train'/(p.stem+'.txt')).read_text().splitlines()
  if not labels:records.append((p.name,7,transform(im)));continue
  boxes=[]
  for line in labels:
   c,x,y,bw,bh=map(float,line.split());x1,y1,x2,y2=(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h
   dx=(x2-x1)*.06;dy=(y2-y1)*.06
   crop=im.crop((max(0,int(x1-dx)),max(0,int(y1-dy)),min(w,int(x2+dx+.5)),min(h,int(y2+dy+.5))))
   records.append((p.name,int(c),transform(crop)));boxes.append((x1,y1,x2,y2))
  # Include leaf/table/background crops only from the newly inspected training photos.
  if p.name.startswith('new-'):
   rng=random.Random(p.name)
   for trial in range(30):
    cw,ch=w*.22,h*.22;x=rng.uniform(0,w-cw);y=rng.uniform(0,h-ch)
    if any(max(0,min(x+cw,b[2])-max(x,b[0]))*max(0,min(y+ch,b[3])-max(y,b[1]))>0 for b in boxes):continue
    records.append((p.name,7,transform(im.crop((int(x),int(y),int(x+cw),int(y+ch))))))
    if trial>6:break
 look=json.loads((BASE/'lookalikes.json').read_text(encoding='utf-8'))
 reserved={3,4,7,13,14,15,22,23,38,39}
 if args.hardcases:reserved={3,4,7,13,14,15,22,23,39}
 categories={'mango':4,'pomegranate':5,'peach':6,'lemon':7}
 target_ids={'/m/0fldg':4,'/m/0jwn_':5,'/m/0dj6p':6,'/m/09k_b':7}
 selected={r['file'].removeprefix('negative-').removesuffix('.jpg'):(i,r) for i,r in enumerate(look) if i not in reserved and (not args.hardcases or i!=32)}
 bbox={}
 with (BASE/'raw/validation-boxes.csv').open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   if r['ImageID'] in selected and r['LabelName'] in target_ids and r['IsDepiction']=='0':bbox.setdefault(r['ImageID'],[]).append(r)
 for key,(idx,row) in selected.items():
  p=BASE/'lookalikes'/row['file'];im=Image.open(p).convert('RGB');w,h=im.size
  cls=categories[row['suggested'][0]];records.append((p.name,cls,transform(im)))
  for b in bbox.get(key,[]):
   x1,x2,y1,y2=[float(b[k]) for k in ['XMin','XMax','YMin','YMax']]
   crop=im.crop((int(x1*w),int(y1*h),max(int(x1*w)+1,int(x2*w)),max(int(y1*h)+1,int(y2*h))))
   records.append((p.name,target_ids[b['LabelName']],transform(crop)))
 if args.hardcases:
  user=json.loads((BASE/'user-annotations.json').read_text(encoding='utf-8'))
  for name,row in user['auxiliary_crops'].items():
   im=Image.open(BASE/'user-cases'/name).convert('RGB');dw,dh=row['size']
   for c,x1,y1,x2,y2 in row['boxes']:
    for padding in [.02,.08,.15]:
     dx=(x2-x1)*padding;dy=(y2-y1)*padding
     crop=im.crop((max(0,int((x1-dx)/dw*im.width)),max(0,int((y1-dy)/dh*im.height)),min(im.width,int((x2+dx)/dw*im.width)),min(im.height,int((y2+dy)/dh*im.height))))
     records.append((name,int(c),transform(crop)))
 print('crops',len(records),'classes',Counter(REFINER_CLASSES[c] for _,c,_ in records),flush=True)
 features=[]
 with torch.inference_mode():
  for start in range(0,len(records),32):
   inp=torch.stack([r[2] for r in records[start:start+32]])
   features.append(model.avgpool(model.features(inp)).flatten(1))
   if start%320==0:print('features',start,'/',len(records),flush=True)
 X=torch.cat(features);y=torch.tensor([r[1] for r in records]);del records,features,pretrained
 # Fixed training schedule. This loss is diagnostic only; there is no crop-level
 # validation split masquerading as an independent evaluation.
 rng=torch.Generator().manual_seed(20261205)
 train=torch.randperm(len(y),generator=rng)
 counts=torch.bincount(y,minlength=8).float();weights=(counts.sum()/counts.clamp_min(1)).sqrt();weights/=weights.mean()
 optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=.002,weight_decay=.03)
 model.classifier.train();journal=[]
 for epoch in range(100):
  order=train[torch.randperm(len(train),generator=rng)];total=0.
  for start in range(0,len(order),128):
   index=order[start:start+128];logits=model.classifier(X[index]);loss=torch.nn.functional.cross_entropy(logits,y[index],weight=weights,label_smoothing=.05)
   optimizer.zero_grad();loss.backward();optimizer.step();total+=loss.item()*len(index)
  journal.append({'epoch':epoch+1,'train_loss':total/len(y)})
  if (epoch+1)%20==0:print(journal[-1],flush=True)
 model.eval();out=args.output;out.mkdir(exist_ok=True)
 torch.save({'classes':list(REFINER_CLASSES),'state_dict':model.state_dict(),'input_size':224,'source_weights':'MobileNet_V3_Small_Weights.IMAGENET1K_V1'},out/'crop-refiner.pt')
 (out/'training.json').write_text(json.dumps({'crops':len(y),'class_counts':{REFINER_CLASSES[i]:int(n) for i,n in enumerate(counts)},'reserved_lookalike_indices':sorted(reserved),'epochs':journal,'validation':'Classifier trained on training crops only. Whole pipeline will be selected on new real validation; no held-out test is used.'},indent=2),encoding='utf-8')
 print('SAVED',out/'crop-refiner.pt',flush=True)
