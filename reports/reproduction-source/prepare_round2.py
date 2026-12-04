"""Freeze corrected training data before evaluating new real-scene holdouts."""
import json,shutil,hashlib
from pathlib import Path
import cv2,numpy as np,yaml
from PIL import Image,ImageDraw
BASE=Path(__file__).resolve().parent
OLD=BASE/'repaired-data';DEST=BASE/'training-data';DEST.mkdir(exist_ok=True)
manifest=json.loads((BASE/'new-manifest.json').read_text(encoding='utf-8'))
annotations={
 111:[[2,.045,0,.965,1]],113:[[2,.24,.12,.79,.935]],
 116:[[2,.09,.037,.887,1]],117:[[2,.18,.065,.855,.94]],118:[[2,.30,.234,.684,.865]],
 122:[[2,.23,0,.52,.408],[2,.435,.065,.80,.439],[2,.06,.21,.36,.83],[2,.127,.469,.472,.98],[2,.43,.35,.814,.95],[2,.72,.24,1,.75]],
 125:[[2,.24,.17,.535,.53],[2,.535,.17,.78,.47],[2,.735,.21,.97,.56],[2,.325,.46,.635,.86],[2,.575,.435,.857,.795]],
 127:[[2,.45,.15,.65,.69]],129:[[2,.27,.106,.56,.905],[2,.53,.02,.777,.815]],
 131:[[2,.238,.01,.675,.419],[2,.016,.3,.544,.997],[2,.535,.29,.998,.882]],
 132:[[2,.076,.065,.963,.944],[2,.076,.174,.72,.707]],
 133:[[2,.106,.094,.86,.858]],134:[[2,.21,.04,.68,.89]],
 135:[[2,.106,.45,.492,.944],[2,.43,.333,.92,.875]],137:[[2,.08,.05,.93,.91]],
 23:[[0,.091,.20,.25,.47],[0,.228,.04,.497,.43],[0,.477,.12,.624,.413],[0,.576,.043,.811,.407],[0,.741,.207,.885,.447],[0,.094,.469,.339,.815],[0,.298,.354,.534,.646],[0,.26,.626,.504,.944],[0,.663,.539,.89,.882]],
 30:[[0,.002,0,.101,.18],[0,.104,.08,.512,.59],[0,.443,0,.729,.283],[0,.521,.176,.814,.424],[0,.582,.37,1,.785],[0,.281,.488,.702,1],[0,0,.506,.312,.908],[0,.014,.294,.166,.516]],
}
official=[2,19,54,71,83,105]
for idx in official:
 annotations[idx]=[[b['class'],float(b['XMin']),float(b['YMin']),float(b['XMax']),float(b['YMax'])] for b in manifest[idx]['boxes'] if b['IsGroupOf']=='0']
for idx in range(138,145):
 p=BASE/'new-images'/manifest[idx]['file'];im=cv2.imread(str(p));h,w=im.shape[:2];hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
 mask=np.uint8((hsv[:,:,1]>30)|(hsv[:,:,2]<75))*255
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 x,y,bw,bh=cv2.boundingRect(max(contours,key=cv2.contourArea))
 annotations[idx]=[[2,max(0,x-2)/w,max(0,y-2)/h,min(w,x+bw+2)/w,min(h,y+bh+2)/h]]
# Source-title-confirmed lookalikes and sliced fruit are explicit negatives.
for idx in [9,10,18,20,21,27,29,31,32,34,35,49,58,61,64,65,67,77,82,88,110,112,121,123,124,128,203,217,225,226,227]:annotations[idx]=[]
for split in ['train','val','test']:
 for kind in ['images','labels']:(DEST/kind/split).mkdir(exist_ok=True,parents=True)
records=[];training=[]
for image in sorted((OLD/'images/train').glob('*.jpg')):
 if image.name.startswith('mix-'):continue
 for kind,suffix in [('images','.jpg'),('labels','.txt')]:shutil.copy2(OLD/kind/'train'/(image.stem+suffix),DEST/kind/'train'/(image.stem+suffix))
 training.append((DEST/'images/train'/image.name).resolve().as_posix())
for idx,boxes in annotations.items():
 row=manifest[idx];p=BASE/'new-images'/row['file'];dest=DEST/'images/train'/p.name;shutil.copy2(p,dest)
 lines=[]
 for cls,x1,y1,x2,y2 in boxes:
  assert 0<=x1<x2<=1 and 0<=y1<y2<=1,(idx,cls,x1,y1,x2,y2)
  lines.append(f'{cls} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}')
 (DEST/'labels/train'/p.with_suffix('.txt').name).write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
 repeat=3 if boxes else 1
 training.extend([dest.resolve().as_posix()]*repeat)
 records.append({'index':idx,'file':p.name,'boxes':boxes,'repetitions':repeat,'source':row})
(DEST/'train-weighted.txt').write_text('\n'.join(training)+'\n',encoding='utf-8')
(DEST/'data.yaml').write_text(yaml.safe_dump({'path':str(DEST.resolve()),'train':'train-weighted.txt','val':'images/train','names':['apple','banana','pear','orange']}),encoding='utf-8')
(DEST/'new-training-annotations.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
shutil.copy2(OLD/'banana-repair.json',DEST/'banana-repair.json')
for start in range(0,len(records),36):
 part=records[start:start+36];W,H=180,180;sheet=Image.new('RGB',(W*6,H*((len(part)+5)//6)),'white');draw=ImageDraw.Draw(sheet)
 for i,r in enumerate(part):
  im=Image.open(DEST/'images/train'/r['file']).convert('RGB');d=ImageDraw.Draw(im)
  for c,x1,y1,x2,y2 in r['boxes']:d.rectangle((x1*im.width,y1*im.height,x2*im.width,y2*im.height),outline=['red','blue','green','orange'][c],width=max(2,im.width//200))
  im.thumbnail((W,H-30));x=i%6*W;y=i//6*H;sheet.paste(im,(x,y));draw.text((x+1,y+H-29),str(r['index'])+':'+r['file'][:20],fill='black')
 sheet.save(BASE/f'training-review-{start//36}.jpg')
print('distinct training images',len(list((DEST/'images/train').glob('*.jpg'))),'weighted entries',len(training),'new photos',len(records))
