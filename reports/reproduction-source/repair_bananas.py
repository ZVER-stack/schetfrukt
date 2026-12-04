"""Propose banana boxes from foreground color, independent of detector predictions."""
import json,shutil,math
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageOps,ImageDraw
BASE=Path(__file__).resolve().parent
OLD=BASE.parent/'curated-data';NEW=BASE/'repaired-data'
shutil.copytree(OLD,NEW,dirs_exist_ok=True)
rows=[]
for split in ['train','val','test']:
 for p in sorted((NEW/'images'/split).glob('bn-*.jpg')):
  im=np.asarray(Image.open(p).convert('RGB'));h,w=im.shape[:2];hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
  hue,s,v=cv2.split(hsv)
  mask=np.uint8(((s>35)&(hue<95))|((v<85)&(s>12)&(hue<95)))*255
  mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
  mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
  contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  c=max(contours,key=cv2.contourArea);x,y,bw,bh=cv2.boundingRect(c)
  left,top,right,bottom=max(0,x-2),max(0,y-2),min(w,x+bw+2),min(h,y+bh+2)
  label=NEW/'labels'/split/(p.stem+'.txt');old=label.read_text()
  proposed=f'1 {(left+right)/2/w:.8f} {(top+bottom)/2/h:.8f} {(right-left)/w:.8f} {(bottom-top)/h:.8f}\n'
  label.write_text(proposed,encoding='utf-8')
  rows.append({'split':split,'name':p.name,'size':[w,h],'old':old,'proposal':proposed,'xyxy':[left,top,right,bottom]})
for start in range(0,len(rows),64):
 part=rows[start:start+64];W,H=150,160;sheet=Image.new('RGB',(W*8,H*math.ceil(len(part)/8)),'white');d=ImageDraw.Draw(sheet)
 for i,r in enumerate(part):
  im=Image.open(NEW/'images'/r['split']/r['name']).convert('RGB');dr=ImageDraw.Draw(im)
  for line in r['old'].splitlines():
   _,x,y,w,h=map(float,line.split());dr.rectangle(((x-w/2)*im.width,(y-h/2)*im.height,(x+w/2)*im.width,(y+h/2)*im.height),outline='red',width=2)
  dr.rectangle(r['xyxy'],outline='blue',width=3);im.thumbnail((W,H-30));x=(i%8)*W;y=(i//8)*H;sheet.paste(im,(x,y));d.text((x+1,y+H-29),str(start+i)+':'+r['name'][:20],fill='black')
 sheet.save(BASE/f'banana-review-{start//64}.jpg')
(BASE/'banana-proposals.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print('proposed',len(rows))
