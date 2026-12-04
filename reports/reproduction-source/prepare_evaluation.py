"""Freeze development validation and a fresh real-image test before prediction."""
import json,shutil,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
BASE=Path(__file__).resolve().parent;DATA=BASE/'evaluation-data'
for split in ['val','test']:
 for kind in ['images','labels']:(DATA/kind/split).mkdir(exist_ok=True,parents=True)
review=json.loads((BASE.parent/'source/schetfrukt-main/docs/validation-review.json').read_text(encoding='utf-8'))
keep=set(review['keep_original_labels'])|set(review['verified_negative'])
for name in sorted(keep):
 shutil.copy2(BASE/'repaired-data/images/val'/name,DATA/'images/val'/name)
 label=DATA/'labels/val'/Path(name).with_suffix('.txt')
 if name in review['verified_negative']:label.write_text('',encoding='utf-8')
 else:shutil.copy2(BASE/'repaired-data/labels/val'/label.name,label)
 if name=='kg-mixed_24.jpg':
  with label.open('a',encoding='utf-8') as f:f.write('2 0.14400000 0.53500000 0.25200000 0.87000000\n')
rows=json.loads((BASE/'new-manifest.json').read_text(encoding='utf-8'))
# Coordinates below are manually reviewed in the saved, resized annotation views.
pixel={
 15:([800,532],[[3,202,210,504,451],[3,49,261,236,423],[3,346,118,603,288],[3,480,228,739,432]]),
 57:([800,601],[[2,40,0,398,193],[2,307,28,800,308],[2,0,100,390,465],[2,0,398,375,601],[2,315,267,790,601]]),
 91:([487,650],[[2,0,0,222,295],[2,156,0,399,157],[2,390,0,487,242],[2,156,28,481,427],[2,0,130,248,573],[2,356,214,487,508],[2,175,212,487,650]]),
 99:([800,534],[[1,0,0,234,374],[1,73,0,365,409],[1,253,0,541,480],[1,351,0,650,510],[1,480,0,757,534],[1,680,47,800,479],[1,751,307,800,534]]),
 179:([401,535],[[1,28,150,382,317],[3,10,224,214,420],[0,211,274,359,422]]),
 181:([690,518],[[0,168,18,331,191],[0,363,9,518,169],[3,282,181,450,351],[1,154,281,567,484]]),
 209:([800,201],[[2,18,48,110,190],[2,119,37,206,190],[2,216,37,305,190],[2,315,64,405,190],[2,414,22,510,190],[2,516,60,613,190],[2,620,15,713,190],[2,720,101,784,190]])
}
records=[]
for idx in [3,15,57,91,99,179,181,209]:
 row=rows[idx];name=row['file'];shutil.copy2(BASE/'new-images'/name,DATA/'images/test'/name)
 if idx==3:
  boxes=[[b['class'],float(b['XMin']),float(b['YMin']),float(b['XMax']),float(b['YMax'])] for b in row['boxes'] if b['IsGroupOf']=='0']
 else:
  (w,h),boxes_pixel=pixel[idx];boxes=[[c,x1/w,y1/h,x2/w,y2/h] for c,x1,y1,x2,y2 in boxes_pixel]
 lines=[f'{c} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}' for c,x1,y1,x2,y2 in boxes]
 (DATA/'labels/test'/Path(name).with_suffix('.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
 records.append({'index':idx,'name':name,'boxes':boxes,'source':row})
look=json.loads((BASE/'lookalikes.json').read_text(encoding='utf-8'))
for split,indices in [('val',[3,7,13,22]),('test',[4,14,15,23,39])]:
 for idx in indices:
  row=look[idx];name=row['file'];shutil.copy2(BASE/'lookalikes'/name,DATA/'images'/split/name)
  (DATA/'labels'/split/Path(name).with_suffix('.txt')).write_text('',encoding='utf-8')
  records.append({'lookalike_index':idx,'split':split,'name':name,'boxes':[],'source':row})
report={'validation':'83 revised public development frames plus 4 unseen-source lookalike validation frames. Public base was already used in earlier development.','test':'8 new real photos (trees, overlapping fruit, bowls, multiple varieties) and 5 new lookalike-only photos. Never used in detector/refiner training or selection. Small sample, not organizer test.','user_examples':'User failure photos are development/training/regression examples, not independent test.','records':records}
(DATA/'provenance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
for start in [0,4]:
 sh=Image.new('RGB',(1400,1160),'white');d=ImageDraw.Draw(sh)
 for j,row in enumerate(records[start:start+4]):
  if 'index' not in row:continue
  im=Image.open(DATA/'images/test'/row['name']).convert('RGB');dr=ImageDraw.Draw(im)
  for c,x1,y1,x2,y2 in row['boxes']:dr.rectangle((x1*im.width,y1*im.height,x2*im.width,y2*im.height),outline=['red','blue','green','orange'][c],width=max(2,im.width//200))
  im.thumbnail((690,535));x=j%2*700;y=j//2*580;sh.paste(im,(x,y));d.text((x+1,y+540),str(row['index'])+': '+str(len(row['boxes']))+' objects',fill='black')
 sh.save(BASE/f'test-reference-{start//4}.jpg')
print('val',len(list((DATA/'images/val').glob('*.jpg'))),'test',len(list((DATA/'images/test').glob('*.jpg'))))
