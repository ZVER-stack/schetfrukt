import json,shutil
from pathlib import Path
import yaml
BASE=Path(__file__).resolve().parent;SOURCE=BASE/'training-data';DEST=BASE/'trusted-data'
for kind in ['images','labels']:(DEST/kind/'train').mkdir(exist_ok=True,parents=True)
paths=[];excluded=[]
for im in sorted((SOURCE/'images/train').glob('*.jpg')):
 if im.name.startswith('kg-'):
  excluded.append(im.name);continue
 for kind,suffix in [('images','.jpg'),('labels','.txt')]:shutil.copy2(SOURCE/kind/'train'/(im.stem+suffix),DEST/kind/'train'/(im.stem+suffix))
 repeat=3 if im.name.startswith('new-') and (DEST/'labels/train'/(im.stem+'.txt')).read_text().strip() else 1
 paths.extend([(DEST/'images/train'/im.name).resolve().as_posix()]*repeat)
ann=json.loads((BASE/'user-annotations.json').read_text(encoding='utf-8'))
for name,r in ann['cases'].items():
 shutil.copy2(BASE/'user-cases'/name,DEST/'images/train'/name);w,h=r['size'];lines=[]
 for c,x1,y1,x2,y2 in r['boxes']:lines.append(f'{c} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
 (DEST/'labels/train'/Path(name).with_suffix('.txt')).write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
 paths.extend([(DEST/'images/train'/name).resolve().as_posix()]*10)
look=json.loads((BASE/'lookalikes.json').read_text(encoding='utf-8'));reserved={3,4,7,13,14,15,22,23,39}
for idx,row in enumerate(look):
 if idx in reserved or idx==32:continue
 shutil.copy2(BASE/'lookalikes'/row['file'],DEST/'images/train'/row['file'])
 (DEST/'labels/train'/Path(row['file']).with_suffix('.txt')).write_text('',encoding='utf-8')
 paths.extend([(DEST/'images/train'/row['file']).resolve().as_posix()]*2)
(DEST/'train-weighted.txt').write_text('\n'.join(paths)+'\n',encoding='utf-8')
(DEST/'data.yaml').write_text(yaml.safe_dump({'path':str(DEST.resolve()),'train':'train-weighted.txt','val':'images/train','names':['apple','banana','pear','orange']}),encoding='utf-8')
(DEST/'provenance.json').write_text(json.dumps({'excluded_low_trust_stock_images':excluded,'user_development_examples':ann,'lookalike_reserved_indices':sorted(reserved),'notes':'User cases 1,2,4,5,6,8 used for training, case7 only auxiliary crops. These are regression examples, not independent test. Native training validation points to train for diagnostics only.'},indent=2),encoding='utf-8')
print('distinct',len(list((DEST/'images/train').glob('*.jpg'))),'weighted',len(paths),'removed_stock',len(excluded))
