"""Export the actual preprocessed training crops of the optional classifier."""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
if __name__=='__main__':
    source=(BASE/'train_refiner.py').read_text()
    export=r'''
 from PIL import Image
 import numpy as np
 import shutil
 dest=BASE.parents[2]/'outputs/refiner-crops-v1';(dest/'images').mkdir(parents=True,exist_ok=True)
 manifest=[]
 for i,(parent,cls,tensor) in enumerate(records):
  restored=(tensor*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None]).mul(255).round().clamp(0,255).byte().permute(1,2,0).numpy()
  name=f'images/{i:04d}.png';Image.fromarray(restored).save(dest/name)
  manifest.append({'image':name,'class_id':cls,'parent':parent})
 (dest/'manifest.json').write_text(json.dumps({'classes':list(REFINER_CLASSES),'records':manifest,'split':'training only; no crop-level validation claims','preprocessing':'RGB padded to 224 square, exported losslessly before ImageNet normalization'},indent=2))
 shutil.copy2(BASE/'refiner-trusted/training.json',dest/'original-training.json')
 shutil.copy2(BASE/'lookalikes.json',dest/'lookalike-source-attribution.json')
 shutil.copy2(BASE/'new-manifest.json',dest/'new-source-attribution.json')
 shutil.copytree(BASE.parent/'curated-data/sources',dest/'original-source-attribution',dirs_exist_ok=True)
 (dest/'README.txt').write_text('847 training-only preprocessed crops, eight classes. Reproduce with tools/train_crop_classifier.py. These are not new independent images or a validation split. Related whole photos must remain in training. Source attribution is included.\n',encoding='utf-8')
 print('EXPORTED_CROPS',len(manifest),str(dest),flush=True)
 raise SystemExit(0)
 features=[]'''
    source=source.replace(' features=[]',export,1)
    sys.argv=[str(BASE/'train_refiner.py'),'--data',str(BASE/'trusted-data'),'--output',str(BASE/'unused-export'),'--hardcases']
    exec(compile(source,str(BASE/'train_refiner.py'),'exec'),{'__file__':str(BASE/'train_refiner.py'),'__name__':'__main__'})
