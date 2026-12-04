"""Validate an optional conservative lookalike filter; no test-based calibration."""
import json,shutil,sys
from pathlib import Path
from dataclasses import asdict
BASE=Path(__file__).resolve().parent;OUT=BASE/'round3/conservative-refiner';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(BASE/'project'))
import torch
from ultralytics.utils import torch_utils
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch_utils.NUM_THREADS=2
from core import Detector,Settings,sha256
from pipeline import predict_dir,write_json
from metrics import coco_metrics,working_metrics
from PIL import Image,ImageDraw
if __name__=='__main__':
    shutil.copy2(BASE/'final/fruit-real-scenes.pt',OUT/'fruit.pt');shutil.copy2(BASE/'refiner-trusted/crop-refiner.pt',OUT/'crop-refiner.pt')
    opts=Settings(image_size=640,confidence=.45,refiner=True,refiner_sha256=sha256(OUT/'crop-refiner.pt'),refiner_reject=.9,refiner_relabel=1.,refiner_classes=('apple',))
    model=Detector(OUT/'fruit.pt',opts)
    rows=predict_dir(model,BASE/'evaluation-data/images/val',BASE/'evaluation-data/labels/val');write_json(OUT/'val-records.json',rows)
    summary={**coco_metrics(rows),**working_metrics(rows,.45)}
    config={'status':'public-finetuned','vocabulary':'four','weights_sha256':model.weights_hash,'settings':asdict(opts),
       'selection':'Conservative 0.9 unknown-class rejection, no class relabeling; checked on development only.'}
    write_json(OUT/'config.json',config)
    users=[];dest=OUT/'user-images';dest.mkdir(exist_ok=True)
    for path in sorted((BASE/'user-cases').glob('case-*.jpg')):
        im=Image.open(path).convert('RGB');boxes,elapsed=model.predict(im);users.append({'image':path.name,'boxes':boxes,'inference_ms':elapsed})
        draw=ImageDraw.Draw(im)
        for box in boxes:draw.rectangle(box['xyxy'],outline='red',width=2);draw.text((box['xyxy'][0],box['xyxy'][1]),box['class'],fill='red',stroke_width=1,stroke_fill='white')
        im.save(dest/path.name)
    write_json(OUT/'user-records.json',users)
    write_json(OUT/'report.json',{'val':summary,'users':[{'image':r['image'],'counts':{c:sum(b['class']==c for b in r['boxes']) for c in ['apple','banana','pear','orange']},'inference_ms':r['inference_ms']} for r in users],
        'warning':'User examples are training/development diagnostics, not independent test. Previous 13-photo test not used for filter calibration.'})
    print('VAL',summary['macro_f1'],summary['count_mae'],flush=True)
    print(json.dumps([{'image':r['image'],'boxes':len(r['boxes'])} for r in users]),flush=True)
