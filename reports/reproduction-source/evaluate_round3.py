"""Select on development only; prior test is explicitly known regression now."""
import copy,json,shutil,time,sys,os
from pathlib import Path
from dataclasses import asdict
BASE=Path(__file__).resolve().parent;RUN=BASE/'round3';OUT=RUN/'evaluation';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(BASE/'project'))
import torch
from ultralytics import YOLO
from ultralytics.utils import torch_utils
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch_utils.NUM_THREADS=4
from core import Detector,Settings,sha256
from pipeline import predict_dir,write_json
from metrics import coco_metrics,working_metrics
from PIL import Image,ImageDraw
def evaluate(name,path):
    dest=OUT/name;dest.mkdir(exist_ok=True)
    if (dest/'val-records.json').exists():rows=json.loads((dest/'val-records.json').read_text())
    else:
        model=Detector(path,Settings(image_size=640))
        rows=predict_dir(model,BASE/'evaluation-data/images/val',BASE/'evaluation-data/labels/val');write_json(dest/'val-records.json',rows);del model
    sweep=[working_metrics(rows,t/100) for t in range(20,81,5)];best=max(sweep,key=lambda r:(r['macro_f1'],-r['count_mae'],r['confidence']))
    result={'name':name,'path':str(path),'sha256':sha256(path),'val':{**coco_metrics(rows),**best}}
    write_json(dest/'report.json',result);print(name,best['macro_f1'],best['count_mae'],best['confidence'],flush=True);return result
if __name__=='__main__':
    baseline=BASE/'final/fruit-real-scenes.pt';reports=[]
    original=json.loads((BASE/'final/report.json').read_text())['comparison']['after']['val']
    reports.append({'name':'deployed-v2','path':str(baseline),'sha256':sha256(baseline),'val':original})
    for epoch in [1,3]:
        path=RUN/f'fit/weights/epoch{epoch}.pt'
        while not path.exists():time.sleep(10)
        time.sleep(2);reports.append(evaluate(f'epoch-{epoch+1}',path))
    first,last=YOLO(str(baseline)),YOLO(str(RUN/'fit/weights/epoch3.pt'))
    old,new=first.model.state_dict(),last.model.state_dict()
    for alpha in [.25,.5]:
        model=copy.deepcopy(last);mixed={key:old[key].float().lerp(new[key].float(),alpha) if torch.is_floating_point(new[key]) else new[key] for key in new}
        model.model.load_state_dict(mixed,strict=True);path=OUT/f'blend-{alpha}.pt';model.save(str(path));del model
        reports.append(evaluate(f'blend-{alpha}',path))
    eligible=[r for r in reports if r['val']['count_mae']<=original['count_mae']+.02 and
        all(r['val']['classes'][c]['f1']>=original['classes'][c]['f1']-.08 for c in original['classes'])]
    selected=max(eligible,key=lambda r:(r['val']['macro_f1'],-r['val']['count_mae']))
    write_json(OUT/'selection.json',{'source':'87 development val only; user cases trained; previous 13-photo test excluded from selection and training but now known regression, not independent test',
          'candidates':reports,'selected':selected,'gate':'Count MAE within 0.02 of V2 and no class F1 drop over 0.08; maximize macro F1.'})
    config={'status':'public-finetuned','vocabulary':'four','weights_sha256':selected['sha256'],'settings':asdict(Settings(image_size=640,confidence=selected['val']['confidence']))}
    write_json(OUT/'frozen-before-regression.json',config)
    model=Detector(selected['path'],Settings(**config['settings']))
    known=predict_dir(model,BASE/'evaluation-data/images/test',BASE/'evaluation-data/labels/test')
    write_json(OUT/'known-regression-records.json',known)
    known_metrics={**coco_metrics(known),**working_metrics(known,config['settings']['confidence']),
       'warning':'Repeated known 13-photo regression set. This is not a new independent test and did not select the model.'}
    users=[];dest=OUT/'user-images';dest.mkdir(exist_ok=True)
    for p in sorted((BASE/'user-cases').glob('case-*.jpg')):
        photo=Image.open(p).convert('RGB');boxes,elapsed=model.predict(photo);users.append({'image':p.name,'boxes':boxes,'inference_ms':elapsed})
        draw=ImageDraw.Draw(photo)
        for box in boxes:draw.rectangle(box['xyxy'],outline='red',width=2);draw.text((box['xyxy'][0],box['xyxy'][1]),box['class'],fill='red',stroke_width=1,stroke_fill='white')
        photo.save(dest/p.name)
    write_json(OUT/'user-records.json',users)
    write_json(OUT/'report.json',{'selected':selected,'known_regression':known_metrics,'user_counts':[{'image':r['image'],'counts':{c:sum(b['class']==c for b in r['boxes']) for c in ['apple','banana','pear','orange']}} for r in users]})
    print('SELECTED',selected['name'],flush=True)
