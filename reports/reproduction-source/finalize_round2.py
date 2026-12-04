"""Freeze chosen file and settings, then run one independent test comparison."""
import json,shutil,time,sys
from dataclasses import asdict
from pathlib import Path
from select_pipeline import BASE,OUT,DATA,Settings,Detector,sha256,write_json,predict_dir,working_metrics,coco_metrics,torch
from ultralytics.utils.torch_utils import strip_optimizer
from PIL import Image,ImageDraw

def summary(rows,threshold):
    negatives=[r for r in rows if not r['truth']]
    return {'images':len(rows),**coco_metrics(rows),**working_metrics(rows,threshold),
       'negative_images':len(negatives),'negative_frames_with_false_positives':sum(any(b['confidence']>=threshold for b in r['boxes']) for r in negatives),
       'mean_inference_ms':sum(r['inference_ms'] for r in rows)/len(rows)}

def annotate(photo,boxes,truth,dest,caption):
    im=photo.copy();draw=ImageDraw.Draw(im)
    for b in truth:draw.rectangle(b['xyxy'],outline='cyan',width=2)
    for b in boxes:
        draw.rectangle(b['xyxy'],outline='red',width=2)
        draw.text((b['xyxy'][0],b['xyxy'][1]),f"{b['class']} {b['confidence']:.2f}",fill='red',stroke_width=1,stroke_fill='white')
    im.thumbnail((1000,800));im.save(dest)

if __name__=='__main__':
    selection=OUT/'final-selection.json'
    while not selection.exists():time.sleep(10)
    chosen=json.loads(selection.read_text())['selected']
    final=BASE/'final';final.mkdir(exist_ok=True)
    deployed=final/'fruit-real-scenes.pt'
    shutil.copy2(chosen['path'],deployed);strip_optimizer(deployed)
    settings=Settings(**chosen['settings'])
    if settings.refiner:shutil.copy2(Path(chosen['path']).parent/'crop-refiner.pt',final/'crop-refiner.pt')
    config={'status':'public-finetuned','vocabulary':'four','weights_sha256':sha256(deployed),'selection_source':'reviewed development validation only',
            'settings':asdict(settings),'selection_candidate':chosen['name']}
    write_json(final/'config.json',config)
    # This file is written before the first test inference and is never tuned on test.
    write_json(final/'freeze.json',{'model':config,'test_manifest_sha256':sha256(DATA/'provenance.json'),'rule':'No updates after independent test predictions.'})
    reports={}
    for name,path,opts in [('before',BASE.parent/'selected-model.pt',Settings(image_size=512,confidence=.5)),('after',deployed,settings)]:
        model=Detector(path,opts)
        result={}
        for split in ['val','test']:
            rows=predict_dir(model,DATA/f'images/{split}',DATA/f'labels/{split}')
            write_json(final/f'{name}-{split}-records.json',rows)
            result[split]=summary(rows,opts.confidence)
            if split=='test':
                examples=final/f'{name}-test-images';examples.mkdir(exist_ok=True)
                for r in rows:
                    annotate(Image.open(DATA/'images/test'/r['image']).convert('RGB'),[b for b in r['boxes'] if b['confidence']>=opts.confidence],r['truth'],examples/r['image'],'')
        users=[];examples=final/f'{name}-user-images';examples.mkdir(exist_ok=True)
        for p in sorted((BASE/'user-cases').glob('case-*.jpg')):
            photo=Image.open(p).convert('RGB');boxes,elapsed=model.predict(photo)
            users.append({'image':p.name,'boxes':boxes,'inference_ms':elapsed})
            annotate(photo,boxes,[],examples/p.name,'')
        write_json(final/f'{name}-user-records.json',users)
        result['user_diagnostics']=[{'image':r['image'],'counts':{c:sum(b['class']==c for b in r['boxes']) for c in ['apple','banana','pear','orange']}} for r in users]
        reports[name]=result
        del model
    write_json(final/'report.json',{'freeze':config,'comparison':reports,'warning':'Independent test has only 13 public real photos, not organizer test or own contest photos. User failures are development/training diagnostics.'})
    print(json.dumps({k:{s:{m:v[s][m] for m in ['macro_f1','map50','map50_95','count_mae','negative_frames_with_false_positives']} for s in ['val','test']} for k,v in reports.items()},indent=2),flush=True)
