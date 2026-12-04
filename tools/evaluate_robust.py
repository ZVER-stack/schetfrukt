"""Compare local fruit weights without tuning on test. Uses project COCO metrics."""
import argparse
import json
import os
import sys
from pathlib import Path
from dataclasses import asdict, replace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('YOLO_OFFLINE','true')
os.environ.setdefault('YOLO_AUTOINSTALL','false')
from core import CLASSES, Detector, Settings, sha256, config
from pipeline import predict_dir, write_json
from metrics import coco_metrics, working_metrics

def summarize(records, threshold):
    result={'images':len(records),**coco_metrics(records),**working_metrics(records,threshold)}
    for stage in ['unripe','ripe','overripe']:
        subset=[r for r in records if r['image'].startswith('bn-'+stage+'_')]
        if subset:
            result[stage]={'images':len(subset),**working_metrics(subset,threshold)['classes']['banana']}
    return result

def reviewed_view(records, manifest):
    keep=set(manifest['keep_original_labels'])
    negative=set(manifest['verified_negative'])
    return [{**r,'truth':[] if r['image'] in negative else r['truth']} for r in records if r['image'] in keep|negative]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('weights',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--size',type=int,default=512);p.add_argument('--threads',type=int,default=8)
    p.add_argument('--config',type=Path,help='Use deployed settings and verify the corresponding weights hash.')
    p.add_argument('--test',action='store_true',help='Run test only after model/threshold selection is final.')
    p.add_argument('--stress',action='store_true',help='Diagnostic transforms of validation; not an independent test.')
    p.add_argument('--review',type=Path,help='Fixed manual validation review, prepared before candidate evaluation.')
    a=p.parse_args()
    import torch
    from ultralytics.utils import torch_utils
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch_utils.NUM_THREADS=a.threads
    settings,expected,vocabulary=config(a.config) if a.config else (Settings(image_size=a.size),None,'four')
    model=Detector(a.weights,settings,expected,device='cpu',vocabulary=vocabulary)
    records=predict_dir(model,a.data/'images/val',a.data/'labels/val')
    # Persist low-score predictions to reproduce threshold analysis without rerunning inference.
    write_json(a.output/'val-records.json',records)
    reviewed=reviewed_view(records,json.loads(a.review.read_text(encoding='utf-8'))) if a.review else records
    sweep=[working_metrics(reviewed,t/100) for t in range(10,81,5)]
    chosen=max(sweep,key=lambda r:(r['macro_f1'],-r['count_mae'],r['confidence']))
    threshold=chosen['confidence']
    report={'weights':a.weights.name,'sha256':sha256(a.weights),'size':settings.image_size,'threshold_source':'reviewed-development-val' if a.review else 'provided-val-only','val':summarize(records,threshold)}
    if a.review: report['reviewed_val']=summarize(reviewed,threshold)
    negatives=[r for r in reviewed if not r['truth']]
    report['negative_diagnostics']={'images':len(negatives),
        'frames_with_false_positives':sum(any(b['confidence']>=threshold for b in r['boxes']) for r in negatives),
        'false_positive_boxes':sum(sum(b['confidence']>=threshold for b in r['boxes']) for r in negatives)}
    crowded=[r for r in reviewed if len(r['truth'])>=3]
    if crowded:report['multi_object_diagnostic']=summarize(crowded,threshold)
    write_json(a.output/'threshold-sweep.json',sweep)
    if a.test:
        test=predict_dir(model,a.data/'images/test',a.data/'labels/test')
        write_json(a.output/'test-records.json',test)
        report['test']=summarize(test,threshold)
        present=sorted({b['class'] for r in test for b in r['truth']})
        report['test']['classes_present']=present
        report['test']['warning']='Run only after selection; repeated use makes this a known regression set.'
        if len(present)<4:report['test']['warning']+=' Some classes are absent; four-class macro F1 is not representative.'
    if a.stress:
        from PIL import Image,ImageEnhance,ImageFilter
        from core import decode_photo
        for variant in ['dark','bright','blur']:
            modified=[]
            for record in reviewed:
                photo=decode_photo((a.data/'images/val'/record['image']).read_bytes())
                if variant=='dark': photo=ImageEnhance.Brightness(photo).enhance(.5)
                if variant=='bright':photo=ImageEnhance.Brightness(photo).enhance(1.5)
                if variant=='blur':photo=photo.filter(ImageFilter.GaussianBlur(radius=1.5))
                boxes,elapsed=model.predict(photo,full_scores=True)
                modified.append({**record,'boxes':boxes,'inference_ms':elapsed})
            report.setdefault('diagnostic_stress',{})[variant]=summarize(modified,threshold)
    settings=replace(settings,confidence=threshold)
    write_json(a.output/'config.json',{'status':'public-finetuned','validation_source':report['threshold_source'],'weights_sha256':model.weights_hash,'vocabulary':'four','settings':asdict(settings)})
    write_json(a.output/'report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
