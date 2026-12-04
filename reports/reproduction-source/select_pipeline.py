"""Select only on reviewed validation. Freeze config before opening independent test."""
import json, os, sys, shutil, time
from pathlib import Path
from dataclasses import asdict
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'project'))
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_AUTOINSTALL']='false'
import torch
from ultralytics.utils import torch_utils
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch_utils.NUM_THREADS=4
from core import Detector, Settings, sha256
from pipeline import predict_dir, write_json
from metrics import coco_metrics, working_metrics
OUT=BASE/'selection';OUT.mkdir(exist_ok=True)
DATA=BASE/'evaluation-data'

def evaluate(name,path,settings):
    dest=OUT/name;dest.mkdir(exist_ok=True)
    saved=dest/'val-records.json'
    if saved.exists():records=json.loads(saved.read_text())
    else:
        model=Detector(path,settings)
        records=predict_dir(model,DATA/'images/val',DATA/'labels/val')
        write_json(saved,records)
        del model
    sweep=[working_metrics(records,t/100) for t in range(10,81,5)]
    chosen=max(sweep,key=lambda r:(r['macro_f1'],-r['count_mae'],r['confidence']))
    report={'name':name,'path':str(path),'sha256':sha256(path),'settings':{**asdict(settings),'confidence':chosen['confidence']},
            'val':{**coco_metrics(records),**chosen},'threshold_sweep':sweep}
    write_json(dest/'report.json',report)
    print(name,round(chosen['macro_f1'],4),round(chosen['count_mae'],4),chosen['confidence'],flush=True)
    return report

if __name__=='__main__':
    reports=[]
    baseline=BASE.parent/'selected-model.pt'
    reports.append(evaluate('baseline-v1',baseline,Settings(image_size=512)))
    reports.append(evaluate('corrected-10',BASE/'run-corrected/fit/weights/last.pt',Settings(image_size=640)))
    for epoch in [2,5]:
        path=BASE/f'run-hard/fit/weights/epoch{epoch}.pt'
        while not path.exists():time.sleep(10)
        time.sleep(2)
        reports.append(evaluate(f'hard-{epoch+1}',path,Settings(image_size=640)))
    plain=max(reports[1:],key=lambda r:(r['val']['macro_f1'],-r['val']['count_mae']))
    folder=OUT/'refined-model';folder.mkdir(exist_ok=True)
    shutil.copy2(plain['path'],folder/'fruit.pt')
    shutil.copy2(BASE/'refiner-trusted/crop-refiner.pt',folder/'crop-refiner.pt')
    reports.append(evaluate('refined',folder/'fruit.pt',Settings(image_size=640,refiner=True,refiner_sha256=sha256(folder/'crop-refiner.pt'))))
    reports.append(evaluate('tiled',Path(plain['path']),Settings(image_size=640,tile_size=384)))
    # Baseline is retained for comparison, never selected as the newly trained version.
    selected=max(reports[1:],key=lambda r:(r['val']['macro_f1'],-r['val']['count_mae']))
    write_json(OUT/'selection.json',{'selection_source':'87 manually reviewed development images; no independent test predictions opened',
          'candidates':reports,'selected':selected})
    print('FROZEN',selected['name'],flush=True)
