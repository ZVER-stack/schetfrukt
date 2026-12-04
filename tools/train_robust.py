"""Reproducible CPU fine-tuning, keeping validation/test out of gradient updates."""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('weights',type=Path);p.add_argument('run',type=Path)
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--size',type=int,default=512)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--threads',type=int,default=8)
    p.add_argument('--freeze',type=int,default=9)
    a=p.parse_args();a.run.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('YOLO_OFFLINE','true');os.environ.setdefault('YOLO_AUTOINSTALL','false')
    os.environ.setdefault('YOLO_CONFIG_DIR',str(a.run.resolve()/'settings'))
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import torch_utils
    import yaml
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    # select_device otherwise resets this to Ultralytics' default of 8 on CPU.
    torch_utils.NUM_THREADS=a.threads
    dataset=yaml.safe_load((a.data/'data.yaml').read_text(encoding='utf-8'))
    dataset['path']=str(a.data.resolve())
    training_yaml=a.run.resolve()/'data.yaml'
    training_yaml.write_text(yaml.safe_dump(dataset,sort_keys=False),encoding='utf-8')
    options=dict(data=str(training_yaml),epochs=a.epochs,imgsz=a.size,batch=a.batch,
                 workers=0,device='cpu',amp=False,plots=False,seed=20261204,deterministic=True,
                 freeze=a.freeze,optimizer='AdamW',lr0=0.00035,lrf=.12,cos_lr=True,warmup_epochs=1,
                 patience=6,mosaic=.6,close_mosaic=3,mixup=.04,
                 hsv_h=.018,hsv_s=.55,hsv_v=.45,degrees=18,translate=.12,scale=.45,
                 fliplr=.5,flipud=.1,shear=2,max_det=100,iou=.6,
                 project=str(a.run.resolve()),name='fit',exist_ok=False,cache=False,save_period=1)
    metadata={'seed_weights':a.weights.name,'seed_sha256':hashlib.sha256(a.weights.read_bytes()).hexdigest(),
              'options':options,'purpose':'Public-data robustness adaptation. Four fruit classes, no ripeness classifier.',
              'selection':'best.pt by validation fitness; test not used for selection.'}
    (a.run/'run.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    YOLO(str(a.weights.resolve())).train(**options)
