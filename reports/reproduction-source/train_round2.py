import json,os,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
if __name__=='__main__':
 os.environ['YOLO_CONFIG_DIR']=str(BASE/'run-corrected/settings')
 os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_AUTOINSTALL']='false'
 import torch
 from ultralytics import YOLO
 from ultralytics.utils import torch_utils
 torch_utils.NUM_THREADS=8;torch.set_num_threads(8);torch.set_num_interop_threads(1)
 seed=BASE.parent/'selected-model.pt'
 options=dict(data=str(BASE/'training-data/data.yaml'),epochs=10,imgsz=640,batch=8,workers=0,device='cpu',
  amp=False,plots=False,seed=20261205,deterministic=True,freeze=4,optimizer='AdamW',lr0=.00025,
  lrf=.15,cos_lr=True,warmup_epochs=.5,warmup_bias_lr=.001,weight_decay=.0005,
  patience=0,mosaic=.3,close_mosaic=2,mixup=0,hsv_h=.012,hsv_s=.4,hsv_v=.45,
  degrees=22,translate=.1,scale=.35,fliplr=.5,flipud=.15,shear=1.5,box=9.,cls=.5,dfl=2.,
  max_det=100,iou=.6,project=str(BASE/'run-corrected'),name='fit',exist_ok=False,cache=False,
  save_period=1,val=False)
 run=BASE/'run-corrected';run.mkdir(exist_ok=True)
 (run/'run.json').write_text(json.dumps({'seed_sha256':hashlib.sha256(seed.read_bytes()).hexdigest(),'options':options,
  'validation':'No real-scene holdout used for training or native diagnostics. Native val path points to train; deployment selection will use separate real validation.',
  'data':'288 revised banana labels; 61 new real public training/negative photos; new positives sampled 3x, reported separately from unique image count.'},indent=2),encoding='utf-8')
 YOLO(str(seed)).train(**options)
