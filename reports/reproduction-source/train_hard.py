import json,os,shutil,time,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
if __name__=='__main__':
 os.environ['YOLO_CONFIG_DIR']=str(BASE/'run-hard/settings');os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_AUTOINSTALL']='false'
 import torch
 from ultralytics import YOLO
 from ultralytics.utils import torch_utils
 torch_utils.NUM_THREADS=8;torch.set_num_threads(8);torch.set_num_interop_threads(1)
 seed=BASE/'run-corrected/fit/weights/last.pt'
 options=dict(data=str(BASE/'trusted-data/data.yaml'),epochs=6,imgsz=640,batch=8,workers=0,device='cpu',amp=False,plots=False,
 seed=20261206,deterministic=True,freeze=4,optimizer='AdamW',lr0=.0002,lrf=.2,cos_lr=True,warmup_epochs=.5,warmup_bias_lr=.001,
 weight_decay=.0005,patience=0,mosaic=.25,close_mosaic=2,mixup=0,hsv_h=.012,hsv_s=.4,hsv_v=.4,degrees=18,translate=.1,scale=.35,
 fliplr=.5,flipud=.1,shear=1.5,box=9.,cls=.6,dfl=2.,max_det=100,iou=.6,project=str(BASE/'run-hard'),name='fit',exist_ok=False,cache=False,save_period=1,val=False)
 (BASE/'run-hard').mkdir(exist_ok=True)
 (BASE/'run-hard/run.json').write_text(json.dumps({'seed_sha256':hashlib.sha256(seed.read_bytes()).hexdigest(),'options':options,'notes':'Trusted source subset and user failure development examples. Independent real test excluded.'},indent=2),encoding='utf-8')
 YOLO(str(seed)).train(**options)
